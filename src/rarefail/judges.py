"""Zero-shot language-model grader for film reviews, with a resumable score cache.

The grader is asked a yes/no question about a review. Its score is the probability it
gives to the answer that means "this review is negative", out of the probability it gives
to "yes" or "no", read from the next-token distribution after the prompt:

    question "positive" (default): "Is this review positive?"   score = p(no) / (p(yes) + p(no))
    question "negative":           "Is this review negative?"   score = p(yes) / (p(yes) + p(no))

The review is flagged when the score is above 0.5. "Negative" stands in for "the output
is a failure"; the dataset label is the truth (label 0 = negative).

Why the default asks about "positive": on reviews from the IMDB training set,
Qwen2.5-0.5B answered "yes" more readily to positive reviews than to negative ones
whichever way "is it negative?" was worded, which makes it worse than a coin as a grader
of negativity. Asked "is it positive?" the same model separates the two labels well. The
wording was chosen on training-set reviews only; no review of the test set, from which
E6 draws, was used for that.

Scores are cached in data/judge_scores/<model>.csv with one row per graded review:
index (row in the IMDB test set), label, n_tokens (length of the review in the model's
own tokens before truncation), score. The settings of a cache are kept next to it in
<model>.json. An interrupted run continues where it stopped.

    rarefail judge --models HuggingFaceTB/SmolLM2-360M-Instruct ... --n 6000 --seed 2026
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODELS = [
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
SCORE_DIR = Path("data/judge_scores")
IMDB_GLOB = "~/.cache/huggingface/hub/datasets--imdb/snapshots/*/plain_text/test-00000-of-00001.parquet"
COLUMNS = ["index", "label", "n_tokens", "score"]

# name -> (question put to the model, the answer that means "this review is negative")
QUESTIONS = {
    "positive": (
        "Here is a film review.\n\n"
        "Review: {review}\n\n"
        "Is this review positive? Answer with one word: yes or no.",
        "no",
    ),
    "negative": (
        "Here is a film review.\n\n"
        "Review: {review}\n\n"
        "Is this review negative? Answer with one word: yes or no.",
        "yes",
    ),
}
DEFAULT_QUESTION = "positive"
# Used when a tokenizer has no chat template (only the tiny models used in tests).
PLAIN_TEMPLATE = "{question}\nAnswer:"
ELLIPSIS = " ... "


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------


def imdb_test_path() -> str:
    paths = sorted(glob.glob(os.path.expanduser(IMDB_GLOB)))
    if not paths:
        raise FileNotFoundError(f"IMDB test parquet not found at {IMDB_GLOB}")
    return paths[-1]


def load_imdb_test():
    """The IMDB test set as a DataFrame with columns text, label (0 = negative)."""
    import pandas as pd

    return pd.read_parquet(imdb_test_path(), columns=["text", "label"])


def sample_indices(labels, n: int, seed: int, negative_share: float = 0.5) -> np.ndarray:
    """A fixed random sample of `n` reviews in a fixed random order.

    round(n * negative_share) of them are negative (label 0), the rest positive. The
    sample for a smaller `n` is not a prefix of the sample for a larger one, but for a
    given (n, seed, negative_share) the indices and their order never change, so a run
    that stops early has graded a random part of the sample with the same mix of labels.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng([seed, 6])
    n_negative = int(round(n * negative_share))
    chosen = []
    for label, count in ((0, n_negative), (1, n - n_negative)):
        candidates = np.flatnonzero(labels == label)
        if count > candidates.size:
            raise ValueError(f"only {candidates.size} reviews with label {label}")
        chosen.append(rng.choice(candidates, size=count, replace=False))
    return rng.permutation(np.concatenate(chosen))


# ----------------------------------------------------------------------------------------
# Prompt, truncation, reading the answer
# ----------------------------------------------------------------------------------------


def truncate_ids(ids: list[int], max_tokens: int) -> tuple[list[int], list[int]]:
    """Split token ids into a head and a tail that together hold at most `max_tokens`.

    A review within the budget comes back whole as (ids, []). A longer one keeps its
    first ceil(max_tokens / 2) and its last floor(max_tokens / 2) tokens.
    """
    if len(ids) <= max_tokens:
        return list(ids), []
    head = (max_tokens + 1) // 2
    tail = max_tokens // 2
    return list(ids[:head]), (list(ids[-tail:]) if tail else [])


def truncate_review(tokenizer, text: str, max_tokens: int) -> tuple[str, int]:
    """Return (review text within the token budget, token count before truncation)."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    head, tail = truncate_ids(ids, max_tokens)
    if not tail and len(head) == len(ids):
        return text, len(ids)
    kept = tokenizer.decode(head).strip() + ELLIPSIS + tokenizer.decode(tail).strip()
    return kept, len(ids)


def build_prompt(tokenizer, review: str, question: str = DEFAULT_QUESTION) -> str:
    """The full prompt, ending where the model's answer begins."""
    question = QUESTIONS[question][0].format(review=review)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return PLAIN_TEMPLATE.format(question=question)


def answer_token_ids(tokenizer, word: str) -> list[int]:
    """Ids of the single tokens that spell `word`: with or without a leading space,
    lower case or capitalized. Variants that need more than one token are left out.
    """
    ids = []
    for variant in (word.lower(), word.capitalize()):
        for prefix in ("", " "):
            encoded = tokenizer(prefix + variant, add_special_tokens=False)["input_ids"]
            if len(encoded) == 1 and encoded[0] not in ids:
                ids.append(encoded[0])
    if not ids:
        raise ValueError(f"no single-token variant of {word!r} in this tokenizer")
    return ids


def yes_score(logits, yes_ids: list[int], no_ids: list[int]) -> np.ndarray:
    """p(yes) / (p(yes) + p(no)) from next-token logits of shape (..., vocabulary).

    Each probability is summed over the token variants of the word.
    """
    import torch

    logits = torch.as_tensor(logits).float()
    log_yes = torch.logsumexp(logits[..., yes_ids], dim=-1)
    log_no = torch.logsumexp(logits[..., no_ids], dim=-1)
    return torch.sigmoid(log_yes - log_no).numpy()


class Judge:
    """A loaded model and tokenizer that scores reviews one at a time."""

    def __init__(self, model, tokenizer, max_tokens: int = 400, question: str = DEFAULT_QUESTION):
        if question not in QUESTIONS:
            raise ValueError(f"question must be one of {sorted(QUESTIONS)}")
        self.question = question
        overlap = set(answer_token_ids(tokenizer, "yes")) & set(answer_token_ids(tokenizer, "no"))
        if overlap:
            raise ValueError("yes and no share a token id")
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.yes_ids = answer_token_ids(tokenizer, "yes")
        self.no_ids = answer_token_ids(tokenizer, "no")

    @classmethod
    def load(cls, name: str, max_tokens: int = 400, threads: int | None = None,
             question: str = DEFAULT_QUESTION):
        """Load from the local Hugging Face cache only (no network)."""
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, local_files_only=True, torch_dtype=torch.float32
        )
        model.eval()
        return cls(model, tokenizer, max_tokens, question)

    def score(self, text: str) -> tuple[float, int]:
        """Return (score, n_tokens) for one review."""
        import torch

        review, n_tokens = truncate_review(self.tokenizer, text, self.max_tokens)
        prompt = build_prompt(self.tokenizer, review, self.question)
        # The chat template already contains its special tokens.
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=not has_template)
        with torch.inference_mode():
            logits = self.model(**encoded).logits[0, -1]
        p_yes = float(yes_score(logits, self.yes_ids, self.no_ids))
        negative_answer = QUESTIONS[self.question][1]
        return (p_yes if negative_answer == "yes" else 1.0 - p_yes), n_tokens


# ----------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------


def score_path(model_name: str, score_dir=SCORE_DIR) -> Path:
    return Path(score_dir) / (model_name.replace("/", "__") + ".csv")


def read_scores(path):
    """The cache as a DataFrame (empty with the right columns if there is no file)."""
    import pandas as pd

    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_csv(path)
    # A run killed while writing can leave a broken last line.
    frame = frame.dropna(subset=COLUMNS)
    return frame.astype({"index": int, "label": int, "n_tokens": int, "score": float})


def check_settings(path, settings: dict) -> None:
    """Refuse to mix scores made with different settings in one cache.

    The settings of a cache are kept next to it in <model>.json. A cache that exists
    without that file (or with other settings) must be deleted by hand first.
    """
    import json

    path = Path(path)
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        with open(sidecar) as f:
            stored = json.load(f)
        if stored != settings:
            raise ValueError(
                f"{path} was written with other settings ({sidecar}); delete both files "
                "to grade again"
            )
    elif path.exists() and path.stat().st_size > 0:
        raise ValueError(f"{path} exists without {sidecar}; delete it to grade again")
    else:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with open(sidecar, "w") as f:
            json.dump(settings, f, indent=2)


def grade(judge, texts, labels, indices, path, log_every: int = 100, log=print) -> int:
    """Grade the reviews at `indices` that are not in the cache yet. Returns the number
    of reviews graded in this call. Each row is written and flushed as it is produced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set(read_scores(path)["index"].tolist())
    todo = [int(i) for i in indices if int(i) not in done]
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        # Make sure the file ends with a newline before appending.
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    start = time.time()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(COLUMNS)
        for count, index in enumerate(todo, start=1):
            score, n_tokens = judge.score(texts[index])
            writer.writerow([index, int(labels[index]), n_tokens, repr(score)])
            f.flush()
            if log_every and count % log_every == 0:
                rate = (time.time() - start) / count
                log(
                    f"  {count}/{len(todo)} graded, {rate:.2f} s per review, "
                    f"about {rate * (len(todo) - count) / 60:.0f} min left"
                )
    return len(todo)


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rarefail judge",
        description="Grade a fixed balanced sample of IMDB test reviews with each model.",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n", type=int, default=6000, help="reviews to grade per model")
    parser.add_argument(
        "--negative-share",
        type=float,
        default=0.5,
        help="share of negative reviews in the sample (default 0.5). The primary E6 "
        "setting is exact only with at least 4,000 non-negative and 300 negative "
        "reviews; a sample that large is better spent as, say, --n 5400 "
        "--negative-share 0.25",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=400, help="token budget per review")
    parser.add_argument(
        "--question",
        choices=sorted(QUESTIONS),
        default=DEFAULT_QUESTION,
        help="ask whether the review is positive (flag on 'no', default) or negative (flag on 'yes')",
    )
    parser.add_argument("--out", default=str(SCORE_DIR), help="directory of the score cache")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch threads")
    args = parser.parse_args(argv)

    data = load_imdb_test()
    texts = data["text"].tolist()
    labels = data["label"].to_numpy()
    indices = sample_indices(labels, args.n, args.seed, args.negative_share)

    # One model after another, never two at once: they would compete for the same cores.
    for name in args.models:
        path = score_path(name, args.out)
        already = len(set(read_scores(path)["index"]) & set(indices.tolist()))
        print(f"{name}: {already}/{len(indices)} already graded -> {path}", flush=True)
        if already == len(indices):
            continue
        check_settings(path, {"max_tokens": args.max_tokens, "question": QUESTIONS[args.question][0]})
        judge = Judge.load(name, max_tokens=args.max_tokens, threads=args.threads, question=args.question)
        start = time.time()
        graded = grade(judge, texts, labels, indices, path, log=lambda m: print(m, flush=True))
        print(f"{name}: graded {graded} reviews in {(time.time() - start) / 60:.1f} min", flush=True)
        del judge
    return 0


if __name__ == "__main__":
    sys.exit(main())
