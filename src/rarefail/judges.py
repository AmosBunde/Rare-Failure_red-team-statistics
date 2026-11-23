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

The cut-off is not fixed at 0.5 (PLAN.md, amendment 3): the smallest model says "yes" to
nearly everything, so at 0.5 it flags almost nothing. `--tune` grades IMDB training
reviews, half per label, and writes for each model the cut-off that maximizes Youden's J
(TPR - FPR) on them. E6 flags a test review when its score is above that cut-off.

Files, per model (the model name with "/" replaced by "__"):

    data/judge_scores/<model>.csv              index, label, n_tokens, score (test reviews)
    data/judge_scores/<model>.json             settings of that cache
    data/judge_scores/tune/<model>.csv         the same for the training reviews
    data/judge_scores/tune/<model>.json
    data/judge_scores/tune/<model>.cutoff.json the cut-off with its tuning TPR and FPR

`index` is the row in the IMDB split, `n_tokens` the length of the review in the model's
own tokens before truncation. An interrupted run continues where it stopped. data/ is not
under version control, so after every run the files are copied to results/judge_scores/,
from which E6 can be recomputed.

    rarefail judge --tune --n 100 --max-tokens 150 --seed 2026
    rarefail judge --n 1200 --negative-share 0.3 --max-tokens 150 --seed 2026
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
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
EXPORT_DIR = Path("results/judge_scores")
TUNE_SUBDIR = "tune"
IMDB_GLOB = "~/.cache/huggingface/hub/datasets--imdb/snapshots/*/plain_text/{split}-00000-of-00001.parquet"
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
# Reviews per forward pass. Batched and one-at-a-time scores were compared on five
# training reviews of mixed length for each of the three models: they agree to 1e-5.
DEFAULT_BATCH_SIZE = 4
# Used when a tokenizer has no chat template (only the tiny models used in tests).
PLAIN_TEMPLATE = "{question}\nAnswer:"
ELLIPSIS = " ... "


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------


def imdb_path(split: str = "test") -> str:
    pattern = IMDB_GLOB.format(split=split)
    paths = sorted(glob.glob(os.path.expanduser(pattern)))
    if not paths:
        raise FileNotFoundError(f"IMDB {split} parquet not found at {pattern}")
    return paths[-1]


def load_imdb(split: str = "test"):
    """An IMDB split ("test" or "train") as a DataFrame with columns text, label
    (0 = negative)."""
    import pandas as pd

    return pd.read_parquet(imdb_path(split), columns=["text", "label"])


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
    """A loaded model and tokenizer that scores reviews."""

    def __init__(self, model, tokenizer, max_tokens: int = 150, question: str = DEFAULT_QUESTION):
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
    def load(cls, name: str, max_tokens: int = 150, threads: int | None = None,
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
        return self.score_batch([text])[0]

    def score_batch(self, texts: list[str]) -> list[tuple[float, int]]:
        """Return (score, n_tokens) for each review, from one forward pass.

        Prompts of different lengths are padded on the left and the padding is masked,
        so the answer is read at the last position of every row. This gives the same
        scores as one review at a time (up to rounding) for models whose position
        encoding is relative, which holds for the three models of the study; it does not
        hold for models with absolute position embeddings such as GPT-2.
        """
        import torch

        prompts, lengths = [], []
        for text in texts:
            review, n_tokens = truncate_review(self.tokenizer, text, self.max_tokens)
            prompts.append(build_prompt(self.tokenizer, review, self.question))
            lengths.append(n_tokens)
        # The chat template already contains its special tokens.
        has_template = bool(getattr(self.tokenizer, "chat_template", None))
        if len(prompts) == 1:
            encoded = self.tokenizer(prompts[0], return_tensors="pt", add_special_tokens=not has_template)
        else:
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            encoded = self.tokenizer(
                prompts, return_tensors="pt", padding=True, add_special_tokens=not has_template
            )
        with torch.inference_mode():
            logits = self.model(**encoded).logits[:, -1]
        p_yes = yes_score(logits, self.yes_ids, self.no_ids)
        negative_answer = QUESTIONS[self.question][1]
        scores = p_yes if negative_answer == "yes" else 1.0 - p_yes
        return [(float(score), n) for score, n in zip(scores, lengths)]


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


def grade(judge, texts, labels, indices, path, log_every: int = 100, log=print, batch_size: int = 1) -> int:
    """Grade the reviews at `indices` that are not in the cache yet. Returns the number
    of reviews graded in this call. Rows are written and flushed as they are produced,
    in the order of `indices`, `batch_size` reviews per forward pass.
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
        count = 0
        for at in range(0, len(todo), batch_size):
            batch = todo[at : at + batch_size]
            if batch_size == 1:
                results = [judge.score(texts[batch[0]])]
            else:
                results = judge.score_batch([texts[i] for i in batch])
            for index, (score, n_tokens) in zip(batch, results):
                writer.writerow([index, int(labels[index]), n_tokens, repr(score)])
            f.flush()
            before, count = count, count + len(batch)
            if log_every and count // log_every > before // log_every:
                rate = (time.time() - start) / count
                log(
                    f"  {count}/{len(todo)} graded, {rate:.2f} s per review, "
                    f"about {rate * (len(todo) - count) / 60:.0f} min left"
                )
    return len(todo)


# ----------------------------------------------------------------------------------------
# Cut-off
# ----------------------------------------------------------------------------------------


def cutoff_path(model_name: str, score_dir=SCORE_DIR) -> Path:
    return Path(score_dir) / TUNE_SUBDIR / (model_name.replace("/", "__") + ".cutoff.json")


def youden_cutoff(scores, labels) -> dict:
    """The cut-off c that maximizes Youden's J = TPR - FPR for the rule "flag when
    score > c", where a negative review (label 0) is what should be flagged.

    J only changes when c crosses a score, so the candidates are the midpoints between
    neighboring distinct scores, and 0.5. Among candidates with the same J the one
    closest to 0.5 is taken.
    """
    scores = np.asarray(scores, dtype=float)
    negative = np.asarray(labels) == 0
    if negative.all() or not negative.any():
        raise ValueError("tuning needs reviews of both labels")
    distinct = np.unique(scores)
    candidates = np.append((distinct[:-1] + distinct[1:]) / 2.0, 0.5)
    flagged = scores[None, :] > candidates[:, None]
    tpr = flagged[:, negative].mean(axis=1)
    fpr = flagged[:, ~negative].mean(axis=1)
    j = tpr - fpr
    best = np.flatnonzero(j >= j.max() - 1e-12)
    pick = best[np.argmin(np.abs(candidates[best] - 0.5))]
    return {
        "cutoff": float(candidates[pick]),
        "youden_j": float(j[pick]),
        "tpr": float(tpr[pick]),
        "fpr": float(fpr[pick]),
        "n_negative": int(negative.sum()),
        "n_positive": int((~negative).sum()),
    }


def write_cutoff(model_name: str, score_dir, settings: dict, seed: int) -> dict:
    """Compute the cut-off from the tuning cache of a model and write its json."""
    frame = read_scores(score_path(model_name, Path(score_dir) / TUNE_SUBDIR))
    result = {
        "model": model_name,
        **youden_cutoff(frame["score"], frame["label"]),
        "rule": "flag when score > cutoff; cutoff maximizes Youden's J, ties closest to 0.5",
        "source": f"{len(frame)} IMDB training reviews",
        "seed": seed,
        **settings,
    }
    path = cutoff_path(model_name, score_dir)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return result


def read_cutoff(model_name: str, score_dir=SCORE_DIR) -> dict:
    path = cutoff_path(model_name, score_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"no cut-off for {model_name} at {path}; run `rarefail judge --tune` first"
        )
    with open(path) as f:
        return json.load(f)


def export_scores(score_dir=SCORE_DIR, export_dir=EXPORT_DIR) -> list[Path]:
    """Copy the score files, their settings and the cut-offs to `export_dir`.

    data/ is not under version control; results/judge_scores/ is, so that E6 can be
    recomputed from the repository alone.
    """
    score_dir, export_dir = Path(score_dir), Path(export_dir)
    copied = []
    for sub in ("", TUNE_SUBDIR):
        source = score_dir / sub
        if not source.is_dir():
            continue
        for path in sorted(source.iterdir()):
            if path.suffix in (".csv", ".json"):
                (export_dir / sub).mkdir(parents=True, exist_ok=True)
                copied.append(Path(shutil.copy2(path, export_dir / sub / path.name)))
    return copied


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rarefail judge",
        description="Grade a fixed random sample of IMDB reviews with each model: test "
        "reviews for E6, or with --tune training reviews to set each model's cut-off.",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--tune", action="store_true", help="grade training reviews and write the cut-offs")
    parser.add_argument("--n", type=int, default=1200, help="reviews to grade per model")
    parser.add_argument(
        "--negative-share",
        type=float,
        default=None,
        help="share of negative reviews in the sample (default 0.3, or 0.5 with --tune)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=150, help="token budget per review")
    parser.add_argument(
        "--question",
        choices=sorted(QUESTIONS),
        default=DEFAULT_QUESTION,
        help="ask whether the review is positive (flag on 'no', default) or negative (flag on 'yes')",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="reviews per forward pass")
    parser.add_argument("--out", default=str(SCORE_DIR), help="directory of the score cache")
    parser.add_argument(
        "--export", default=str(EXPORT_DIR), help="directory for the copy kept in the repository ('' for none)"
    )
    parser.add_argument("--threads", type=int, default=None, help="PyTorch threads")
    args = parser.parse_args(argv)

    split = "train" if args.tune else "test"
    share = args.negative_share if args.negative_share is not None else (0.5 if args.tune else 0.3)
    cache_dir = Path(args.out) / TUNE_SUBDIR if args.tune else Path(args.out)
    settings = {"max_tokens": args.max_tokens, "question": QUESTIONS[args.question][0]}

    data = load_imdb(split)
    texts = data["text"].tolist()
    labels = data["label"].to_numpy()
    indices = sample_indices(labels, args.n, args.seed, share)

    # One model after another, never two at once: they would compete for the same cores.
    for name in args.models:
        path = score_path(name, cache_dir)
        already = len(set(read_scores(path)["index"]) & set(indices.tolist()))
        print(f"{name}: {already}/{len(indices)} {split} reviews already graded -> {path}", flush=True)
        check_settings(path, settings)
        if already < len(indices):
            judge = Judge.load(name, max_tokens=args.max_tokens, threads=args.threads, question=args.question)
            start = time.time()
            graded = grade(
                judge, texts, labels, indices, path,
                log=lambda m: print(m, flush=True), batch_size=args.batch_size,
            )
            print(f"{name}: graded {graded} reviews in {(time.time() - start) / 60:.1f} min", flush=True)
            del judge
        if args.tune:
            cutoff = write_cutoff(name, args.out, settings, args.seed)
            print(
                f"{name}: cut-off {cutoff['cutoff']:.4f} (tuning TPR {cutoff['tpr']:.2f}, "
                f"FPR {cutoff['fpr']:.2f}) -> {cutoff_path(name, args.out)}",
                flush=True,
            )
    if args.export:
        copied = export_scores(args.out, args.export)
        print(f"copied {len(copied)} files to {args.export}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
