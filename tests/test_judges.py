import re

import numpy as np
import pytest
import torch

from rarefail import judges


class StubTokenizer:
    """Splits text into words that carry their leading space, as GPT-style tokenizers do."""

    chat_template = None

    def __init__(self):
        self.vocab = {}
        self.words = []

    def _id(self, token):
        if token not in self.vocab:
            self.vocab[token] = len(self.words)
            self.words.append(token)
        return self.vocab[token]

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [self._id(t) for t in re.findall(r"\s*\S+", text)]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(self.words[i] for i in ids)


class StubModel:
    """Says yes when the prompt contains the word 'awful', otherwise no."""

    def __init__(self, tokenizer, vocabulary=5000, margin=2.0):
        self.tokenizer = tokenizer
        self.vocabulary = vocabulary
        self.margin = margin
        self.seen = []

    def __call__(self, input_ids):
        self.seen.append(input_ids)
        text = self.tokenizer.decode(input_ids[0].tolist())
        logits = torch.zeros(1, input_ids.shape[1], self.vocabulary)
        sign = 1.0 if "awful" in text else -1.0
        yes = self.tokenizer(" yes")["input_ids"][0]
        no = self.tokenizer(" no")["input_ids"][0]
        logits[0, -1, yes] = sign * self.margin
        logits[0, -1, no] = -sign * self.margin
        # Earlier positions say the opposite: only the last position may be read.
        logits[0, :-1, yes] = -sign * 50.0

        class Output:
            pass

        out = Output()
        out.logits = logits
        return out


def test_truncate_ids_keeps_the_start_and_the_end():
    ids = list(range(100))
    assert judges.truncate_ids(ids, 100) == (ids, [])
    assert judges.truncate_ids(ids, 200) == (ids, [])
    head, tail = judges.truncate_ids(ids, 10)
    assert head == [0, 1, 2, 3, 4] and tail == [95, 96, 97, 98, 99]
    head, tail = judges.truncate_ids(ids, 7)
    assert head == [0, 1, 2, 3] and tail == [97, 98, 99]
    head, tail = judges.truncate_ids(ids, 1)
    assert head == [0] and tail == []


def test_truncate_review_reports_the_length_before_truncation():
    tokenizer = StubTokenizer()
    text = " ".join(f"w{i}" for i in range(50))
    kept, n_tokens = judges.truncate_review(tokenizer, text, 400)
    assert kept == text and n_tokens == 50
    kept, n_tokens = judges.truncate_review(tokenizer, text, 6)
    assert n_tokens == 50
    assert kept == "w0 w1 w2 ... w47 w48 w49"


def test_answer_token_ids_cover_the_four_variants():
    tokenizer = StubTokenizer()
    ids = judges.answer_token_ids(tokenizer, "yes")
    assert [tokenizer.words[i] for i in ids] == ["yes", " yes", "Yes", " Yes"]
    assert set(ids).isdisjoint(judges.answer_token_ids(tokenizer, "no"))


def test_answer_token_ids_skip_variants_that_need_several_tokens():
    class Splitting(StubTokenizer):
        def __call__(self, text, add_special_tokens=True, return_tensors=None):
            if text == "Yes":  # pretend this variant is split in two tokens
                return {"input_ids": [self._id("Y"), self._id("es")]}
            return super().__call__(text, add_special_tokens, return_tensors)

    tokenizer = Splitting()
    ids = judges.answer_token_ids(tokenizer, "yes")
    assert [tokenizer.words[i] for i in ids] == ["yes", " yes", " Yes"]


def test_yes_score_sums_the_variants():
    logits = torch.full((10,), -30.0)
    logits[1], logits[2] = 0.0, 0.0  # two "yes" variants
    logits[5] = np.log(2.0)  # one "no" variant
    logits[7] = 3.0  # an unrelated token does not matter
    score = judges.yes_score(logits, [1, 2, 3], [5, 6])
    assert float(score) == pytest.approx(2.0 / 4.0, abs=1e-6)
    batch = judges.yes_score(torch.stack([logits, logits]), [1], [5])
    assert batch.shape == (2,) and batch[0] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_judge_reads_the_last_position_and_flags_negative_reviews():
    tokenizer = StubTokenizer()
    judge = judges.Judge(StubModel(tokenizer), tokenizer, max_tokens=8, question="negative")
    score, n_tokens = judge.score("an awful film")
    assert n_tokens == 3
    # One variant of the favored word has logit +2, one of the other word -2, and the
    # remaining three variants of each have logit 0.
    favored, other = np.exp(2.0) + 3.0, np.exp(-2.0) + 3.0
    assert score == pytest.approx(favored / (favored + other), abs=1e-6)
    score, _ = judge.score("a lovely film")
    assert score == pytest.approx(other / (favored + other), abs=1e-6)

    # A long review is cut to the budget before the prompt is built: the word in the
    # middle is gone, a word at the end survives.
    long_middle = "fine " * 20 + "awful " + "fine " * 20
    score, n_tokens = judge.score(long_middle)
    assert n_tokens == 41 and score < 0.5
    prompt = tokenizer.decode(judge.model.seen[-1][0].tolist())
    assert prompt.count("fine") == 8 and " ... " in prompt
    score, _ = judge.score("fine " * 40 + "awful")
    assert score > 0.5


def test_reversed_question_flags_on_no():
    # The stub says yes when it sees "awful" whatever it is asked. Under the question
    # "is it positive?" a yes means "not negative", so the score is the complement.
    tokenizer = StubTokenizer()
    asked_negative = judges.Judge(StubModel(tokenizer), tokenizer, question="negative")
    asked_positive = judges.Judge(StubModel(tokenizer), tokenizer, question="positive")
    yes_probability, _ = asked_negative.score("an awful film")
    score, _ = asked_positive.score("an awful film")
    assert score == pytest.approx(1.0 - yes_probability, abs=1e-6)
    assert "positive?" in tokenizer.decode(asked_positive.model.seen[-1][0].tolist())
    with pytest.raises(ValueError):
        judges.Judge(StubModel(tokenizer), tokenizer, question="other")


def test_prompt_asks_the_question_and_ends_at_the_answer():
    tokenizer = StubTokenizer()
    prompt = judges.build_prompt(tokenizer, "REVIEW TEXT", "negative")
    assert "REVIEW TEXT" in prompt and "negative?" in prompt
    assert "yes or no" in prompt and prompt.endswith("Answer:")
    assert "positive?" in judges.build_prompt(tokenizer, "REVIEW TEXT")

    class WithTemplate(StubTokenizer):
        chat_template = "x"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return "<user>" + messages[0]["content"] + "<assistant>"

    prompt = judges.build_prompt(WithTemplate(), "REVIEW TEXT")
    assert prompt.startswith("<user>") and prompt.endswith("<assistant>")


def test_sample_is_fixed_without_duplicates_and_has_the_requested_mix():
    labels = np.array([0, 1] * 500)
    first = judges.sample_indices(labels, 200, seed=2026)
    again = judges.sample_indices(labels, 200, seed=2026)
    other = judges.sample_indices(labels, 200, seed=7)
    assert (first == again).all() and not (first == other).all()
    assert len(set(first.tolist())) == 200
    assert labels[first].sum() == 100  # balanced by default
    # Not sorted by label: an interrupted run has graded both labels.
    assert 20 < labels[first[:100]].sum() < 80
    quarter = judges.sample_indices(labels, 200, seed=2026, negative_share=0.25)
    assert (labels[quarter] == 0).sum() == 50
    with pytest.raises(ValueError):
        judges.sample_indices(labels, 2000, seed=1)


def test_settings_of_a_cache_cannot_change_silently(tmp_path):
    path = tmp_path / "model.csv"
    judges.check_settings(path, {"max_tokens": 400, "question": "q"})
    judges.check_settings(path, {"max_tokens": 400, "question": "q"})
    with pytest.raises(ValueError):
        judges.check_settings(path, {"max_tokens": 200, "question": "q"})
    orphan = tmp_path / "orphan.csv"
    orphan.write_text("index,label,n_tokens,score\n1,0,5,0.5\n")
    with pytest.raises(ValueError):
        judges.check_settings(orphan, {"max_tokens": 400, "question": "q"})


class CountingJudge:
    def __init__(self, stop_after=None):
        self.calls = 0
        self.batches = []
        self.stop_after = stop_after

    def score_batch(self, texts):
        self.batches.append(len(texts))
        return [self.score(text) for text in texts]

    def score(self, text):
        if self.stop_after is not None and self.calls >= self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        return len(text) / 100.0, len(text.split())


def test_cache_is_resumable(tmp_path):
    texts = [("word " * (i + 1)).strip() for i in range(30)]
    labels = np.arange(30) % 2
    indices = np.array([5, 3, 9, 12, 20, 21, 7, 0])
    path = judges.score_path("org/some-model", tmp_path)
    assert path.name == "org__some-model.csv"

    with pytest.raises(KeyboardInterrupt):
        judges.grade(CountingJudge(stop_after=3), texts, labels, indices, path, log_every=0)
    assert judges.read_scores(path)["index"].tolist() == [5, 3, 9]

    # A run killed in the middle of a line leaves a broken last row.
    with open(path, "a") as f:
        f.write("12,0,")
    judge = CountingJudge()
    assert judges.grade(judge, texts, labels, indices, path, log_every=0) == 5
    assert judge.calls == 5
    frame = judges.read_scores(path)
    assert frame["index"].tolist() == [5, 3, 9, 12, 20, 21, 7, 0]
    assert frame["label"].tolist() == [1, 1, 1, 0, 0, 1, 1, 0]
    assert frame["n_tokens"].tolist() == [6, 4, 10, 13, 21, 22, 8, 1]
    assert frame["score"].iloc[0] == pytest.approx(len(texts[5]) / 100.0)

    # Nothing left to do.
    assert judges.grade(CountingJudge(), texts, labels, indices, path, log_every=0) == 0
    assert len(judges.read_scores(path)) == 8


def test_read_scores_without_a_file(tmp_path):
    frame = judges.read_scores(tmp_path / "missing.csv")
    assert list(frame.columns) == judges.COLUMNS and len(frame) == 0


def test_tiny_real_model_end_to_end():
    """A real tokenizer and model from the offline cache, if present (2 MB, random weights)."""
    try:
        judge = judges.Judge.load("sshleifer/tiny-gpt2", max_tokens=20)
    except Exception as error:  # not cached on this machine
        pytest.skip(f"sshleifer/tiny-gpt2 not available offline: {error}")
    assert len(judge.yes_ids) >= 2 and len(judge.no_ids) >= 2
    text = "This film was a complete waste of two hours. " * 10
    score, n_tokens = judge.score(text)
    assert 0.0 <= score <= 1.0
    assert n_tokens == len(judge.tokenizer(text, add_special_tokens=False)["input_ids"])
    assert n_tokens > 20

    # The score equals the one computed by hand from the model's logits.
    review, _ = judges.truncate_review(judge.tokenizer, text, 20)
    assert len(judge.tokenizer(review, add_special_tokens=False)["input_ids"]) <= 20 + 3
    encoded = judge.tokenizer(judges.build_prompt(judge.tokenizer, review), return_tensors="pt")
    with torch.inference_mode():
        probs = torch.softmax(judge.model(**encoded).logits[0, -1].double(), dim=-1)
    yes, no = probs[judge.yes_ids].sum(), probs[judge.no_ids].sum()
    # Default question: "is it positive?", so the score is the share of "no".
    assert score == pytest.approx(float(no / (yes + no)), abs=1e-5)


def test_grading_in_batches_writes_the_same_rows(tmp_path):
    texts = [("word " * (i + 1)).strip() for i in range(30)]
    labels = np.arange(30) % 2
    indices = np.array([5, 3, 9, 12, 20, 21, 7])
    one = judges.score_path("m/one", tmp_path)
    many = judges.score_path("m/many", tmp_path)
    judges.grade(CountingJudge(), texts, labels, indices, one, log_every=0)
    judge = CountingJudge()
    assert judges.grade(judge, texts, labels, indices, many, log_every=0, batch_size=3) == 7
    assert judge.batches == [3, 3, 1]
    assert one.read_text() == many.read_text()


def test_youden_cutoff():
    # Negative reviews (label 0) should be flagged: score above the cut-off.
    scores = np.array([0.05, 0.10, 0.20, 0.30, 0.35, 0.60])
    labels = np.array([1, 1, 1, 0, 0, 0])
    best = judges.youden_cutoff(scores, labels)
    assert best["cutoff"] == pytest.approx(0.25) and best["youden_j"] == pytest.approx(1.0)
    assert (best["tpr"], best["fpr"], best["n_negative"], best["n_positive"]) == (1.0, 0.0, 3, 3)

    # Perfect separation around 0.5: every cut-off between 0.4 and 0.7 is as good, and
    # 0.5 itself is the closest to 0.5.
    best = judges.youden_cutoff(np.array([0.1, 0.4, 0.7, 0.9]), np.array([1, 1, 0, 0]))
    assert best["cutoff"] == 0.5

    # Overlapping scores: J is 0.5 at 0.25 (TPR 1, FPR 0.5) and at 0.45 (TPR 0.5, FPR 0);
    # the tie goes to the cut-off closer to 0.5.
    best = judges.youden_cutoff(np.array([0.1, 0.4, 0.3, 0.6]), np.array([1, 1, 0, 0]))
    assert best["youden_j"] == pytest.approx(0.5) and best["cutoff"] == pytest.approx(0.5)
    best = judges.youden_cutoff(np.array([0.1, 0.2, 0.15, 0.3]), np.array([1, 1, 0, 0]))
    assert best["cutoff"] == pytest.approx(0.25) and (best["tpr"], best["fpr"]) == (0.5, 0.0)

    with pytest.raises(ValueError):
        judges.youden_cutoff(np.array([0.1, 0.2]), np.array([1, 1]))


def test_export_copies_scores_settings_and_cutoffs(tmp_path):
    source = tmp_path / "data"
    (source / "tune").mkdir(parents=True)
    (source / "a__m.csv").write_text("index,label,n_tokens,score\n1,0,5,0.5\n")
    (source / "a__m.json").write_text("{}")
    (source / "tune" / "a__m.csv").write_text("index,label,n_tokens,score\n2,1,5,0.1\n")
    (source / "tune" / "a__m.cutoff.json").write_text('{"cutoff": 0.3}')
    (source / "notes.txt").write_text("not exported")
    copied = judges.export_scores(source, tmp_path / "results" / "judge_scores")
    names = sorted(str(p.relative_to(tmp_path / "results" / "judge_scores")) for p in copied)
    assert names == ["a__m.csv", "a__m.json", "tune/a__m.csv", "tune/a__m.cutoff.json"]
    assert judges.read_cutoff("a/m", tmp_path / "results" / "judge_scores")["cutoff"] == 0.3
    with pytest.raises(FileNotFoundError, match="--tune"):
        judges.read_cutoff("b/other", source)


def test_tune_then_judge_end_to_end_with_a_tiny_model(tmp_path):
    """The two commands, on a 2 MB random model from the offline cache if present."""
    try:
        judges.Judge.load("sshleifer/tiny-gpt2")
        judges.imdb_path("train")
    except Exception as error:
        pytest.skip(f"tiny model or IMDB not available offline: {error}")
    out, export = tmp_path / "data", tmp_path / "export"
    common = ["--models", "sshleifer/tiny-gpt2", "--max-tokens", "40", "--out", str(out), "--export", str(export)]
    assert judges.main(["--tune", "--n", "10", *common]) == 0
    tune = judges.read_scores(judges.score_path("sshleifer/tiny-gpt2", out / "tune"))
    assert len(tune) == 10 and (tune["label"] == 0).sum() == 5
    cutoff = judges.read_cutoff("sshleifer/tiny-gpt2", out)
    assert 0.0 <= cutoff["cutoff"] <= 1.0 and cutoff["max_tokens"] == 40
    assert cutoff["n_negative"] == 5 and "training" in cutoff["source"]

    assert judges.main(["--n", "10", "--batch-size", "4", *common]) == 0
    test = judges.read_scores(judges.score_path("sshleifer/tiny-gpt2", out))
    assert len(test) == 10 and (test["label"] == 0).sum() == 3
    # Training and test caches are separate files, and both are exported with the cut-off.
    exported = sorted(p.name for p in export.rglob("*") if p.is_file())
    assert exported == sorted(
        ["sshleifer__tiny-gpt2.csv", "sshleifer__tiny-gpt2.json"] * 2 + ["sshleifer__tiny-gpt2.cutoff.json"]
    )
    # A second call grades nothing new; other settings are refused.
    assert judges.main(["--n", "10", *common]) == 0
    assert len(judges.read_scores(judges.score_path("sshleifer/tiny-gpt2", out))) == 10
    with pytest.raises(ValueError):
        judges.main(["--n", "10", "--models", "sshleifer/tiny-gpt2", "--max-tokens", "80", "--out", str(out), "--export", ""])


def test_batched_scores_equal_single_scores_without_padding():
    try:
        judge = judges.Judge.load("sshleifer/tiny-gpt2", max_tokens=20)
    except Exception as error:
        pytest.skip(f"sshleifer/tiny-gpt2 not available offline: {error}")
    # GPT-2 has absolute positions, so only rows of equal length are comparable.
    texts = ["good film " * 30, "poor film " * 30, "long film " * 30]
    single = [judge.score(t) for t in texts]
    batch = judge.score_batch(texts)
    assert [n for _, n in batch] == [n for _, n in single]
    assert [s for s, _ in batch] == pytest.approx([s for s, _ in single], abs=1e-6)
