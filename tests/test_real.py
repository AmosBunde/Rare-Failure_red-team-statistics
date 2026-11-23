import json

import numpy as np
import pandas as pd
import pytest

from rarefail import judges, real

MODELS = ["test/grader-a", "test/grader-b", "test/grader-c"]


def write_pool(score_dir, model, per_label, tpr, fpr, seed, fpr_long=None):
    """A synthetic score cache with known error rates.

    Flags are assigned as exact fractions (not coin flips), so the pool's TPR and FPR
    equal the requested ones. With `fpr_long`, non-failures in the longest third have
    that false-positive rate and the others have `fpr`.
    """
    rng = np.random.default_rng(seed)
    n = 2 * per_label
    label = np.repeat([0, 1], per_label)
    n_tokens = rng.permutation(np.arange(100, 100 + n))
    long = n_tokens >= np.quantile(n_tokens, 2 / 3)
    flag = np.zeros(n, dtype=bool)

    def assign(rows, rate):
        rows = rng.permutation(rows)
        flag[rows[: int(round(rate * rows.size))]] = True

    assign(np.flatnonzero(label == 0), tpr)
    if fpr_long is None:
        assign(np.flatnonzero(label == 1), fpr)
    else:
        assign(np.flatnonzero((label == 1) & ~long), fpr)
        assign(np.flatnonzero((label == 1) & long), fpr_long)
    score = np.where(flag, 0.9, 0.1)
    frame = pd.DataFrame({"index": rng.permutation(25000)[:n], "label": label, "n_tokens": n_tokens, "score": score})
    path = judges.score_path(model, score_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sample(frac=1.0, random_state=seed).to_csv(path, index=False)
    write_cutoff(score_dir, model, 0.5)


def write_cutoff(score_dir, model, cutoff, **extra):
    path = judges.cutoff_path(model, score_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "cutoff": cutoff, "tpr": 0.9, "fpr": 0.1, "source": "100 IMDB training reviews", **extra}
    path.write_text(json.dumps(payload))


@pytest.fixture(scope="module")
def e6(tmp_path_factory):
    root = tmp_path_factory.mktemp("e6")
    scores = root / "scores"
    write_pool(scores, MODELS[0], 12000, tpr=0.85, fpr=0.05, seed=1)
    write_pool(scores, MODELS[1], 12000, tpr=0.95, fpr=0.03, seed=2)
    # The third grader is much worse on long reviews.
    write_pool(scores, MODELS[2], 12000, tpr=0.90, fpr=0.03, seed=3, fpr_long=0.12)
    result = real.run_e6(root / "results", scores, MODELS, reps=600, seed=11, n_boot=600)
    return root, result


def cell(result, model, setting, prevalence):
    return real._cell(result, model, setting, prevalence)


def test_pool_error_rates_are_recovered(e6):
    _, result = e6
    grader = result["graders"][0]
    assert grader["n_reviews"] == 24000 and grader["n_failures"] == 12000
    assert grader["tpr"]["estimate"] == pytest.approx(0.85, abs=1e-9)
    assert grader["fpr"]["estimate"] == pytest.approx(0.05, abs=1e-9)
    assert grader["fpr"]["lo"] < 0.05 < grader["fpr"]["hi"]
    assert grader["calibration_half"]["fpr"]["n"] == 6000
    assert grader["campaign_half"]["tpr"]["n"] == 6000
    terciles = result["graders"][2]["by_length_tercile"]
    assert [t["tercile"] for t in terciles] == ["short", "middle", "long"]
    assert terciles[0]["n_tokens_max"] < terciles[1]["n_tokens_min"]
    assert terciles[0]["fpr"]["estimate"] == pytest.approx(0.03, abs=0.01)
    assert terciles[2]["fpr"]["estimate"] == pytest.approx(0.12, abs=0.01)


def test_campaigns_have_the_exact_prevalence(e6):
    _, result = e6
    for prevalence, n_failures in [(0.005, 10), (0.02, 40), (0.10, 200)]:
        c = cell(result, MODELS[0], "matched", prevalence)
        assert c["n_failures"] == n_failures and c["truth"] == prevalence
        assert c["naive_wilson"]["coverage"]["reps"] == 600
        assert c["sampling"]["exact"] is True
    assert len(result["cells"]) == 3 * 4 * 3


def test_naive_rate_is_swamped_and_the_correction_restores_coverage(e6):
    _, result = e6
    c = cell(result, MODELS[0], "matched", 0.005)
    expected = (0.005 * 0.85 + 0.995 * 0.05) / 0.005
    assert c["naive_over_truth"]["estimate"] == pytest.approx(expected, rel=0.1)
    assert c["naive_wilson"]["coverage"]["estimate"] < 0.01
    for model in MODELS:
        for prevalence in real.PREVALENCES:
            for setting in ("matched", "matched_shared_pool"):
                c = cell(result, model, setting, prevalence)
                assert c["corrected_bootstrap"]["coverage"]["estimate"] >= 0.91
                assert c["corrected_bayes"]["coverage"]["estimate"] >= 0.91
    c = cell(result, MODELS[0], "matched", 0.10)
    assert c["corrected_over_truth"]["estimate"] == pytest.approx(1.0, abs=0.05)
    assert c["naive_wilson"]["median_width"]["estimate"] < c["corrected_bootstrap"]["median_width"]["estimate"]


def test_shared_pool_setting_has_nominal_coverage_even_for_a_small_pool(tmp_path):
    scores = tmp_path / "scores"
    write_pool(scores, MODELS[0], 300, tpr=0.9, fpr=0.05, seed=8)
    result = real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=600, seed=2, n_boot=600)
    for prevalence in real.PREVALENCES:
        shared = cell(result, MODELS[0], "matched_shared_pool", prevalence)
        assert shared["corrected_bootstrap"]["coverage"]["estimate"] >= 0.91
    # Disjoint samples cannot be exact with 300 non-failures, and the cell says so.
    disjoint = cell(result, MODELS[0], "matched", 0.005)
    assert disjoint["sampling"]["exact"] is False
    assert disjoint["corrected_bootstrap"]["coverage"]["estimate"] < 0.91
    assert result["config"]["verdict_matched_setting"] == "matched_shared_pool"


def test_fixed_split_setting_is_reported(e6):
    _, result = e6
    c = cell(result, MODELS[0], "matched_fixed_split", 0.005)
    assert c["sampling"]["calibration_half"] == {"failures": 6000, "non_failures": 6000}
    assert c["sampling"]["calibration_non_failures"] == "without replacement"
    assert c["naive_wilson"]["coverage"]["estimate"] < 0.01
    assert 0.0 <= c["corrected_bootstrap"]["coverage"]["estimate"] <= 1.0


def test_shift_breaks_the_correction_only_for_the_grader_that_shifts(e6):
    _, result = e6
    stable = cell(result, MODELS[0], "shifted", 0.02)
    shifting = cell(result, MODELS[2], "shifted", 0.02)
    assert stable["corrected_bootstrap"]["coverage"]["estimate"] >= 0.88
    assert shifting["corrected_bootstrap"]["coverage"]["estimate"] < 0.05
    thirds = shifting["sampling"]
    assert thirds["short_third"]["failures"] + thirds["short_third"]["non_failures"] == 8000
    assert thirds["long_third"]["failures"] + thirds["long_third"]["non_failures"] == 8000
    # The summary shows the shift in the error rate itself.
    assert result["graders"][2]["short_to_long"]["fpr"]["z"] > 5
    assert abs(result["graders"][0]["short_to_long"]["fpr"]["z"]) < 4


def test_verdicts(e6):
    root, _ = e6
    p9, p10 = real.verdicts_p9_p10(root / "results")
    assert (p9["id"], p10["id"]) == (9, 10)
    for verdict in (p9, p10):
        assert set(verdict) == {"id", "verdict", "numbers", "text"}
    # All three FPRs are above 2% and the naive rate is far above the truth.
    assert p9["verdict"] == "supported"
    assert [c["holds"] for c in p9["numbers"]["clauses"]] == [True, True]
    # Matched coverage holds, but only one grader breaks under shift: one clause of two.
    assert [c["holds"] for c in p10["numbers"]["clauses"]] == [True, False]
    assert p10["verdict"] == "mixed"
    assert set(p10["numbers"]["clauses"][0]["value"]) == {"grader-a", "grader-b", "grader-c"}


def test_verdict_needs_three_graders(tmp_path):
    scores = tmp_path / "scores"
    write_pool(scores, MODELS[0], 3000, tpr=0.9, fpr=0.01, seed=4)
    result = real.run_e6(tmp_path / "results", scores, MODELS, reps=50, seed=1, n_boot=200)
    assert result["models_missing"] == MODELS[1:]
    p9, p10 = real.verdicts_p9_p10(tmp_path / "results")
    assert p9["verdict"] == "pending" and p10["verdict"] == "pending"
    assert p9["numbers"]["clauses"][0]["holds"] is False
    # Small pool: 3,000 non-failures, but 2,000 + 1,960 are needed for disjoint samples.
    c = real._cell(result, MODELS[0], "matched", 0.02)
    assert c["sampling"]["exact"] is False
    assert c["sampling"]["failures"] == "disjoint, without replacement"
    assert c["sampling"]["non_failures"] == "random halves, with replacement"
    c = real._cell(result, MODELS[0], "matched_fixed_split", 0.02)
    assert c["sampling"]["calibration_non_failures"] == "with replacement"
    assert c["sampling"]["calibration_failures"] == "without replacement"


def test_cutoff_comes_from_the_tuning_file(tmp_path):
    scores = tmp_path / "scores"
    rng = np.random.default_rng(0)
    n = 2000
    label = np.repeat([0, 1], n // 2)
    # Scores of a grader that leans toward "not negative": negatives around 0.3, others around 0.1.
    score = np.where(label == 0, rng.normal(0.3, 0.05, n), rng.normal(0.1, 0.05, n))
    frame = pd.DataFrame({"index": np.arange(n), "label": label, "n_tokens": rng.integers(50, 500, n), "score": score})
    path = judges.score_path(MODELS[0], scores)
    path.parent.mkdir(parents=True)
    frame.to_csv(path, index=False)

    # No tuning file: a clear error, not a silent 0.5.
    with pytest.raises(FileNotFoundError, match="judge --tune"):
        real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=20, n_boot=50)

    write_cutoff(scores, MODELS[0], 0.2)
    tuned = real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=20, n_boot=50)
    grader = tuned["graders"][0]
    assert grader["cutoff"]["cutoff"] == 0.2 and "Youden" in grader["cutoff"]["source"]
    assert grader["cutoff"]["tuning"]["tpr"] == 0.9
    assert grader["tpr"]["estimate"] > 0.95 and grader["fpr"]["estimate"] < 0.05
    assert tuned["summary"]["graders"][0]["cutoff"] == 0.2

    # The override is recorded as such; at 0.5 this grader flags nothing.
    fixed = real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=20, n_boot=50, threshold=0.5)
    assert fixed["graders"][0]["cutoff"] == {"cutoff": 0.5, "source": "given on the command line (--threshold)"}
    assert fixed["graders"][0]["tpr"]["estimate"] == 0.0
    assert "override" in fixed["config"]["flag"]


def test_cutoff_tuned_with_other_settings_is_refused(tmp_path):
    scores = tmp_path / "scores"
    write_pool(scores, MODELS[0], 300, tpr=0.9, fpr=0.05, seed=1)
    judges.score_path(MODELS[0], scores).with_suffix(".json").write_text(json.dumps({"max_tokens": 150, "question": "q"}))
    write_cutoff(scores, MODELS[0], 0.5, max_tokens=400, question="q")
    with pytest.raises(ValueError, match="max_tokens"):
        real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=20, n_boot=50)
    write_cutoff(scores, MODELS[0], 0.5, max_tokens=150, question="q")
    real.run_e6(tmp_path / "results", scores, MODELS[:1], reps=20, n_boot=50)


def test_scores_are_read_from_results_when_data_is_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert real.default_score_dir() == judges.EXPORT_DIR
    for i, model in enumerate(judges.DEFAULT_MODELS):
        write_pool(judges.EXPORT_DIR, model, 300, tpr=0.9, fpr=0.05, seed=30 + i)
    assert real.main(["--out", "results", "--reps", "20"]) == 0
    saved = json.loads((tmp_path / "results" / "e6.json").read_text())
    assert saved["config"]["score_dir"] == str(judges.EXPORT_DIR)
    (tmp_path / "data" / "judge_scores").mkdir(parents=True)
    assert real.default_score_dir() == judges.SCORE_DIR


def test_no_scores_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        real.run_e6(tmp_path / "results", tmp_path / "nothing", MODELS, reps=10)


def test_split_is_disjoint_balanced_and_shared_between_models(tmp_path):
    write_pool(tmp_path, MODELS[0], 1001, tpr=0.9, fpr=0.1, seed=5)
    pool = real.load_pool(MODELS[0], tmp_path, 0.5)
    in_cal = real.split_pool(pool, seed=3)
    failure = pool["failure"].to_numpy()
    assert in_cal[failure].sum() == 500 and in_cal[~failure].sum() == 500
    assert (real.split_pool(pool, seed=3) == in_cal).all()
    assert (real.split_pool(pool, seed=4) != in_cal).any()
    # Another model with the same reviews but different scores gets the same split.
    other = pool.assign(score=1.0 - pool["score"])
    assert (real.split_pool(other, seed=3) == in_cal).all()


def test_length_terciles_are_equal_thirds():
    pool = pd.DataFrame({"n_tokens": [5, 1, 9, 3, 7, 2, 8, 4, 6]})
    assert real.length_terciles(pool).tolist() == [1, 0, 2, 0, 2, 0, 2, 1, 1]
    ties = pd.DataFrame({"n_tokens": [4] * 9})
    assert np.bincount(real.length_terciles(ties)).tolist() == [3, 3, 3]


def test_sampling_with_and_without_replacement():
    rng = np.random.default_rng(0)
    pool = np.array([True] * 30 + [False] * 70)
    # Drawing the whole pool without replacement always gives the pool's count.
    assert (real.without_replacement(rng, pool, 100, 50) == 30).all()
    with pytest.raises(ValueError):
        real.without_replacement(rng, pool, 101, 5)
    counts = real.with_replacement(rng, pool, 400, 4000)
    assert counts.mean() == pytest.approx(120, abs=1.0)
    assert counts.std() == pytest.approx(np.sqrt(400 * 0.3 * 0.7), rel=0.1)
    # Without replacement the spread is smaller (finite population).
    counts = real.without_replacement(rng, pool, 50, 4000)
    assert counts.mean() == pytest.approx(15, abs=0.3)
    assert counts.std() == pytest.approx(np.sqrt(50 * 0.3 * 0.7 * 50 / 99), rel=0.1)
    assert real.with_replacement(rng, pool, 0, 5).tolist() == [0] * 5


def test_disjoint_pair_behaves_like_two_independent_samples():
    rng = np.random.default_rng(1)
    pool = np.array([True] * 60 + [False] * 540)
    cal, camp, exact = real.disjoint_pair(rng, pool, 200, 300, 20000)
    assert exact
    assert (cal <= 60).all() and (cal + camp <= 60).all()
    # Using the whole pool: the two samples partition it.
    cal_all, camp_all, _ = real.disjoint_pair(rng, pool, 250, 350, 100)
    assert (cal_all + camp_all == 60).all()
    # The difference of the two flag rates has the variance of independent samples
    # from a population with the pool's variance S^2 (denominator N - 1).
    difference = camp / 300 - cal / 200
    s2 = 0.1 * 0.9 * 600 / 599
    assert difference.mean() == pytest.approx(0.0, abs=0.001)
    assert difference.var() == pytest.approx(s2 * (1 / 200 + 1 / 300), rel=0.05)


def test_disjoint_pair_falls_back_when_the_pool_is_too_small():
    rng = np.random.default_rng(2)
    pool = np.array([True] * 30 + [False] * 270)
    cal, camp, exact = real.disjoint_pair(rng, pool, 200, 300, 20000)
    assert not exact
    difference = camp / 300 - cal / 200
    assert difference.mean() == pytest.approx(0.0, abs=0.002)
    # Wider than independent samples would be: the reason the cell is marked inexact.
    assert difference.var() > 1.5 * 0.1 * 0.9 * (1 / 200 + 1 / 300)


def test_main_writes_e6_json(tmp_path, capsys):
    scores = tmp_path / "scores"
    for i, model in enumerate(judges.DEFAULT_MODELS):
        write_pool(scores, model, 1500, tpr=0.9, fpr=0.04, seed=20 + i)
    code = real.main(["--out", str(tmp_path / "results"), "--scores", str(scores), "--reps", "40"])
    assert code == 0
    saved = json.loads((tmp_path / "results" / "e6.json").read_text())
    assert saved["experiment"] == "e6" and saved["reps"] == 40
    assert saved["grid"]["model"] == judges.DEFAULT_MODELS
    assert "prediction 9" in capsys.readouterr().out
