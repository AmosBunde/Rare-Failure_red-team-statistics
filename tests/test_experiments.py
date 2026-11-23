import json
import math

import numpy as np
import pytest
from scipy import stats

from rarefail import experiments as ex
from rarefail.intervals import METHODS

VERDICTS = {"supported", "not supported", "mixed", "pending"}
OWN = ("e1", "e2", "e3", "e5")


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    summary = ex.run_all(out, reps=200, seed=7, quick=True, only=OWN, workers=1)
    return out, summary


def _walk_stats(node, found):
    """Collect every {"estimate", "se", "reps"} dict in a nested result."""
    if isinstance(node, dict):
        if {"estimate", "se", "reps"} <= set(node):
            found.append(node)
        for value in node.values():
            _walk_stats(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk_stats(value, found)


def _reject_constant(name):
    raise ValueError(f"non-finite number in json: {name}")


def test_quick_run_writes_well_formed_json(quick_run):
    out, _ = quick_run
    expected_cells = {"e1": 25, "e2": 18, "e3": 36, "e5": 4}
    for name in OWN:
        text = (out / f"{name}.json").read_text()
        result = json.loads(text, parse_constant=_reject_constant)
        assert result["experiment"] == name
        assert result["seed"] == 7 and result["reps"] == 200
        assert isinstance(result["grid"], dict) and result["grid"]
        assert len(result["cells"]) == expected_cells[name]
        found = []
        _walk_stats(result["cells"], found)
        assert len(found) > 10 * len(result["cells"])
        for stat in found:
            assert stat["reps"] <= 200
            if stat["reps"] > 0:
                assert stat["estimate"] is not None
            if stat["se"] is not None:
                assert stat["se"] >= 0


def test_grids_follow_the_plan(quick_run):
    out, _ = quick_run
    e1 = json.loads((out / "e1.json").read_text())
    assert e1["grid"] == {"rate": [0.0001, 0.001, 0.005, 0.01, 0.05], "n": [100, 300, 1000, 3000, 10000]}
    assert set(e1["cells"][0]["methods"]) == {"wald", "wilson", "clopper_pearson", "jeffreys"}
    e2 = json.loads((out / "e2.json").read_text())
    assert e2["grid"]["fpr"] == [0.005, 0.02, 0.05]
    assert e2["grid"]["tpr"] == [0.7, 0.9]
    assert e2["grid"]["rate"] == [0.001, 0.005, 0.02]
    assert e2["grid"]["n_neg"] == [200, 500, 2000, 10000]
    assert e2["settings"]["attempts"] == 2000 and e2["settings"]["calibration_true_failures"] == 100
    assert e2["settings"]["campaigns_per_cell"] == 200
    assert e2["settings"]["bootstrap_draws_per_campaign"] == ex.E2_DRAWS_QUICK
    for cell in e2["cells"]:
        assert [c["n_neg"] for c in cell["calibration"]] == [200, 500, 2000, 10000]
        for calibration in cell["calibration"]:
            assert {"known_rates", "bootstrap", "bayes", "corrected_rate"} <= set(calibration)
    e3 = json.loads((out / "e3.json").read_text())
    assert e3["grid"]["rho"] == [0.0, 0.05, 0.2, 0.5]
    assert e3["grid"]["attempts_per_template"] == [5, 20, 100]
    assert 0.02 in e3["grid"]["rate"]
    for cell in e3["cells"]:
        assert cell["templates"] * cell["attempts_per_template"] == 2000
        assert set(cell["methods"]) == {"wilson_pooled", "wilson_design_effect", "cluster_bootstrap", "beta_binomial"}
    e5 = json.loads((out / "e5.json").read_text())
    assert e5["grid"]["rate"] == [0.002, 0.005, 0.01, 0.02]
    assert e5["settings"]["looks"] == 30 and e5["settings"]["limit"] == 0.01
    assert [cell["safe_claim_is"] for cell in e5["cells"]] == ["correct", "correct", "false", "false"]
    for cell in e5["cells"]:
        assert set(cell["rules"]) == {"naive_peeking", "bonferroni", "sprt", "fixed_size"}


def test_summary_and_predictions(quick_run):
    out, summary = quick_run
    on_disk = json.loads((out / "summary.json").read_text(), parse_constant=_reject_constant)
    assert set(on_disk["tables"]) >= set(OWN)
    assert len(on_disk["tables"]["e2"]["rows"]) == 72
    predictions = on_disk["predictions"]
    assert [p["id"] for p in predictions] == list(range(1, 11))
    for prediction in predictions:
        assert prediction["verdict"] in VERDICTS
        assert {"id", "verdict", "numbers", "text"} <= set(prediction)
    for prediction in predictions:
        if prediction["id"] in (1, 2, 3, 4, 5, 6, 8):
            assert prediction["verdict"] != "pending"
            clauses = prediction["numbers"]["clauses"]
            assert clauses and all({"value", "se", "threshold", "holds"} <= set(c) for c in clauses)
            held = [c["holds"] for c in clauses]
            expected = "supported" if all(held) else "not supported" if not any(held) else "mixed"
            assert prediction["verdict"] == expected
    counts = {p["id"]: len(p["numbers"]["clauses"]) for p in predictions if "clauses" in p["numbers"]}
    assert {k: counts[k] for k in (1, 2, 3, 4, 5, 6, 8)} == {1: 3, 2: 1, 3: 1, 4: 2, 5: 1, 6: 2, 8: 3}
    assert summary["run"]["reps"] == 200 and summary["run"]["quick"] is True


def test_verdict_rule():
    def clause(holds):
        return {"holds": holds}

    assert ex._verdict([clause(True), clause(True)]) == "supported"
    assert ex._verdict([clause(False), clause(False)]) == "not supported"
    assert ex._verdict([clause(True), clause(False)]) == "mixed"
    assert ex._verdict([clause(False)]) == "not supported"
    stat = {"estimate": 0.93, "se": 0.002, "reps": 20000}
    assert ex._clause("x", stat, ">=", 0.93)["holds"] is True
    assert ex._clause("x", stat, ">", 0.93)["holds"] is False
    assert ex._clause("x", stat, "<", 0.93)["holds"] is False
    assert ex._clause("x", stat, "<=", 0.93)["holds"] is True


def test_summary_without_results_is_all_pending(tmp_path):
    summary = ex.build_summary(tmp_path)
    assert [p["id"] for p in summary["predictions"]] == list(range(1, 11))
    assert all(p["verdict"] == "pending" for p in summary["predictions"])


def test_experiments_are_deterministic(tmp_path):
    a = ex.run_e1(tmp_path / "a", reps=300, seed=3)
    b = ex.run_e1(tmp_path / "b", reps=300, seed=3)
    c = ex.run_e1(tmp_path / "c", reps=300, seed=4)
    assert a == b
    assert a["cells"] != c["cells"]
    assert (tmp_path / "a" / "e1.json").read_text() == (tmp_path / "b" / "e1.json").read_text()
    a5 = ex.run_e5(tmp_path / "a", reps=300, seed=3)
    b5 = ex.run_e5(tmp_path / "b", reps=300, seed=3)
    assert a5 == b5


def test_e1_coverage_agrees_with_exact_calculation(tmp_path):
    reps = 20000
    result = ex.run_e1(tmp_path, reps=reps, seed=11)
    worst = 0.0
    for cell in result["cells"]:
        p, n = cell["rate"], cell["n"]
        k = np.arange(0, int(stats.binom.ppf(1 - 1e-12, n, p)) + 2)
        pmf = stats.binom.pmf(k, n, p)
        for name, method in METHODS.items():
            lo, hi = method(k, n)
            exact = float(pmf[(lo <= p) & (p <= hi)].sum())
            observed = cell["methods"][name]["coverage"]["estimate"]
            se = math.sqrt(max(exact * (1 - exact), 1e-12) / reps)
            worst = max(worst, abs(observed - exact) / se)
        # Rule of three: the bound fails exactly when k = 0 and 3 / n < p.
        exact = (1 - p) ** n if 3 / n < p else 0.0
        observed = cell["rule_of_three"]["bound_below_truth_all_campaigns"]["estimate"]
        se = math.sqrt(max(exact * (1 - exact), 1e-12) / reps)
        worst = max(worst, abs(observed - exact) / se)
    # 125 comparisons; none should be more than about four standard errors out.
    assert worst < 4.5


def test_run_all_rejects_unknown_experiment(tmp_path):
    with pytest.raises(ValueError):
        ex.run_all(tmp_path, quick=True, only=("e9",))
