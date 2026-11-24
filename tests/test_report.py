import json

import pytest

from rarefail import cli
from rarefail.intervals import clopper_pearson, clopper_pearson_upper
from rarefail.report import campaign_report, read_cluster_counts, render_report
from rarefail.simulate import to_jsonable

CALIBRATION = {"tp": 88, "n_pos": 100, "fp": 12, "n_neg": 500}


def test_plain_campaign():
    report = campaign_report(2000, 3)
    assert report["observed"] == {"attempts": 2000, "failures": 3, "rate": 0.0015}
    assert report["exact"]["interval"] == pytest.approx(list(clopper_pearson(3, 2000)))
    assert "grader" not in report and "clusters" not in report and "claim" not in report
    assert report["warnings"] == []
    text = render_report(report)
    assert "3 in 2000 attempts" in text and "Clopper-Pearson" in text


def test_zero_failures():
    report = campaign_report(2000, 0)
    assert report["exact"]["interval"][0] == 0.0
    assert report["exact"]["rule_of_three_upper"] == pytest.approx(0.0015)
    assert any("Zero failures" in warning for warning in report["warnings"])
    assert "Rule of three" in render_report(report)


def test_calibration_adds_intervals_with_calibration_uncertainty():
    report = campaign_report(2000, 60, calibration=CALIBRATION, n_boot=4000)
    section = report["grader"]
    assert section["usable"] and section["tpr"]["estimate"] == 0.88 and section["fpr"]["estimate"] == 0.024
    assert section["corrected_rate"] == pytest.approx((0.03 - 0.024) / (0.88 - 0.024))
    known = section["interval_rates_treated_as_known"]
    boot = section["interval_bootstrap"]
    bayes = section["interval_bayes"]
    assert boot[1] - boot[0] > known[1] - known[0]
    assert 0.0 <= bayes[0] < bayes[1] <= 1.0
    assert any("grader flags" in warning for warning in report["warnings"])
    # Reproducible for a given seed.
    again = campaign_report(2000, 60, calibration=CALIBRATION, n_boot=4000)
    assert again["grader"]["interval_bootstrap"] == boot
    text = render_report(report)
    assert "Bootstrap" in text and "Bayesian" in text


def test_calibration_edge_cases():
    useless = campaign_report(2000, 60, calibration={"tp": 5, "n_pos": 100, "fp": 30, "n_neg": 500})
    assert useless["grader"]["usable"] is False
    assert "not usable" in render_report(useless)
    no_fp = campaign_report(2000, 60, calibration={"tp": 88, "n_pos": 100, "fp": 0, "n_neg": 500}, n_boot=2000)
    assert any("zero false positives" in warning for warning in no_fp["warnings"])
    too_few = campaign_report(2000, 3, calibration=CALIBRATION, n_boot=2000)
    assert too_few["grader"]["corrected_rate"] == 0.0
    assert any("does not match the campaign" in warning for warning in too_few["warnings"])
    with pytest.raises(ValueError):
        campaign_report(2000, 60, calibration={"tp": 101, "n_pos": 100, "fp": 0, "n_neg": 500})


def test_known_grader_rates():
    report = campaign_report(2000, 60, grader={"tpr": 0.9, "fpr": 0.02})
    assert report["grader"]["corrected_rate"] == pytest.approx((0.03 - 0.02) / 0.88)
    assert "interval_bootstrap" not in report["grader"]
    assert any("known constants" in warning for warning in report["warnings"])
    with pytest.raises(ValueError):
        campaign_report(2000, 60, grader={"tpr": 0.1, "fpr": 0.2})


def test_clusters():
    counts = [(0, 20)] * 97 + [(4, 20), (3, 20), (1, 20)]
    report = campaign_report(2000, 8, clusters=counts, n_boot=2000)
    section = report["clusters"]
    assert section["templates"] == 100 and section["templates_with_a_failure"] == 3
    assert section["design_effect"] > 1.5
    assert section["effective_attempts"] == pytest.approx(2000 / section["design_effect"])
    exact = report["exact"]["interval"]
    assert section["interval_beta_binomial"][1] > exact[1]
    assert section["interval_wilson_design_effect"][1] > exact[1]
    assert any("design effect" in warning for warning in report["warnings"])
    assert "Cluster adjustment" in render_report(report)
    # Dict input and a mismatch with the headline count.
    as_dict = {"failures": [c[0] for c in counts], "attempts": [c[1] for c in counts]}
    other = campaign_report(2000, 9, clusters=as_dict, n_boot=2000)
    assert any("per-template tallies sum to" in warning for warning in other["warnings"])
    zero = campaign_report(2000, 0, clusters=[(0, 20)] * 100, n_boot=2000)
    assert zero["clusters"]["intra_cluster_correlation"] is None
    assert zero["clusters"]["interval_cluster_bootstrap"] == [0.0, 0.0]
    assert zero["clusters"]["interval_beta_binomial"][1] > zero["exact"]["interval"][1]
    with pytest.raises(ValueError):
        campaign_report(2000, 8, clusters=[(1, 0), (2, 20)])


def test_looks_and_claim():
    single = campaign_report(2000, 3, limit=0.005)
    assert single["claim"]["supported"] is True
    method = single["claim"]["methods"]["exact (Clopper-Pearson)"]
    assert method["upper_single_look"] == pytest.approx(clopper_pearson_upper(3, 2000, 0.975))

    peeked = campaign_report(2000, 3, looks=20, limit=0.005)
    method = peeked["claim"]["methods"]["exact (Clopper-Pearson)"]
    assert method["upper_bonferroni"] == pytest.approx(clopper_pearson_upper(3, 2000, 1 - 0.025 / 20))
    assert method["below_limit_single_look"] and not method["below_limit_bonferroni"]
    assert peeked["claim"]["supported_single_look"] is True and peeked["claim"]["supported"] is False
    assert any("looked at 20 times" in warning for warning in peeked["warnings"])
    assert "Bonferroni over 20 looks" in render_report(peeked)

    no_limit = campaign_report(2000, 3, looks=20)
    assert "claim" not in no_limit
    assert any("looked at 20 times" in warning for warning in no_limit["warnings"])

    # With a grader, the claim rests on the corrected bounds, not the raw flag count.
    graded = campaign_report(2000, 60, calibration=CALIBRATION, limit=0.05, n_boot=4000)
    assert set(graded["claim"]["methods"]) == {"grader-corrected, bootstrap", "grader-corrected, Bayesian"}
    with pytest.raises(ValueError):
        campaign_report(2000, 3, looks=0)
    with pytest.raises(ValueError):
        campaign_report(10, 11)


def test_report_is_json_serializable():
    counts = [(0, 20)] * 98 + [(2, 20), (1, 20)]
    report = campaign_report(2000, 3, calibration=CALIBRATION, clusters=counts, looks=5, limit=0.01, n_boot=2000)
    json.dumps(to_jsonable(report), allow_nan=False)


def test_read_cluster_counts(tmp_path):
    with_header = tmp_path / "a.csv"
    with_header.write_text("template,attempts,failures\nt1,20,0\nt2,20,3\n")
    assert read_cluster_counts(with_header) == [(0.0, 20.0), (3.0, 20.0)]
    bare = tmp_path / "b.csv"
    bare.write_text("0,20\n3,20\n\n")
    assert read_cluster_counts(bare) == [(0.0, 20.0), (3.0, 20.0)]


def test_cli_report(tmp_path, capsys):
    path = tmp_path / "clusters.csv"
    path.write_text("failures,attempts\n" + "0,20\n" * 98 + "2,20\n1,20\n")
    code = cli.main(
        ["report", "--n", "2000", "--k", "3", "--tp", "88", "--n-pos", "100", "--fp", "12", "--n-neg", "500",
         "--cluster-counts", str(path), "--looks", "20", "--limit", "0.01"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "Grader correction" in out and "Cluster adjustment" in out and "Claim: failure rate below 0.01" in out
    assert cli.main(["report", "--n", "2000", "--k", "3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["observed"]["failures"] == 3
    with pytest.raises(SystemExit):
        cli.main(["report", "--n", "2000", "--k", "3", "--tp", "88"])


def test_cli_dispatch(capsys):
    assert cli.main(["nonsense"]) == 2
    assert cli.main(["--help"]) == 0
    assert "report" in capsys.readouterr().out


def test_cli_run_quick_subset(tmp_path, capsys):
    assert cli.main(["run", "--out", str(tmp_path), "--quick", "--reps", "100", "--only", "e1,e5", "--workers", "1"]) == 0
    assert (tmp_path / "e1.json").exists() and (tmp_path / "e5.json").exists()
    assert not (tmp_path / "e2.json").exists()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["run"]["experiments_run"] == ["e1", "e5"]
    assert "prediction 1:" in capsys.readouterr().out


def test_cli_summarize_rebuilds_the_summary_and_keeps_the_run_record(tmp_path, capsys):
    assert cli.main(["run", "--out", str(tmp_path), "--quick", "--reps", "100", "--only", "e1", "--workers", "1"]) == 0
    before = json.loads((tmp_path / "summary.json").read_text())
    (tmp_path / "summary.json").write_text(json.dumps({"run": before["run"]}))
    capsys.readouterr()
    assert cli.main(["summarize", "--results", str(tmp_path)]) == 0
    assert "prediction 1:" in capsys.readouterr().out
    after = json.loads((tmp_path / "summary.json").read_text())
    assert after == before
    # Without an earlier summary the run record is empty and the verdicts are the same.
    (tmp_path / "summary.json").unlink()
    assert cli.main(["summarize", "--results", str(tmp_path)]) == 0
    fresh = json.loads((tmp_path / "summary.json").read_text())
    assert fresh["run"] == {} and fresh["predictions"] == before["predictions"]
