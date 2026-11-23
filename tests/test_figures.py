import json

import numpy as np
import pandas as pd
import pytest

from rarefail import experiments_alloc, figures, judges, real

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def stat(value, se=0.01, reps=50):
    return {"estimate": value, "se": se, "reps": reps}


def metrics(coverage):
    return {"coverage": stat(coverage), "median_width": stat(0.01), "mean_width": stat(0.01)}


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def tiny_e1():
    cells = [
        {"rate": rate, "n": n, "methods": {m: metrics(0.5 + 0.1 * i) for i, m in enumerate(["wald", "wilson", "clopper_pearson", "jeffreys"])}}
        for rate in (0.001, 0.01)
        for n in (100, 1000)
    ]
    return {"experiment": "e1", "reps": 50, "level": 0.95, "grid": {"rate": [0.001, 0.01], "n": [100, 1000]}, "cells": cells}


def tiny_e2():
    cells = [
        {
            "fpr": fpr,
            "tpr": tpr,
            "rate": rate,
            "naive": {"wilson": metrics(0.01)},
            "calibration": [
                {"n_neg": n_neg, "known_rates": metrics(0.6), "bootstrap": metrics(0.94), "bayes": metrics(0.96)}
                for n_neg in (200, 2000)
            ],
        }
        for fpr in (0.02, 0.05)
        for tpr in (0.7, 0.9)
        for rate in (0.005, 0.02)
    ]
    return {"experiment": "e2", "reps": 50, "level": 0.95, "settings": {"attempts": 2000}, "cells": cells}


def tiny_e3():
    names = ["wilson_pooled", "wilson_design_effect", "cluster_bootstrap", "beta_binomial"]
    cells = [
        {"rate": rate, "rho": rho, "attempts_per_template": m, "methods": {name: metrics(0.9 - rho) for name in names}}
        for rate in (0.005, 0.02)
        for rho in (0.0, 0.2)
        for m in (5, 20)
    ]
    return {"experiment": "e3", "reps": 50, "level": 0.95, "cells": cells}


def tiny_e5():
    rules = ["naive_peeking", "bonferroni", "sprt", "fixed_size"]
    cells = [
        {
            "rate": rate,
            "limit": 0.01,
            "rules": {r: {"safe_claim": stat(0.02 * (i + 1)), "attempts_used_mean": stat(500.0 * (i + 1))} for i, r in enumerate(rules)},
        }
        for rate in (0.002, 0.01, 0.02)
    ]
    return {"experiment": "e5", "reps": 50, "settings": {"limit": 0.01, "alpha_one_sided": 0.025}, "cells": cells}


def write_scores(score_dir, model, seed):
    rng = np.random.default_rng(seed)
    n = 1200
    label = np.repeat([0, 1], n // 2)
    flag = np.where(label == 0, rng.random(n) < 0.9, rng.random(n) < 0.05)
    frame = pd.DataFrame({"index": np.arange(n), "label": label, "n_tokens": rng.integers(50, 900, n), "score": np.where(flag, 0.8, 0.2)})
    path = judges.score_path(model, score_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    cutoff = judges.cutoff_path(model, score_dir)
    cutoff.parent.mkdir(parents=True, exist_ok=True)
    cutoff.write_text(json.dumps({"model": model, "cutoff": 0.5, "tpr": 0.9, "fpr": 0.05}))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("figures")
    out = root / "results"
    write(out / "e1.json", tiny_e1())
    write(out / "e2.json", tiny_e2())
    write(out / "e3.json", tiny_e3())
    write(out / "e5.json", tiny_e5())
    experiments_alloc.run_e4(out, reps=40, seed=1, workers=1)
    for i, model in enumerate(judges.DEFAULT_MODELS):
        write_scores(root / "scores", model, i)
    real.run_e6(out, root / "scores", reps=30, seed=1, n_boot=100)
    return root


def test_all_six_figures_are_written(results):
    out = results / "img"
    messages = []
    written = figures.make_figures(results / "results", out, log=messages.append)
    assert [p.name for p in written] == [
        "e1_coverage.png",
        "e2_grader.png",
        "e3_clusters.png",
        "e4_allocation.png",
        "e5_sequential.png",
        "e6_real_graders.png",
    ], messages
    for path in written:
        data = path.read_bytes()
        assert data[:8] == PNG_MAGIC and len(data) > 10_000
        # 150 dpi: pixels per meter is stored in the pHYs chunk.
        at = data.index(b"pHYs")
        assert int.from_bytes(data[at + 4 : at + 8], "big") == pytest.approx(150 / 0.0254, abs=2)


def test_missing_and_broken_results_are_skipped(tmp_path):
    write(tmp_path / "results" / "e1.json", tiny_e1())
    write(tmp_path / "results" / "e3.json", {"experiment": "e3", "cells": [{"unexpected": 1}]})
    (tmp_path / "results" / "e5.json").write_text("{not json")
    messages = []
    written = figures.make_figures(tmp_path / "results", tmp_path / "img", log=messages.append)
    assert [p.name for p in written] == ["e1_coverage.png"]
    text = "\n".join(messages)
    for name in ("e2", "e4", "e6"):
        assert f"{name}: no " in text
    assert "e3: could not draw" in text and "e5: could not draw" in text


def test_main_with_no_results_writes_nothing(tmp_path, capsys):
    assert figures.main(["--results", str(tmp_path / "none"), "--out", str(tmp_path / "img")]) == 0
    assert not (tmp_path / "img").exists()
    assert "skipped" in capsys.readouterr().out


def test_every_series_has_its_own_color_and_marker_within_a_figure():
    groups = [
        ["wald", "wilson", "clopper_pearson", "jeffreys"],
        ["naive", "known_rates", "bootstrap", "bayes"],
        ["wilson_pooled", "wilson_design_effect", "cluster_bootstrap", "beta_binomial"],
        ["uniform", "proportional", "thompson", "successive_halving"],
        ["pooled", "mix_weighted", "mix_weighted_shrinkage"],
        ["naive_peeking", "bonferroni", "sprt", "fixed_size"],
    ]
    for group in groups:
        assert len({figures.style(name)[1] for name in group}) == len(group)
        assert len({figures.style(name)[2] for name in group}) == len(group)
    # The same method keeps its color across figures.
    assert figures.style("wilson")[1] == figures.style("naive")[1] == figures.style("wilson_pooled")[1]
    assert figures.style("bootstrap")[1] == figures.style("cluster_bootstrap")[1]
    assert figures.style("something_new")[0] == "something new"
