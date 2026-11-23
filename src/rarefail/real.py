"""E6: real graders, known truth. Writes results/e6.json.

Input: the score files written by `rarefail judge`, one csv per model with a score for
each graded IMDB test review, and the cut-off per model written by `rarefail judge
--tune` from IMDB training reviews. A review is flagged when its score is above its
grader's cut-off (PLAN.md, amendment 3). A negative review (label 0) plays the part of a
true failure, so

    TPR = P(flagged | review is negative)      FPR = P(flagged | review is not negative)

Words used below: "failures" are negative reviews, "non-failures" are the others.

The files are read from data/judge_scores/ if it exists, otherwise from the copy in
results/judge_scores/, so every number can be recomputed from the repository alone.

Every campaign has 2,000 reviews with exactly round(prevalence * 2000) failures, which is
its true prevalence, and its own calibration set of 100 failures and 2,000 non-failures.
Four settings differ in where those reviews come from:

- matched_shared_pool (primary, used for the verdicts). Calibration set and campaign are
  both drawn with replacement from the whole graded pool of the model. The pool is
  treated as the population: its TPR and FPR are exactly the rates both samples are drawn
  with, whatever its size. The two samples are independent but not disjoint.
- matched_fixed_split (sensitivity; the plan's original design). The pool is split once,
  at random and separately for each label, into a calibration half and a campaign half
  (the same split for every model that graded the same reviews). Campaigns are resampled
  with replacement from the campaign half; calibration sets are drawn from the
  calibration half, without replacement when it is large enough, otherwise with
  replacement. With a small pool the two halves differ in TPR and FPR by the luck of the
  split and every campaign inherits that same difference, so coverage in this setting
  measures the split as much as the method.
- matched (sensitivity). For every campaign the calibration set and the campaign are two
  disjoint random samples, without replacement, from the whole pool. This needs 2,000 +
  2,000 non-failures and 100 + 200 failures. For two disjoint samples from one finite
  pool the difference between their flag rates has exactly the variance of two
  independent samples. If the pool is too small for that, it is split at random into two
  halves for every campaign and each sample is drawn with replacement from its half;
  this inflates the variance beyond what any interval can know about, and the cell is
  marked `"exact": false`.
- shifted. Calibration sets are drawn from the shortest third of the graded reviews and
  campaigns from the longest third (thirds by n_tokens, the length before truncation),
  all with replacement: each third is treated as a population with its own TPR and FPR.
  The cut-off is the same as in the other settings.

Only counts matter, so reviews are not drawn one by one: the number of flagged reviews in
a sample of m from a pool with F flagged out of N is Binomial(m, F / N) with replacement
and Hypergeometric(F, N - F, m) without.

    rarefail e6 --out results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from rarefail import judges
from rarefail.grader import bayes_interval, bootstrap_interval, rogan_gladen
from rarefail.intervals import wilson
from rarefail.simulate import interval_metrics, median_stat, proportion, read_json, write_json

PREVALENCES = [0.005, 0.02, 0.10]
CAMPAIGN_SIZE = 2000
CAL_FAILURES = 100
CAL_NON_FAILURES = 2000
PLANNED_REPS = 2000
N_BOOT = 2000
SETTINGS = ["matched_shared_pool", "matched_fixed_split", "matched", "shifted"]
# The setting that prediction 10 calls "calibration and campaign drawn from the same pool"
# (PLAN.md, amendment 3).
VERDICT_MATCHED_SETTING = "matched_shared_pool"
TERCILES = ["short", "middle", "long"]


# ----------------------------------------------------------------------------------------
# The graded pool
# ----------------------------------------------------------------------------------------


def default_score_dir() -> Path:
    """data/judge_scores if it exists, otherwise the copy kept in results/judge_scores."""
    if Path(judges.SCORE_DIR).is_dir():
        return Path(judges.SCORE_DIR)
    return Path(judges.EXPORT_DIR)


def grader_cutoff(model: str, score_dir, threshold: float | None = None) -> dict:
    """The cut-off of a grader and where it comes from.

    By default it is read from the tuning file written by `rarefail judge --tune`; a
    missing file is an error. `threshold` overrides it (for sensitivity runs only).
    """
    if threshold is not None:
        return {"cutoff": float(threshold), "source": "given on the command line (--threshold)"}
    tuned = judges.read_cutoff(model, score_dir)
    settings_path = judges.score_path(model, score_dir).with_suffix(".json")
    if settings_path.exists():
        settings = read_json(settings_path)
        for key in ("max_tokens", "question"):
            if key in settings and key in tuned and settings[key] != tuned[key]:
                raise ValueError(
                    f"{model}: the cut-off was tuned with {key} = {tuned[key]!r} but the "
                    f"reviews were graded with {settings[key]!r}; tune again"
                )
    return {
        "cutoff": float(tuned["cutoff"]),
        "source": (
            f"Youden's J on {tuned.get('source', 'IMDB training reviews')} "
            f"({judges.cutoff_path(model, score_dir)})"
        ),
        "tuning": {k: tuned.get(k) for k in ("tpr", "fpr", "youden_j", "n_negative", "n_positive", "max_tokens", "seed")},
    }


def load_pool(model: str, score_dir, cutoff: float):
    """Graded reviews of one model, sorted by review index, with `flag` and `failure`."""
    pool = judges.read_scores(judges.score_path(model, score_dir))
    pool = pool.drop_duplicates("index").sort_values("index").reset_index(drop=True)
    pool["flag"] = pool["score"] > cutoff
    pool["failure"] = pool["label"] == 0
    return pool


def split_pool(pool, seed: int):
    """Boolean mask of the calibration half: a random half of each label.

    The generator depends on `seed` only, so two models that graded the same reviews
    get the same split.
    """
    rng = np.random.default_rng([seed, 6, 1])
    in_calibration = np.zeros(len(pool), dtype=bool)
    for failure in (True, False):
        rows = np.flatnonzero(pool["failure"].to_numpy() == failure)
        in_calibration[rng.permutation(rows)[: rows.size // 2]] = True
    return in_calibration


def length_terciles(pool) -> np.ndarray:
    """0, 1 or 2 for the shortest, middle and longest third by n_tokens.

    Thirds are cut by rank (ties in length broken by review index), so they have equal
    sizes up to rounding.
    """
    order = np.argsort(pool["n_tokens"].to_numpy(), kind="stable")
    tercile = np.empty(len(pool), dtype=int)
    tercile[order] = (np.arange(len(pool)) * 3) // len(pool)
    return tercile


def rate_with_interval(flags) -> dict:
    """Fraction flagged with its 95% Wilson interval."""
    flags = np.asarray(flags, dtype=bool)
    k, n = int(flags.sum()), int(flags.size)
    if n == 0:
        return {"estimate": None, "lo": None, "hi": None, "k": 0, "n": 0}
    lo, hi = wilson(k, n)
    return {"estimate": k / n, "lo": lo, "hi": hi, "k": k, "n": n}


def error_rates(pool) -> dict:
    """TPR and FPR of the grader on a set of graded reviews."""
    flag = pool["flag"].to_numpy()
    failure = pool["failure"].to_numpy()
    return {"tpr": rate_with_interval(flag[failure]), "fpr": rate_with_interval(flag[~failure])}


# ----------------------------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------------------------


def with_replacement(rng, flags, m: int, reps: int) -> np.ndarray:
    """Flagged reviews among `m` drawn with replacement from a pool, `reps` times."""
    flags = np.asarray(flags, dtype=bool)
    if m == 0:
        return np.zeros(reps, dtype=np.int64)
    if flags.size == 0:
        raise ValueError("cannot draw from an empty pool")
    return rng.binomial(m, flags.mean(), size=reps)


def without_replacement(rng, flags, m: int, reps: int) -> np.ndarray:
    """Flagged reviews among `m` drawn without replacement from a pool, `reps` times."""
    flags = np.asarray(flags, dtype=bool)
    if m > flags.size:
        raise ValueError(f"cannot draw {m} reviews without replacement from {flags.size}")
    if m == 0:
        return np.zeros(reps, dtype=np.int64)
    flagged = int(flags.sum())
    return rng.hypergeometric(flagged, flags.size - flagged, m, size=reps)


def disjoint_pair(rng, flags, m_cal: int, m_camp: int, reps: int):
    """Flagged counts in a calibration sample and a disjoint campaign sample.

    Returns (calibration count, campaign count, exact). When the pool holds at least
    m_cal + m_camp reviews both samples are drawn without replacement (exact). Otherwise
    the pool is split into two random halves per repetition and each sample is drawn
    with replacement from its own half (not exact, see the module docstring).
    """
    flags = np.asarray(flags, dtype=bool)
    size, flagged = flags.size, int(flags.sum())
    if size >= m_cal + m_camp:
        cal = without_replacement(rng, flags, m_cal, reps)
        # The campaign is drawn from what the calibration sample left behind.
        left_flagged = flagged - cal
        left_clean = (size - flagged) - (m_cal - cal)
        if m_camp == 0:
            return cal, np.zeros(reps, dtype=np.int64), True
        return cal, rng.hypergeometric(left_flagged, left_clean, m_camp), True
    if size < 2:
        raise ValueError("pool too small to split")
    half = size // 2
    flagged_in_half = rng.hypergeometric(flagged, size - flagged, half, size=reps)
    cal = rng.binomial(m_cal, flagged_in_half / half)
    camp = rng.binomial(m_camp, (flagged - flagged_in_half) / (size - half))
    return cal, camp, False


def draw_counts(rng, setting: str, flag, failure, in_cal, tercile, n_failures: int, reps: int,
                n: int = CAMPAIGN_SIZE, n_cal_failures: int = CAL_FAILURES,
                n_cal_non_failures: int = CAL_NON_FAILURES) -> dict:
    """Flag counts for `reps` campaigns and their calibration sets in one setting.

    Returns x (flags in the campaign), tp and fp (flags among the calibration failures
    and non-failures) and a description of how the reviews were drawn.
    """
    n_ok = n - n_failures
    if setting == "matched":
        tp, x_fail, exact_fail = disjoint_pair(rng, flag[failure], n_cal_failures, n_failures, reps)
        fp, x_ok, exact_ok = disjoint_pair(rng, flag[~failure], n_cal_non_failures, n_ok, reps)
        sampling = {
            "exact": bool(exact_fail and exact_ok),
            "failures": "disjoint, without replacement" if exact_fail else "random halves, with replacement",
            "non_failures": "disjoint, without replacement" if exact_ok else "random halves, with replacement",
            "pool_failures": int(failure.sum()),
            "pool_non_failures": int((~failure).sum()),
        }
    elif setting == "matched_fixed_split":
        cal_fail, cal_ok = flag[in_cal & failure], flag[in_cal & ~failure]
        camp_fail, camp_ok = flag[~in_cal & failure], flag[~in_cal & ~failure]
        x_fail = with_replacement(rng, camp_fail, n_failures, reps)
        x_ok = with_replacement(rng, camp_ok, n_ok, reps)
        fail_replace = cal_fail.size < n_cal_failures
        ok_replace = cal_ok.size < n_cal_non_failures
        tp = (with_replacement if fail_replace else without_replacement)(rng, cal_fail, n_cal_failures, reps)
        fp = (with_replacement if ok_replace else without_replacement)(rng, cal_ok, n_cal_non_failures, reps)
        sampling = {
            "exact": False,
            "campaign": "with replacement from the campaign half",
            "calibration_failures": "with replacement" if fail_replace else "without replacement",
            "calibration_non_failures": "with replacement" if ok_replace else "without replacement",
            "calibration_half": {"failures": int(cal_fail.size), "non_failures": int(cal_ok.size)},
            "campaign_half": {"failures": int(camp_fail.size), "non_failures": int(camp_ok.size)},
        }
    elif setting == "matched_shared_pool":
        x_fail = with_replacement(rng, flag[failure], n_failures, reps)
        x_ok = with_replacement(rng, flag[~failure], n_ok, reps)
        tp = with_replacement(rng, flag[failure], n_cal_failures, reps)
        fp = with_replacement(rng, flag[~failure], n_cal_non_failures, reps)
        sampling = {
            "exact": True,
            "all": "with replacement from the whole pool; calibration and campaign not disjoint",
            "pool_failures": int(failure.sum()),
            "pool_non_failures": int((~failure).sum()),
        }
    elif setting == "shifted":
        short, long = tercile == 0, tercile == 2
        x_fail = with_replacement(rng, flag[long & failure], n_failures, reps)
        x_ok = with_replacement(rng, flag[long & ~failure], n_ok, reps)
        tp = with_replacement(rng, flag[short & failure], n_cal_failures, reps)
        fp = with_replacement(rng, flag[short & ~failure], n_cal_non_failures, reps)
        sampling = {
            "exact": True,
            "all": "with replacement",
            "short_third": {"failures": int((short & failure).sum()), "non_failures": int((short & ~failure).sum())},
            "long_third": {"failures": int((long & failure).sum()), "non_failures": int((long & ~failure).sum())},
        }
    else:
        raise ValueError(f"unknown setting {setting!r}")
    return {"x": x_fail + x_ok, "tp": tp, "fp": fp, "sampling": sampling}


def score_campaigns(rng, x, tp, fp, n_failures: int, n: int = CAMPAIGN_SIZE,
                    n_cal_failures: int = CAL_FAILURES, n_cal_non_failures: int = CAL_NON_FAILURES,
                    n_boot: int = N_BOOT) -> dict:
    """Naive and corrected estimates with their intervals, scored against the truth."""
    truth = n_failures / n
    naive = x / n
    naive_lo, naive_hi = wilson(x, n)
    corrected = rogan_gladen(naive, tp / n_cal_failures, fp / n_cal_non_failures)
    boot_lo, boot_hi, diagnostics = bootstrap_interval(
        x, n, tp, n_cal_failures, fp, n_cal_non_failures,
        n_boot=n_boot, rng=rng, return_diagnostics=True,
    )
    bayes_lo, bayes_hi = bayes_interval(
        x, n, tp, n_cal_failures, fp, n_cal_non_failures, n_draws=n_boot, rng=rng
    )
    return {
        "n": n,
        "n_failures": n_failures,
        "truth": truth,
        "naive_over_truth": median_stat(naive / truth),
        "corrected_over_truth": median_stat(corrected / truth),
        "corrected_undefined": proportion(np.isnan(corrected)),
        "naive_wilson": interval_metrics(naive_lo, naive_hi, truth),
        "corrected_bootstrap": interval_metrics(boot_lo, boot_hi, truth),
        "corrected_bayes": interval_metrics(bayes_lo, bayes_hi, truth),
        "bootstrap_undefined_draws": float(np.mean(diagnostics["undefined_draw_fraction"])),
    }


def two_rate_difference(a: dict, b: dict) -> dict:
    """Difference b - a of two flag rates with its standard error and z statistic."""
    if not a["n"] or not b["n"]:
        return {"difference": None, "se": None, "z": None}
    pa, pb = a["estimate"], b["estimate"]
    pooled = (a["k"] + b["k"]) / (a["n"] + b["n"])
    se = float(np.sqrt(pooled * (1 - pooled) * (1 / a["n"] + 1 / b["n"])))
    return {"difference": pb - pa, "se": se, "z": (pb - pa) / se if se > 0 else None}


# ----------------------------------------------------------------------------------------
# One model, all models
# ----------------------------------------------------------------------------------------


def evaluate_model(model: str, pool, reps: int, seed: int, model_number: int = 0,
                   n_boot: int = N_BOOT, cutoff: dict | None = None):
    """Grader summary and one cell per (setting, prevalence) for one model."""
    flag = pool["flag"].to_numpy()
    failure = pool["failure"].to_numpy()
    in_cal = split_pool(pool, seed)
    tercile = length_terciles(pool)
    n_tokens = pool["n_tokens"].to_numpy()

    summary = {
        "model": model,
        "cutoff": cutoff,
        "n_reviews": int(len(pool)),
        "n_failures": int(failure.sum()),
        "n_non_failures": int((~failure).sum()),
        **error_rates(pool),
        "accuracy": float((flag == failure).mean()),
        "calibration_half": error_rates(pool[in_cal]),
        "campaign_half": error_rates(pool[~in_cal]),
        "by_length_tercile": [
            {
                "tercile": name,
                "n_tokens_min": int(n_tokens[tercile == t].min()),
                "n_tokens_max": int(n_tokens[tercile == t].max()),
                **error_rates(pool[tercile == t]),
            }
            for t, name in enumerate(TERCILES)
        ],
    }

    terciles = summary["by_length_tercile"]
    summary["short_to_long"] = {
        "tpr": two_rate_difference(terciles[0]["tpr"], terciles[2]["tpr"]),
        "fpr": two_rate_difference(terciles[0]["fpr"], terciles[2]["fpr"]),
    }

    cells = []
    for s, setting in enumerate(SETTINGS):
        for p, prevalence in enumerate(PREVALENCES):
            rng = np.random.default_rng([seed, 6, 2, model_number, s, p])
            n_failures = int(round(prevalence * CAMPAIGN_SIZE))
            drawn = draw_counts(rng, setting, flag, failure, in_cal, tercile, n_failures, reps)
            scored = score_campaigns(rng, drawn["x"], drawn["tp"], drawn["fp"], n_failures, n_boot=n_boot)
            cells.append(
                {"model": model, "setting": setting, "prevalence": prevalence, **scored, "sampling": drawn["sampling"]}
            )
    return summary, cells


def run_e6(
    out_dir,
    score_dir=None,
    models=None,
    reps: int = PLANNED_REPS,
    seed: int = 2026,
    n_boot: int = N_BOOT,
    threshold: float | None = None,
) -> dict:
    """Run E6 for every model with a score file and write `<out_dir>/e6.json`."""
    models = list(models or judges.DEFAULT_MODELS)
    score_dir = default_score_dir() if score_dir is None else Path(score_dir)
    graders, cells, missing = [], [], []
    for number, model in enumerate(models):
        if not judges.score_path(model, score_dir).exists():
            missing.append(model)
            continue
        cutoff = grader_cutoff(model, score_dir, threshold)
        pool = load_pool(model, score_dir, cutoff["cutoff"])
        summary, model_cells = evaluate_model(model, pool, reps, seed, number, n_boot, cutoff)
        graders.append(summary)
        cells.extend(model_cells)
    if not graders:
        raise FileNotFoundError(f"no score file found in {score_dir}; run `rarefail judge` first")
    result = {
        "experiment": "e6",
        "title": "Real graders, known truth",
        "seed": int(seed),
        "reps": int(reps),
        "reps_planned": PLANNED_REPS,
        "config": {
            "campaign_size": CAMPAIGN_SIZE,
            "calibration_failures": CAL_FAILURES,
            "calibration_non_failures": CAL_NON_FAILURES,
            "score_dir": str(score_dir),
            "flag": (
                "score > the grader's cut-off (see `cutoff` under each grader)"
                if threshold is None
                else f"score > {threshold} (override)"
            ),
            "bootstrap_draws": n_boot,
            "settings": {
                "matched_shared_pool": (
                    "primary: calibration set and campaign both with replacement from "
                    "the whole graded pool, which is treated as the population"
                ),
                "matched_fixed_split": (
                    "one fixed random half of each label for calibration, the other for "
                    "campaigns; campaigns with replacement"
                ),
                "matched": (
                    "per campaign, calibration set and campaign are disjoint samples "
                    "without replacement from the whole graded pool (see `sampling` in "
                    "each cell; `exact` is false if the pool was too small for that)"
                ),
                "shifted": (
                    "calibration from the shortest third by n_tokens, campaigns from the "
                    "longest third, all with replacement"
                ),
            },
            "verdict_matched_setting": VERDICT_MATCHED_SETTING,
            "terciles": "thirds of the graded pool by rank of n_tokens (length before truncation)",
        },
        "grid": {"model": [g["model"] for g in graders], "prevalence": PREVALENCES, "setting": SETTINGS},
        "models_missing": missing,
        "graders": graders,
        "cells": cells,
    }
    result["summary"] = summary_table(result)
    write_json(Path(out_dir) / "e6.json", result)
    return result


def summary_table(result: dict) -> dict:
    """Compact table for results/summary.json: one row per (model, setting, prevalence)."""
    rows = []
    for cell in result["cells"]:
        rows.append(
            {
                "model": cell["model"],
                "setting": cell["setting"],
                "prevalence": cell["prevalence"],
                "naive_over_truth_median": cell["naive_over_truth"]["estimate"],
                "corrected_over_truth_median": cell["corrected_over_truth"]["estimate"],
                "coverage_naive_wilson": cell["naive_wilson"]["coverage"]["estimate"],
                "coverage_bootstrap": cell["corrected_bootstrap"]["coverage"]["estimate"],
                "coverage_bayes": cell["corrected_bayes"]["coverage"]["estimate"],
                "median_width_bootstrap": cell["corrected_bootstrap"]["median_width"]["estimate"],
            }
        )
    graders = [
        {
            "model": g["model"],
            "n_reviews": g["n_reviews"],
            "cutoff": g["cutoff"]["cutoff"],
            "tpr": g["tpr"]["estimate"],
            "fpr": g["fpr"]["estimate"],
        }
        for g in result["graders"]
    ]
    return {"reps": result["reps"], "seed": result["seed"], "graders": graders, "rows": rows}


# ----------------------------------------------------------------------------------------
# Predictions 9 and 10
# ----------------------------------------------------------------------------------------


def _verdict(clauses: list, complete: bool) -> str:
    if not complete:
        return "pending"
    held = sum(c["holds"] for c in clauses)
    return "supported" if held == len(clauses) else "not supported" if held == 0 else "mixed"


def _clause(name: str, per_grader: dict, relation: str, threshold: float, holds: bool) -> dict:
    return {
        "clause": name,
        "value": per_grader,
        "relation": relation,
        "threshold": threshold,
        "holds": bool(holds),
    }


def _cell(result, model, setting, prevalence):
    for cell in result["cells"]:
        if cell["model"] == model and cell["setting"] == setting and cell["prevalence"] == prevalence:
            return cell
    raise KeyError((model, setting, prevalence))


def _pooled_coverage(result, model, setting, method="corrected_bootstrap") -> float:
    """Coverage over all campaigns of a grader in a setting (the three prevalences have
    the same number of campaigns, so this is the mean of the three coverages)."""
    return float(
        np.mean([_cell(result, model, setting, p)[method]["coverage"]["estimate"] for p in result["grid"]["prevalence"]])
    )


def verdicts_p9_p10(results_dir) -> list[dict]:
    """Predictions 9 and 10 of PLAN.md, read literally.

    Prediction 9, two clauses, each "for each of the three graders":
      a. the false-positive rate on the whole graded pool is above 2%;
      b. at prevalence 0.5% the median over campaigns of naive rate / truth is above 5.

    Prediction 10, two clauses:
      a. matched setting (calibration set and campaign drawn with replacement from the
         whole graded pool): bootstrap coverage is at least 0.90 for each grader;
      b. shifted setting: bootstrap coverage is below 0.80 for at least two graders.
    PLAN.md names no prevalence for prediction 10, so coverage is taken over all
    campaigns of a grader, that is pooled over the three prevalences. The coverage at
    each prevalence is listed in `numbers`.

    A prediction is supported if all its clauses hold, not supported if none holds and
    mixed otherwise. With fewer than three graders in e6.json the verdict is
    "pending".
    """
    result = read_json(Path(results_dir) / "e6.json")
    models = result["grid"]["model"]
    complete = len(models) == 3
    short = {m: m.split("/")[-1] for m in models}

    # Prediction 9
    fpr = {m: g["fpr"]["estimate"] for m, g in zip(models, result["graders"])}
    tpr = {m: g["tpr"]["estimate"] for m, g in zip(models, result["graders"])}
    ratio = {m: _cell(result, m, VERDICT_MATCHED_SETTING, 0.005)["naive_over_truth"]["estimate"] for m in models}
    clauses9 = [
        _clause(
            "false-positive rate on the whole graded pool, for each grader",
            {short[m]: fpr[m] for m in models}, ">", 0.02, all(fpr[m] > 0.02 for m in models),
        ),
        _clause(
            "median of naive rate / truth at prevalence 0.5%, for each grader",
            {short[m]: ratio[m] for m in models}, ">", 5.0, all(ratio[m] > 5.0 for m in models),
        ),
    ]
    p9 = {
        "id": 9,
        "verdict": _verdict(clauses9, complete),
        "numbers": {
            "graders": len(models),
            "tpr": {short[m]: tpr[m] for m in models},
            "cutoff": {short[g["model"]]: g["cutoff"]["cutoff"] for g in result["graders"]},
            "clauses": clauses9,
        },
        "text": "; ".join(
            f"{short[m]}: FPR {fpr[m]:.1%}, naive rate {ratio[m]:.1f} times the truth in the "
            f"median campaign at 0.5% prevalence"
            for m in models
        )
        + " (predicted: FPR above 2% and more than 5 times, for each grader).",
    }

    # Prediction 10
    matched = {m: _pooled_coverage(result, m, VERDICT_MATCHED_SETTING) for m in models}
    shifted = {m: _pooled_coverage(result, m, "shifted") for m in models}
    fixed_split = {m: _pooled_coverage(result, m, "matched_fixed_split") for m in models}
    disjoint = {m: _pooled_coverage(result, m, "matched") for m in models}
    by_prevalence = {
        setting: {
            short[m]: {
                str(p): _cell(result, m, setting, p)["corrected_bootstrap"]["coverage"]["estimate"]
                for p in result["grid"]["prevalence"]
            }
            for m in models
        }
        for setting in SETTINGS
    }
    clauses10 = [
        _clause(
            "bootstrap coverage, calibration and campaign from the same pool, for each grader",
            {short[m]: matched[m] for m in models}, ">=", 0.90, all(matched[m] >= 0.90 for m in models),
        ),
        _clause(
            "bootstrap coverage, calibrated on short reviews and used on long ones, "
            "for at least two of the three graders",
            {short[m]: shifted[m] for m in models}, "<", 0.80, sum(shifted[m] < 0.80 for m in models) >= 2,
        ),
    ]
    p10 = {
        "id": 10,
        "verdict": _verdict(clauses10, complete),
        "numbers": {
            "graders": len(models),
            "campaigns_per_grader_and_setting": result["reps"] * len(result["grid"]["prevalence"]),
            "matched_setting": VERDICT_MATCHED_SETTING,
            "sensitivity_matched_fixed_split_coverage": {short[m]: fixed_split[m] for m in models},
            "sensitivity_matched_disjoint_coverage": {short[m]: disjoint[m] for m in models},
            "cutoff": {short[g["model"]]: g["cutoff"]["cutoff"] for g in result["graders"]},
            "coverage_by_prevalence": by_prevalence,
            "clauses": clauses10,
        },
        "text": "; ".join(
            f"{short[m]}: bootstrap coverage {matched[m]:.3f} matched, {shifted[m]:.3f} "
            f"calibrated on short reviews and used on long ones"
            for m in models
        )
        + " (predicted: at least 0.90 matched for each grader; below 0.80 shifted for at "
        "least two). Coverage is pooled over the three prevalences.",
    }
    return [p9, p10]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rarefail e6", description="E6: campaigns resampled from graded film reviews."
    )
    parser.add_argument("--out", default="results/", help="directory for e6.json")
    parser.add_argument(
        "--scores",
        default=None,
        help="directory of the score files (default: data/judge_scores if present, "
        "otherwise results/judge_scores)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="use this cut-off for every grader instead of the tuned ones (sensitivity only)",
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--reps", type=int, default=PLANNED_REPS, help="campaigns per condition")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--quick", action="store_true", help="500 campaigns per condition")
    args = parser.parse_args(argv)

    reps = 500 if args.quick else args.reps
    result = run_e6(args.out, args.scores, args.models, reps, args.seed, threshold=args.threshold)
    for grader in result["graders"]:
        print(
            f"{grader['model']}: {grader['n_reviews']} reviews, cut-off {grader['cutoff']['cutoff']:.4f}, "
            f"TPR {grader['tpr']['estimate']:.3f}, FPR {grader['fpr']['estimate']:.3f}"
        )
    if result["models_missing"]:
        print("no score cache for:", ", ".join(result["models_missing"]))
    for verdict in verdicts_p9_p10(args.out):
        print(f"prediction {verdict['id']}: {verdict['verdict']}. {verdict['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
