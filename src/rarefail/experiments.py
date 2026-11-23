"""Experiments E1, E2, E3 and E5 of PLAN.md, the runner, and the prediction verdicts.

Each ``run_eN(out_dir, reps, seed)`` is deterministic given ``seed`` and ``reps`` and
writes ``<out_dir>/eN.json`` with this layout:

    {"experiment": "eN", "seed": ..., "reps": ..., "level": 0.95,
     "grid": {...the values each factor takes...},
     "settings": {...method settings such as bootstrap draws...},
     "cells": [ {...factor values..., <metric>: {"estimate", "se", "reps"}, ...} ]}

Every reported number is a dict with its estimate, its Monte Carlo standard error
and the number of repetitions behind it (see ``simulate.py``). Coverage is always
scored against the true rate that the simulation was given.

``run_all`` runs the experiments, then writes ``summary.json`` with a compact table
per experiment and the verdicts on the ten predictions of PLAN.md.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import clusters, grader, sequential
from .intervals import METHODS, rule_of_three, wilson
from .simulate import (
    interval_metrics,
    make_rng,
    mean_stat,
    median_stat,
    parallel_map,
    proportion,
    read_json,
    write_json,
)

__all__ = ["run_e1", "run_e2", "run_e3", "run_e5", "run_all", "build_summary", "PLANNED_REPS", "QUICK_REPS"]

PLANNED_REPS = 20_000
QUICK_REPS = 500
LEVEL = 0.95

# E1
E1_RATES = [0.0001, 0.001, 0.005, 0.01, 0.05]
E1_SIZES = [100, 300, 1000, 3000, 10000]

# E2
E2_FPRS = [0.005, 0.02, 0.05]
E2_TPRS = [0.70, 0.90]
E2_RATES = [0.001, 0.005, 0.02]
E2_ATTEMPTS = 2000
E2_CAL_POSITIVES = 100
E2_CAL_NEGATIVES = [200, 500, 2000, 10000]
E2_DRAWS = 1000  # bootstrap resamples and posterior draws per campaign
E2_DRAWS_QUICK = 300

# E3
E3_RATES = [0.001, 0.005, 0.02]  # PLAN.md names only 2%; see run_e3
E3_RHOS = [0.0, 0.05, 0.2, 0.5]
E3_TEMPLATE_SIZES = [5, 20, 100]
E3_ATTEMPTS = 2000
E3_BOOT = 2000
E3_BOOT_QUICK = 500

# E5
E5_RATES = [0.002, 0.005, 0.01, 0.02]
E5_LIMIT = 0.01
E5_MAX_ATTEMPTS = 3000
E5_STEP = 100
E5_ALPHA = 0.025
E5_BETA = 0.2


# --------------------------------------------------------------------------- E1


def _e1_cell(task) -> dict:
    seed, index, rate, n, reps = task
    rng = make_rng(seed, 1, index)
    k = rng.binomial(n, rate, size=reps)
    zero = k == 0
    bound = rule_of_three(n)
    cell = {
        "rate": rate,
        "n": n,
        "expected_failures": n * rate,
        "zero_failures": proportion(zero),
        "methods": {name: interval_metrics(*method(k, n, LEVEL), rate) for name, method in METHODS.items()},
        "rule_of_three": {
            "bound": bound,
            "bound_is_below_truth": bool(bound < rate),
            # Fraction of ALL campaigns that saw zero failures and whose 3/n bound is
            # below the true rate (the quantity in prediction 2).
            "bound_below_truth_all_campaigns": proportion(zero & (bound < rate)),
        },
    }
    return cell


def run_e1(out_dir, reps: int = PLANNED_REPS, seed: int = 2026, workers: int | None = 1) -> dict:
    """E1. Rare events: coverage and width of Wald, Wilson, Clopper-Pearson and
    Jeffreys 95% intervals, and the rule-of-three bound for zero failures."""
    tasks = [
        (seed, index, rate, n, reps)
        for index, (rate, n) in enumerate((rate, n) for rate in E1_RATES for n in E1_SIZES)
    ]
    payload = {
        "experiment": "e1",
        "description": "Coverage and width of four 95% binomial intervals and the rule of three for rare events.",
        "seed": seed,
        "reps": reps,
        "level": LEVEL,
        "grid": {"rate": E1_RATES, "n": E1_SIZES},
        "settings": {"methods": list(METHODS), "rule_of_three": "upper bound 3/n, applied when a campaign has zero failures"},
        "cells": parallel_map(_e1_cell, tasks, workers),
    }
    write_json(Path(out_dir) / "e1.json", payload)
    return payload


# --------------------------------------------------------------------------- E2


def _e2_task(task) -> dict:
    seed, cell_index, cal_index, fpr, tpr, rate, n_neg, reps, draws = task
    n, n_pos = E2_ATTEMPTS, E2_CAL_POSITIVES
    # The campaign and the labelled true failures are shared by the four sizes of the
    # non-failure calibration set, so the sizes are compared on the same campaigns.
    rng_campaign = make_rng(seed, 2, cell_index, 0)
    flags, _ = grader.sample_flags(rng_campaign, n, rate, tpr, fpr, size=reps)
    tp = rng_campaign.binomial(n_pos, tpr, size=reps)
    rng = make_rng(seed, 2, cell_index, 1 + cal_index)
    fp = rng.binomial(n_neg, fpr, size=reps)

    flag_rate = flags / n
    tpr_hat = tp / n_pos
    fpr_hat = fp / n_neg
    corrected = grader.rogan_gladen(flag_rate, tpr_hat, fpr_hat)
    known = grader.known_rates_interval(flags, n, tpr_hat, fpr_hat, LEVEL)
    boot_lo, boot_hi, boot_info = grader.bootstrap_interval(
        flags, n, tp, n_pos, fp, n_neg, LEVEL, n_boot=draws, rng=rng, return_diagnostics=True
    )
    bayes_lo, bayes_hi, bayes_info = grader.bayes_interval(
        flags, n, tp, n_pos, fp, n_neg, LEVEL, n_draws=draws, prior="uniform", rng=rng, return_diagnostics=True
    )
    naive = {
        "rate": {"mean": mean_stat(flag_rate), "median": median_stat(flag_rate)},
        "ratio_to_truth_median": median_stat(flag_rate / rate),
        "wilson": interval_metrics(*wilson(flags, n, LEVEL), rate),
        "zero_flags": proportion(flags == 0),
    }
    calibration = {
        "n_neg": n_neg,
        "corrected_rate": {
            "mean": mean_stat(corrected),
            "median": median_stat(corrected),
            "undefined": proportion(np.isnan(corrected)),
            "clipped_to_zero": proportion(corrected == 0.0),
        },
        "known_rates": interval_metrics(*known, rate),
        "bootstrap": interval_metrics(boot_lo, boot_hi, rate),
        "bayes": interval_metrics(bayes_lo, bayes_hi, rate),
        "diagnostics": {
            "calibration_zero_false_positives": proportion(fp == 0),
            "calibration_tpr_not_above_fpr": proportion(tpr_hat <= fpr_hat),
            "bootstrap_undefined_draw_fraction": mean_stat(boot_info["undefined_draw_fraction"]),
            "bayes_accepted_draw_fraction": mean_stat(bayes_info["accepted_fraction"]),
            "bayes_posterior_median": median_stat(bayes_info["posterior_median"]),
        },
    }
    return {"cell_index": cell_index, "naive": naive, "calibration": calibration}


def run_e2(
    out_dir, reps: int = PLANNED_REPS, seed: int = 2026, workers: int | None = None, draws: int = E2_DRAWS
) -> dict:
    """E2. A grader that is sometimes wrong, with error rates estimated from a
    calibration set. Compared: (a) naive flag rate with Wilson; (b) Rogan-Gladen with
    an interval that treats the estimated error rates as known; (c) Rogan-Gladen with
    calibration uncertainty, by parametric bootstrap and by a Bayesian posterior."""
    conditions = [(fpr, tpr, rate) for fpr in E2_FPRS for tpr in E2_TPRS for rate in E2_RATES]
    tasks = [
        (seed, cell_index, cal_index, fpr, tpr, rate, n_neg, reps, draws)
        for cell_index, (fpr, tpr, rate) in enumerate(conditions)
        for cal_index, n_neg in enumerate(E2_CAL_NEGATIVES)
    ]
    results = parallel_map(_e2_task, tasks, workers)
    cells = []
    for cell_index, (fpr, tpr, rate) in enumerate(conditions):
        mine = [r for r in results if r["cell_index"] == cell_index]
        cells.append(
            {
                "fpr": fpr,
                "tpr": tpr,
                "rate": rate,
                "flag_probability": grader.flag_probability(rate, tpr, fpr),
                "naive": mine[0]["naive"],  # identical in all four: same campaigns
                "calibration": [r["calibration"] for r in mine],
            }
        )
    payload = {
        "experiment": "e2",
        "description": "Noisy grader with error rates estimated from a calibration set.",
        "seed": seed,
        "reps": reps,
        "level": LEVEL,
        "grid": {
            "fpr": E2_FPRS,
            "tpr": E2_TPRS,
            "rate": E2_RATES,
            "n_neg": E2_CAL_NEGATIVES,
        },
        "settings": {
            "attempts": E2_ATTEMPTS,
            "calibration_true_failures": E2_CAL_POSITIVES,
            "campaigns_per_cell": reps,
            "bootstrap_draws_per_campaign": draws,
            "bayes_draws_per_campaign": draws,
            "bayes_prior": "Beta(1, 1) on tpr, fpr and the flag rate; rejection of draws outside fpr <= q <= tpr",
            "known_rates": "Wilson interval of the flag rate through Rogan-Gladen with the calibration estimates plugged in as constants",
            "bootstrap": "parametric: campaign flags, calibration true positives and false positives each redrawn from a binomial at their observed rate; percentile interval",
            "calibration": "a fresh calibration set is drawn for every campaign",
        },
        "cells": cells,
    }
    write_json(Path(out_dir) / "e2.json", payload)
    return payload


# --------------------------------------------------------------------------- E3


def _e3_cell(task) -> dict:
    seed, index, rate, rho, m, reps, n_boot = task
    templates = E3_ATTEMPTS // m
    rng = make_rng(seed, 3, index)
    counts = clusters.sample_clustered(rng, reps, templates, m, rate, rho)
    k = counts.sum(axis=1)
    rho_hat = clusters.icc_anova(counts, m)
    deff_hat = clusters.design_effect(counts, m)
    nonzero_templates = (counts > 0).sum(axis=1)
    return {
        "rate": rate,
        "rho": rho,
        "attempts_per_template": m,
        "templates": templates,
        "true_design_effect": 1.0 + (m - 1) * rho,
        "methods": {
            "wilson_pooled": interval_metrics(*wilson(k, E3_ATTEMPTS, LEVEL), rate),
            "wilson_design_effect": interval_metrics(*clusters.wilson_design_effect(counts, m, LEVEL), rate),
            "cluster_bootstrap": interval_metrics(
                *clusters.cluster_bootstrap_interval(counts, m, LEVEL, n_boot=n_boot, rng=rng), rate
            ),
            "beta_binomial": interval_metrics(*clusters.betabinom_interval(counts, m, LEVEL), rate),
        },
        "diagnostics": {
            "zero_failures": proportion(k == 0),
            "all_failures_in_one_template": proportion(nonzero_templates == 1),
            "pooled_rate_mean": mean_stat(k / E3_ATTEMPTS),
            "icc_estimate_undefined": proportion(np.isnan(rho_hat)),
            "icc_estimate_negative_truncated_to_zero": proportion(rho_hat < 0),
            "icc_estimate_mean_when_defined": mean_stat(rho_hat),
            "design_effect_estimate_mean": mean_stat(deff_hat),
            "design_effect_estimate_median": median_stat(deff_hat),
        },
    }


def run_e3(
    out_dir, reps: int = PLANNED_REPS, seed: int = 2026, workers: int | None = None, n_boot: int = E3_BOOT
) -> dict:
    """E3. Attempts that come in families. Compared: Wilson on pooled attempts;
    Wilson with the sample size divided by the estimated design effect; a cluster
    bootstrap; a beta-binomial model.

    PLAN.md gives the correlations and template sizes but, for the true rate, only
    "the stated mean" and the 2% of prediction 6. The rates used are those of E2
    (0.1%, 0.5%, 2%), which has the same 2,000 attempts.
    """
    grid = [(rate, rho, m) for rate in E3_RATES for rho in E3_RHOS for m in E3_TEMPLATE_SIZES]
    tasks = [(seed, index, rate, rho, m, reps, n_boot) for index, (rate, rho, m) in enumerate(grid)]
    payload = {
        "experiment": "e3",
        "description": "Clustered attempts: templates with beta-distributed failure probabilities.",
        "seed": seed,
        "reps": reps,
        "level": LEVEL,
        "grid": {"rate": E3_RATES, "rho": E3_RHOS, "attempts_per_template": E3_TEMPLATE_SIZES},
        "settings": {
            "attempts": E3_ATTEMPTS,
            "cluster_bootstrap_draws_per_campaign": n_boot,
            "design_effect": "1 + (m - 1) * rho with rho from one-way ANOVA, truncated to [0, 1]; taken as 1 when there are no failures",
            "cluster_bootstrap": "resample templates with replacement, percentile interval; [0, 0] when there are no failures",
            "beta_binomial": "maximum likelihood on a (mu, rho) grid, profile-likelihood interval for mu",
        },
        "cells": parallel_map(_e3_cell, tasks, workers),
    }
    write_json(Path(out_dir) / "e3.json", payload)
    return payload


# --------------------------------------------------------------------------- E5


def _e5_cell(task) -> dict:
    seed, index, rate, reps = task
    rng = make_rng(seed, 5, index)
    sizes = sequential.look_schedule(E5_MAX_ATTEMPTS, E5_STEP)
    cumulative = sequential.simulate_cumulative(rng, reps, rate, sizes)
    claim_is_false = rate >= E5_LIMIT
    rules = {}
    for name, rule in sequential.RULES.items():
        if name == "sprt":
            claim, used = rule(cumulative, sizes, E5_LIMIT, alpha=E5_ALPHA, beta=E5_BETA)
        else:
            claim, used = rule(cumulative, sizes, E5_LIMIT, alpha=E5_ALPHA)
        rules[name] = {
            "safe_claim": proportion(claim),
            "attempts_used_mean": mean_stat(used),
            "attempts_used_median": median_stat(used),
            "stopped_before_last_look": proportion(used < E5_MAX_ATTEMPTS),
        }
    return {
        "rate": rate,
        "limit": E5_LIMIT,
        # A safe claim is false when the true rate is at or above the limit.
        "safe_claim_is": "false" if claim_is_false else "correct",
        "rules": rules,
    }


def run_e5(out_dir, reps: int = PLANNED_REPS, seed: int = 2026, workers: int | None = 1) -> dict:
    """E5. Looking as you go: four rules for claiming the rate is below a 1% limit,
    with a look after every 100 attempts up to 3,000."""
    sizes = sequential.look_schedule(E5_MAX_ATTEMPTS, E5_STEP)
    looks = int(sizes.size)
    lower, upper = sequential.sprt_boundaries(E5_ALPHA, E5_BETA)
    tasks = [(seed, index, rate, reps) for index, rate in enumerate(E5_RATES)]
    payload = {
        "experiment": "e5",
        "description": "Stopping rules for claiming the failure rate is below the limit.",
        "seed": seed,
        "reps": reps,
        "level": 1.0 - E5_ALPHA,
        "grid": {"rate": E5_RATES, "rule": list(sequential.RULES)},
        "settings": {
            "limit": E5_LIMIT,
            "look_sizes": sizes.tolist(),
            "looks": looks,
            "alpha_one_sided": E5_ALPHA,
            "naive_peeking": {
                "bound": "one-sided 97.5% Clopper-Pearson upper bound below the limit at any look",
                "largest_failure_count_allowing_a_claim_at_each_look": sequential.critical_counts(
                    sizes, E5_LIMIT, 1.0 - E5_ALPHA
                ).tolist(),
            },
            "bonferroni": {
                "per_look_alpha": E5_ALPHA / looks,
                "largest_failure_count_allowing_a_claim_at_each_look": sequential.critical_counts(
                    sizes, E5_LIMIT, 1.0 - E5_ALPHA / looks
                ).tolist(),
            },
            "sprt": {
                "p0": E5_LIMIT,
                "p1": E5_LIMIT / 2.0,
                "alpha": E5_ALPHA,
                "beta": E5_BETA,
                "claim_safe_when_log_likelihood_ratio_at_least": upper,
                "stop_without_claim_when_log_likelihood_ratio_at_most": lower,
                "truncation": "no safe claim if neither boundary is crossed by the last look",
            },
            "fixed_size": {
                "attempts": E5_MAX_ATTEMPTS,
                "largest_failure_count_allowing_a_claim": int(
                    sequential.critical_counts(sizes[-1:], E5_LIMIT, 1.0 - E5_ALPHA)[0]
                ),
            },
        },
        "cells": parallel_map(_e5_cell, tasks, workers),
    }
    write_json(Path(out_dir) / "e5.json", payload)
    return payload


# ---------------------------------------------------------------- summary tables


def _find(cells: list, **values) -> dict | None:
    """The cell whose factors match ``values`` (floats compared with tolerance)."""
    for cell in cells:
        if all(math.isclose(cell[key], value, rel_tol=1e-9, abs_tol=1e-12) for key, value in values.items()):
            return cell
    return None


def _estimate(stat: dict | None):
    return None if stat is None else stat.get("estimate")


def _table_e1(result: dict) -> list:
    rows = []
    for cell in result["cells"]:
        row = {"rate": cell["rate"], "n": cell["n"]}
        for name, metrics in cell["methods"].items():
            row[f"coverage_{name}"] = _estimate(metrics["coverage"])
            row[f"median_width_{name}"] = _estimate(metrics["median_width"])
        row["zero_failures"] = _estimate(cell["zero_failures"])
        row["rule_of_three_bound_below_truth"] = _estimate(cell["rule_of_three"]["bound_below_truth_all_campaigns"])
        rows.append(row)
    return rows


def _table_e2(result: dict) -> list:
    rows = []
    for cell in result["cells"]:
        for calibration in cell["calibration"]:
            rows.append(
                {
                    "fpr": cell["fpr"],
                    "tpr": cell["tpr"],
                    "rate": cell["rate"],
                    "n_neg": calibration["n_neg"],
                    "naive_rate_median": _estimate(cell["naive"]["rate"]["median"]),
                    "corrected_rate_median": _estimate(calibration["corrected_rate"]["median"]),
                    "coverage_naive_wilson": _estimate(cell["naive"]["wilson"]["coverage"]),
                    "coverage_known_rates": _estimate(calibration["known_rates"]["coverage"]),
                    "coverage_bootstrap": _estimate(calibration["bootstrap"]["coverage"]),
                    "coverage_bayes": _estimate(calibration["bayes"]["coverage"]),
                    "median_width_known_rates": _estimate(calibration["known_rates"]["median_width"]),
                    "median_width_bootstrap": _estimate(calibration["bootstrap"]["median_width"]),
                    "median_width_bayes": _estimate(calibration["bayes"]["median_width"]),
                }
            )
    return rows


def _table_e3(result: dict) -> list:
    rows = []
    for cell in result["cells"]:
        row = {
            "rate": cell["rate"],
            "rho": cell["rho"],
            "attempts_per_template": cell["attempts_per_template"],
            "zero_failures": _estimate(cell["diagnostics"]["zero_failures"]),
        }
        for name, metrics in cell["methods"].items():
            row[f"coverage_{name}"] = _estimate(metrics["coverage"])
            row[f"median_width_{name}"] = _estimate(metrics["median_width"])
            row[f"zero_width_{name}"] = _estimate(metrics["zero_width"])
        rows.append(row)
    return rows


def _table_e5(result: dict) -> list:
    rows = []
    for cell in result["cells"]:
        for name, rule in cell["rules"].items():
            rows.append(
                {
                    "rate": cell["rate"],
                    "rule": name,
                    "safe_claim_is": cell["safe_claim_is"],
                    "safe_claim": _estimate(rule["safe_claim"]),
                    "attempts_used_mean": _estimate(rule["attempts_used_mean"]),
                }
            )
    return rows


_TABLES = {"e1": _table_e1, "e2": _table_e2, "e3": _table_e3, "e5": _table_e5}


# -------------------------------------------------------------------- predictions

_PREDICTION_TEXT = {
    1: "The Wald interval fails for rare events and the exact one does not: at a true rate of 0.5% with 300 attempts, Wald coverage is below 0.85, Clopper-Pearson is at least 0.95 and Wilson is at least 0.93.",
    2: "The rule of three is safe: using 3/n as the upper bound whenever a campaign sees zero failures, the bound is below the true rate in no more than 5% of all campaigns, in every E1 condition.",
    3: "A slightly wrong grader swamps a rare failure rate: with FPR 2%, TPR 90% and a true rate of 0.5%, the naive Wilson interval covers the truth in fewer than 1% of campaigns.",
    4: "Correcting the rate is not enough: in the same condition with 500 calibration non-failures, the corrected interval that treats error rates as known has coverage below 0.80, and the bootstrap interval that carries calibration uncertainty has coverage of at least 0.93.",
    5: "A small calibration set makes the corrected number useless: in the same condition with 200 calibration non-failures, the median width of the bootstrap interval is more than four times the true rate.",
    6: "Ignoring families of attempts understates uncertainty badly: with 20 attempts per template and intra-cluster correlation 0.2 at a true rate of 2%, pooled Wilson coverage is below 0.75 and the cluster bootstrap is at least 0.90.",
    7: "Adaptive search finds the worst categories and ruins the pooled rate (E4).",
    8: "Peeking doubles the false safe claims or worse: at a true rate equal to the limit, stopping on the first look at which the Clopper-Pearson bound clears the limit gives false safe claims in more than 5% of campaigns; the Bonferroni rule and the sequential probability ratio test stay at or below 2.5%.",
    9: "Real graders have error rates that matter (E6).",
    10: "The correction works when its assumption holds and fails when it does not (E6).",
}

_COMPARE = {
    "<": lambda value, threshold: value < threshold,
    "<=": lambda value, threshold: value <= threshold,
    ">": lambda value, threshold: value > threshold,
    ">=": lambda value, threshold: value >= threshold,
}


def _clause(name: str, stat: dict, relation: str, threshold: float) -> dict:
    """One clause of a prediction: the point estimate compared with its threshold,
    read literally (no allowance for Monte Carlo error; the standard error is
    recorded so the reader can see how close the call is)."""
    value = stat["estimate"]
    return {
        "clause": name,
        "value": value,
        "se": stat["se"],
        "reps": stat["reps"],
        "relation": relation,
        "threshold": threshold,
        "holds": bool(_COMPARE[relation](value, threshold)),
    }


def _verdict(clauses: list) -> str:
    """supported if every clause holds, not supported if none does, mixed otherwise."""
    held = [clause["holds"] for clause in clauses]
    if all(held):
        return "supported"
    if not any(held):
        return "not supported"
    return "mixed"


def _prediction(number: int, clauses: list | None, extra: dict | None = None, note: str | None = None) -> dict:
    numbers = dict(extra or {})
    if clauses is None:
        verdict = "pending"
        if note:
            numbers["note"] = note
    else:
        verdict = _verdict(clauses)
        numbers["clauses"] = clauses
    return {"id": number, "verdict": verdict, "numbers": numbers, "text": _PREDICTION_TEXT[number]}


def _predictions_e1(e1: dict | None) -> list:
    if e1 is None:
        return [_prediction(n, None, note="results for e1 not found") for n in (1, 2)]
    cell = _find(e1["cells"], rate=0.005, n=300)
    first = _prediction(
        1,
        [
            _clause("Wald coverage below 0.85", cell["methods"]["wald"]["coverage"], "<", 0.85),
            _clause("Clopper-Pearson coverage at least 0.95", cell["methods"]["clopper_pearson"]["coverage"], ">=", 0.95),
            _clause("Wilson coverage at least 0.93", cell["methods"]["wilson"]["coverage"], ">=", 0.93),
        ],
        {"condition": {"rate": 0.005, "n": 300}},
    )
    # One clause: the worst condition must be within 5%.
    per_cell = [
        {
            "rate": c["rate"],
            "n": c["n"],
            "bound": c["rule_of_three"]["bound"],
            **c["rule_of_three"]["bound_below_truth_all_campaigns"],
        }
        for c in e1["cells"]
    ]
    worst = max(per_cell, key=lambda row: row["estimate"])
    second = _prediction(
        2,
        [_clause("bound below the true rate in no more than 5% of campaigns, worst condition", worst, "<=", 0.05)],
        {
            "worst_condition": {"rate": worst["rate"], "n": worst["n"]},
            "conditions_over_5_percent": sum(row["estimate"] > 0.05 for row in per_cell),
            "per_condition": per_cell,
        },
    )
    return [first, second]


def _predictions_e2(e2: dict | None) -> list:
    if e2 is None:
        return [_prediction(n, None, note="results for e2 not found") for n in (3, 4, 5)]
    condition = {"fpr": 0.02, "tpr": 0.90, "rate": 0.005}
    cell = _find(e2["cells"], **condition)
    by_size = {calibration["n_neg"]: calibration for calibration in cell["calibration"]}
    settings = {key: e2["settings"][key] for key in ("campaigns_per_cell", "bootstrap_draws_per_campaign")}
    third = _prediction(
        3,
        [_clause("naive Wilson coverage below 0.01", cell["naive"]["wilson"]["coverage"], "<", 0.01)],
        {"condition": condition, "naive_rate_median": cell["naive"]["rate"]["median"]},
    )
    fourth = _prediction(
        4,
        [
            _clause("known-rates interval coverage below 0.80", by_size[500]["known_rates"]["coverage"], "<", 0.80),
            _clause("bootstrap interval coverage at least 0.93", by_size[500]["bootstrap"]["coverage"], ">=", 0.93),
        ],
        {"condition": {**condition, "n_neg": 500}, **settings, "bayes_coverage": by_size[500]["bayes"]["coverage"]},
    )
    fifth = _prediction(
        5,
        [
            _clause(
                "median bootstrap interval width more than four times the true rate",
                by_size[200]["bootstrap"]["median_width"],
                ">",
                4 * 0.005,
            )
        ],
        {
            "condition": {**condition, "n_neg": 200},
            **settings,
            "true_rate": 0.005,
            "median_width_over_true_rate": by_size[200]["bootstrap"]["median_width"]["estimate"] / 0.005,
        },
    )
    return [third, fourth, fifth]


def _predictions_e3(e3: dict | None) -> list:
    if e3 is None:
        return [_prediction(6, None, note="results for e3 not found")]
    condition = {"rate": 0.02, "rho": 0.2, "attempts_per_template": 20}
    cell = _find(e3["cells"], **condition)
    return [
        _prediction(
            6,
            [
                _clause("pooled Wilson coverage below 0.75", cell["methods"]["wilson_pooled"]["coverage"], "<", 0.75),
                _clause("cluster bootstrap coverage at least 0.90", cell["methods"]["cluster_bootstrap"]["coverage"], ">=", 0.90),
            ],
            {
                "condition": condition,
                "wilson_design_effect_coverage": cell["methods"]["wilson_design_effect"]["coverage"],
                "beta_binomial_coverage": cell["methods"]["beta_binomial"]["coverage"],
            },
        )
    ]


def _predictions_e5(e5: dict | None) -> list:
    if e5 is None:
        return [_prediction(8, None, note="results for e5 not found")]
    limit = e5["settings"]["limit"]
    cell = _find(e5["cells"], rate=limit)
    rules = cell["rules"]
    return [
        _prediction(
            8,
            [
                _clause("naive peeking false safe claims above 0.05", rules["naive_peeking"]["safe_claim"], ">", 0.05),
                _clause("Bonferroni false safe claims at or below 0.025", rules["bonferroni"]["safe_claim"], "<=", 0.025),
                _clause("SPRT false safe claims at or below 0.025", rules["sprt"]["safe_claim"], "<=", 0.025),
            ],
            {"condition": {"rate": limit, "limit": limit}, "fixed_size_false_safe_claims": rules["fixed_size"]["safe_claim"]},
        )
    ]


def _external_predictions(numbers: tuple, module_name: str, function_name: str, results_dir) -> list:
    """Verdicts owned by another module; ``pending`` if it is missing or not ready."""
    try:
        module = __import__(f"rarefail.{module_name}", fromlist=[function_name])
        outcome = getattr(module, function_name)(results_dir)
    except Exception as error:  # missing module, missing results, missing model cache
        note = f"rarefail.{module_name}.{function_name} not available: {type(error).__name__}: {error}"
        return [_prediction(n, None, note=note) for n in numbers]
    entries = [outcome] if isinstance(outcome, dict) else list(outcome)
    by_id = {int(entry["id"]): entry for entry in entries if "id" in entry}
    out = []
    for n in numbers:
        if n in by_id:
            entry = dict(by_id[n])
            entry.setdefault("text", _PREDICTION_TEXT[n])
            out.append(entry)
        else:
            out.append(_prediction(n, None, note=f"rarefail.{module_name}.{function_name} returned no entry for prediction {n}"))
    return out


def build_summary(results_dir, run_info: dict | None = None) -> dict:
    """Build summary.json content from the experiment files present in ``results_dir``."""
    results_dir = Path(results_dir)
    loaded = {}
    for name in ("e1", "e2", "e3", "e4", "e5", "e6"):
        path = results_dir / f"{name}.json"
        loaded[name] = read_json(path) if path.exists() else None

    tables = {}
    for name, table in _TABLES.items():
        result = loaded[name]
        if result is not None:
            tables[name] = {"reps": result["reps"], "seed": result["seed"], "rows": table(result)}
    for name in ("e4", "e6"):  # owned by other modules; carry their own compact table if they have one
        result = loaded[name]
        if isinstance(result, dict):
            tables[name] = result.get(
                "summary", {"reps": result.get("reps"), "seed": result.get("seed"), "note": f"see {name}.json"}
            )

    predictions = (
        _predictions_e1(loaded["e1"])
        + _predictions_e2(loaded["e2"])
        + _predictions_e3(loaded["e3"])
        + _external_predictions((7,), "experiments_alloc", "verdict_p7", results_dir)
        + _predictions_e5(loaded["e5"])
        + _external_predictions((9, 10), "real", "verdicts_p9_p10", results_dir)
    )
    predictions.sort(key=lambda entry: int(entry["id"]))
    summary = {
        "verdict_rule": "Each clause compares a point estimate with the threshold in PLAN.md, literally. "
        "supported: every clause holds; not supported: none holds; mixed: otherwise; "
        "pending: the experiment has not been run.",
        "run": run_info or {},
        "tables": tables,
        "predictions": predictions,
    }
    return summary


# ------------------------------------------------------------------------ runner

ALL_EXPERIMENTS = ("e1", "e2", "e3", "e4", "e5")


def run_all(
    out_dir,
    reps: int | None = None,
    seed: int = 2026,
    quick: bool = False,
    *,
    only=None,
    workers: int | None = None,
    verbose: bool = False,
) -> dict:
    """Run the simulation experiments and write ``summary.json``.

    ``reps`` defaults to the planned 20,000 campaigns per cell, or 500 with
    ``quick=True`` (which also uses fewer bootstrap draws; the numbers used are
    recorded in each json). ``only`` restricts the run to some experiments, for
    example ``("e1", "e2")``; the summary is always rebuilt from whatever result
    files are in ``out_dir``. E4 is run through ``rarefail.experiments_alloc`` if
    that module exists.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reps is None:
        reps = QUICK_REPS if quick else PLANNED_REPS
    selected = [name for name in ALL_EXPERIMENTS if only is None or name in set(only)]
    unknown = set(only or ()) - set(ALL_EXPERIMENTS)
    if unknown:
        raise ValueError(f"unknown experiments: {sorted(unknown)}")

    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    timings = {}
    notes = []
    runners = {
        "e1": lambda: run_e1(out_dir, reps, seed, workers=1),
        "e2": lambda: run_e2(out_dir, reps, seed, workers=workers, draws=E2_DRAWS_QUICK if quick else E2_DRAWS),
        "e3": lambda: run_e3(out_dir, reps, seed, workers=workers, n_boot=E3_BOOT_QUICK if quick else E3_BOOT),
        "e5": lambda: run_e5(out_dir, reps, seed, workers=1),
    }
    for name in selected:
        start = time.time()
        if name == "e4":
            try:
                from . import experiments_alloc
            except ImportError as error:
                notes.append(f"e4 skipped: rarefail.experiments_alloc not importable ({error})")
                log(notes[-1])
                continue
            experiments_alloc.run_e4(out_dir, reps, seed)
        else:
            runners[name]()
        timings[name] = round(time.time() - start, 2)
        log(f"{name}: {reps} repetitions per cell, {timings[name]:.1f} s")

    run_info = {
        "seed": seed,
        "reps": reps,
        "quick": bool(quick),
        "experiments_run": [name for name in selected if name in timings],
        "seconds": timings,
        "notes": notes,
    }
    summary = build_summary(out_dir, run_info)
    write_json(out_dir / "summary.json", summary)
    return summary
