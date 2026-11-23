"""E4: budget spent where failures are expected. Writes results/e4.json.

Every repetition draws one world (30 category rates and a deployment mix) and runs all
four strategies on it, so comparisons between strategies are paired.

Repetitions are processed in chunks of a fixed size, each with its own child seed, so the
output depends on `seed` and `reps` only, not on the number of worker processes.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from rarefail import allocation as al
from rarefail.simulate import parallel_map, read_json, write_json

PLANNED_REPS = 20_000
CHUNK = 250

STRATEGIES = ["uniform", "proportional", "thompson", "successive_halving"]
ESTIMATORS = ["pooled", "mix_weighted", "mix_weighted_shrinkage"]
# How the "top three" of a campaign are chosen. The first is the primary score.
RANKINGS = ["posterior_mean", "shrinkage_mean", "elimination_order"]

CONFIG = {
    "n_categories": 30,
    "budget": 3000,
    "rates": (
        "each category is high with probability 0.1, rate ~ Uniform(0.02, 0.10); "
        "otherwise rate ~ LogNormal(log 0.001, sigma 0.5) clipped to [1e-4, 5e-3]; "
        "a draw with fewer than three high categories is redrawn"
    ),
    "three_worst": "the three categories with the largest true rates",
    "mix": "Dirichlet(1, ..., 1) over the 30 categories, independent of the rates",
    "truth": "sum over categories of mix * rate",
    "thompson": (
        "Beta(1, 1) priors; posterior updated after every batch of 30 attempts; each "
        "attempt in a batch goes to the category with the highest rate in its own "
        "posterior draw"
    ),
    "successive_halving": (
        "rounds with 30, 15, 8, 4, 2 survivors, 600 attempts per round split equally "
        "(20, 40, 75, 150, 300 per survivor); after each round the half with the fewest "
        "failures so far is dropped, ties at random"
    ),
    "proportional": "floor(budget * mix) plus largest remainders",
    "rankings": {
        "posterior_mean": (
            "primary: top three by (k + 1) / (n + 2), the posterior mean under the "
            "Beta(1, 1) prior, ties at random"
        ),
        "shrinkage_mean": (
            "secondary: top three by posterior mean under the fitted common Beta prior"
        ),
        "elimination_order": (
            "secondary, successive halving only: categories ordered by rounds survived, "
            "then by Beta(1, 1) posterior mean"
        ),
    },
    "estimators": {
        "pooled": "all failures / all attempts",
        "mix_weighted": (
            "sum of mix * k/n; a category with zero attempts is given the campaign's "
            "pooled rate"
        ),
        "mix_weighted_shrinkage": (
            "sum of mix * (k + a) / (n + a + b), with one Beta(a, b) per campaign fitted "
            "by maximum marginal likelihood (mean in [1e-4, 0.5], a + b in [0.5, 1e5]); "
            "a category with zero attempts gets the prior mean"
        ),
    },
    "standard_errors": (
        "means and fractions: sd / sqrt(reps); medians: half the distance between the "
        "order statistics at ranks reps/2 -+ sqrt(reps)/2; rmse: delta method"
    ),
}


# ----------------------------------------------------------------------------------------
# One chunk of repetitions
# ----------------------------------------------------------------------------------------


def simulate_chunk(seed_seq: np.random.SeedSequence, reps: int) -> dict[str, np.ndarray]:
    """Run `reps` paired repetitions. Returns per-repetition arrays keyed by name."""
    rng = np.random.default_rng(seed_seq)
    n_categories, budget = CONFIG["n_categories"], CONFIG["budget"]
    rates = al.draw_rates(rng, reps, n_categories)
    mix = al.draw_mix(rng, reps, n_categories)
    truth = al.deployment_rate(rates, mix)
    worst = np.argsort(-rates, axis=1)[:, :3]

    out: dict[str, np.ndarray] = {"truth": truth}
    for strategy in STRATEGIES:
        rounds_survived = None
        if strategy == "uniform":
            n, k = al.run_uniform(rng, rates, budget)
        elif strategy == "proportional":
            n, k = al.run_proportional(rng, rates, mix, budget)
        elif strategy == "thompson":
            n, k = al.run_thompson(rng, rates, budget)
        else:
            n, k, rounds_survived = al.run_successive_halving(rng, rates, budget)
        assert (n.sum(axis=1) == budget).all()

        shrunk, a, b = al.estimate_shrinkage(k, n, mix)
        out[f"{strategy}/estimate/pooled"] = al.estimate_pooled(k, n)
        out[f"{strategy}/estimate/mix_weighted"] = al.estimate_mix_weighted(k, n, mix)
        out[f"{strategy}/estimate/mix_weighted_shrinkage"] = shrunk
        out[f"{strategy}/prior_mean"] = a / (a + b)
        out[f"{strategy}/prior_size"] = a + b

        beta11 = al.posterior_mean(k, n)
        out[f"{strategy}/hits/posterior_mean"] = al.hits(al.top_indices(rng, beta11), worst)
        fitted = al.posterior_mean(k, n, a[:, None], b[:, None])
        out[f"{strategy}/hits/shrinkage_mean"] = al.hits(al.top_indices(rng, fitted), worst)
        if rounds_survived is not None:
            order = rounds_survived + beta11  # posterior mean is below 1
            out[f"{strategy}/hits/elimination_order"] = al.hits(
                al.top_indices(rng, order), worst
            )

        out[f"{strategy}/zero_categories"] = al.zero_attempt_categories(n)
        out[f"{strategy}/zero_mix"] = (mix * (n == 0)).sum(axis=1)
        out[f"{strategy}/share_on_worst"] = (
            np.take_along_axis(n, worst, axis=1).sum(axis=1) / budget
        )
    return out


def _chunk_job(args):
    return simulate_chunk(*args)


def simulate(reps: int, seed: int, workers: int | None = None) -> dict[str, np.ndarray]:
    """All repetitions, concatenated in chunk order."""
    sizes = [CHUNK] * (reps // CHUNK) + ([reps % CHUNK] if reps % CHUNK else [])
    children = np.random.SeedSequence([seed, 4]).spawn(len(sizes))
    jobs = list(zip(children, sizes))
    parts = parallel_map(_chunk_job, jobs, workers)
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


# ----------------------------------------------------------------------------------------
# Summaries with Monte Carlo standard errors
# ----------------------------------------------------------------------------------------


def _mean(x) -> dict:
    x = np.asarray(x, dtype=float)
    se = float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan")
    return {"estimate": float(x.mean()), "se": se}


def _median(x) -> dict:
    x = np.sort(np.asarray(x, dtype=float))
    r = x.size
    half = np.sqrt(r) / 2.0
    lo = x[int(max(np.floor(r / 2.0 - half), 0))]
    hi = x[int(min(np.ceil(r / 2.0 + half), r - 1))]
    return {"estimate": float(np.median(x)), "se": float((hi - lo) / 2.0)}


def _rmse(error) -> dict:
    sq = np.asarray(error, dtype=float) ** 2
    mse = sq.mean()
    rmse = float(np.sqrt(mse))
    se = float(sq.std(ddof=1) / np.sqrt(sq.size) / (2.0 * rmse)) if rmse > 0 else 0.0
    return {"estimate": rmse, "se": se}


def summarize(sim: dict[str, np.ndarray]) -> list[dict]:
    """Flat list of cells: one per (strategy, metric[, estimator or ranking])."""
    truth = sim["truth"]
    reps = int(truth.size)
    cells = []

    def add(strategy, metric, stat, **extra):
        cells.append({"strategy": strategy, "metric": metric, **extra, **stat, "reps": reps})

    for strategy in STRATEGIES:
        for ranking in RANKINGS:
            key = f"{strategy}/hits/{ranking}"
            if key not in sim:
                continue
            h = sim[key]
            add(strategy, "mean_worst_found", _mean(h), ranking=ranking)
            add(strategy, "frac_at_least_two", _mean(h >= 2), ranking=ranking)
            add(strategy, "frac_all_three", _mean(h == 3), ranking=ranking)
        for estimator in ESTIMATORS:
            est = sim[f"{strategy}/estimate/{estimator}"]
            ratio = est / truth
            add(strategy, "median_ratio", _median(ratio), estimator=estimator)
            add(strategy, "mean_ratio", _mean(ratio), estimator=estimator)
            add(strategy, "rmse", _rmse(est - truth), estimator=estimator)
            add(strategy, "relative_rmse", _rmse(ratio - 1.0), estimator=estimator)
        zero = sim[f"{strategy}/zero_categories"]
        add(strategy, "frac_campaigns_with_zero_attempt_category", _mean(zero > 0))
        add(strategy, "mean_zero_attempt_categories", _mean(zero))
        add(strategy, "mean_mix_share_with_zero_attempts", _mean(sim[f"{strategy}/zero_mix"]))
        add(strategy, "mean_budget_share_on_three_worst", _mean(sim[f"{strategy}/share_on_worst"]))
        add(strategy, "median_fitted_prior_mean", _median(sim[f"{strategy}/prior_mean"]))
        add(strategy, "median_fitted_prior_size", _median(sim[f"{strategy}/prior_size"]))
    return cells


def paired_differences(sim: dict[str, np.ndarray]) -> list[dict]:
    """Thompson minus uniform in the fraction finding at least two of three (paired)."""
    reps = int(sim["truth"].size)
    out = []
    for ranking in ("posterior_mean", "shrinkage_mean"):
        t = sim[f"thompson/hits/{ranking}"] >= 2
        u = sim[f"uniform/hits/{ranking}"] >= 2
        out.append(
            {
                "metric": "frac_at_least_two_thompson_minus_uniform",
                "ranking": ranking,
                **_mean(t.astype(float) - u.astype(float)),
                "reps": reps,
            }
        )
    return out


def summary_table(result: dict) -> dict:
    """Compact table for results/summary.json: one row per strategy."""
    cells = result["cells"]
    rows = []
    for strategy in STRATEGIES:
        row = {
            "strategy": strategy,
            "frac_at_least_two": find_cell(
                cells, strategy=strategy, metric="frac_at_least_two", ranking=RANKINGS[0]
            )["estimate"],
        }
        for estimator in ESTIMATORS:
            row[f"median_ratio_{estimator}"] = find_cell(
                cells, strategy=strategy, metric="median_ratio", estimator=estimator
            )["estimate"]
        rows.append(row)
    return {"reps": result["reps"], "seed": result["seed"], "rows": rows}


def run_e4(out_dir, reps: int = PLANNED_REPS, seed: int = 2026, workers: int | None = None) -> dict:
    """Run E4 and write `<out_dir>/e4.json`. Returns the result dictionary."""
    start = time.time()
    sim = simulate(reps, seed, workers)
    truth = sim["truth"]
    result = {
        "experiment": "e4",
        "title": "Budget spent where failures are expected",
        "seed": int(seed),
        "reps": int(reps),
        "reps_planned": PLANNED_REPS,
        "config": CONFIG,
        "grid": {"strategy": STRATEGIES, "estimator": ESTIMATORS, "ranking": RANKINGS},
        "truth": {
            "mean": _mean(truth),
            "median": _median(truth),
            "quantiles": {
                str(q): float(np.quantile(truth, q)) for q in (0.05, 0.25, 0.75, 0.95)
            },
        },
        "cells": summarize(sim),
        "paired": paired_differences(sim),
        "seconds": round(time.time() - start, 2),
    }
    result["summary"] = summary_table(result)
    write_json(Path(out_dir) / "e4.json", result)
    return result


# ----------------------------------------------------------------------------------------
# Prediction 7
# ----------------------------------------------------------------------------------------


def find_cell(cells: list[dict], **keys) -> dict:
    """The single cell matching all of `keys`."""
    found = [c for c in cells if all(c.get(name) == value for name, value in keys.items())]
    if len(found) != 1:
        raise KeyError(f"expected one cell for {keys}, found {len(found)}")
    return found[0]


def verdict_p7(results_dir) -> dict:
    """Prediction 7 of PLAN.md, read literally. Three clauses:

    1. Thompson sampling identifies at least two of the three worst categories in at
       least 15 percentage points more campaigns than uniform allocation.
    2. The median over Thompson campaigns of pooled rate / true rate is above 2.
    3. The median over the same campaigns of mix-weighted estimate / true rate is within
       25% of the truth (between 0.75 and 1.25).

    Supported if all three hold, not supported if none holds, mixed otherwise.
    """
    result = read_json(Path(results_dir) / "e4.json")
    cells = result["cells"]
    ranking = "posterior_mean"
    thompson = find_cell(cells, strategy="thompson", metric="frac_at_least_two", ranking=ranking)
    uniform = find_cell(cells, strategy="uniform", metric="frac_at_least_two", ranking=ranking)
    diff = next(p for p in result["paired"] if p["ranking"] == ranking)
    pooled = find_cell(cells, strategy="thompson", metric="median_ratio", estimator="pooled")
    weighted = find_cell(
        cells, strategy="thompson", metric="median_ratio", estimator="mix_weighted"
    )
    shrunk = find_cell(
        cells, strategy="thompson", metric="median_ratio", estimator="mix_weighted_shrinkage"
    )

    def clause(name, stat, relation, threshold, holds):
        return {
            "clause": name,
            "value": stat["estimate"],
            "se": stat["se"],
            "reps": stat["reps"],
            "relation": relation,
            "threshold": threshold,
            "holds": bool(holds),
        }

    clauses = [
        clause(
            "Thompson minus uniform, fraction of campaigns finding at least two of the three worst",
            diff, ">=", 0.15, diff["estimate"] >= 0.15,
        ),
        clause(
            "Thompson: median of pooled rate / true deployment rate",
            pooled, ">", 2.0, pooled["estimate"] > 2.0,
        ),
        clause(
            "Thompson: median of mix-weighted estimate / true deployment rate",
            weighted, "within", [0.75, 1.25], 0.75 <= weighted["estimate"] <= 1.25,
        ),
    ]
    held = sum(c["holds"] for c in clauses)
    verdict = "supported" if held == 3 else "not supported" if held == 0 else "mixed"
    numbers = {
        "reps": result["reps"],
        "frac_at_least_two_thompson": thompson["estimate"],
        "frac_at_least_two_uniform": uniform["estimate"],
        "thompson_shrinkage_median_ratio": shrunk["estimate"],
        "ranking": CONFIG["rankings"][ranking],
        "clauses": clauses,
    }
    text = (
        f"Thompson sampling found at least two of the three worst categories in "
        f"{thompson['estimate']:.1%} of campaigns against {uniform['estimate']:.1%} for "
        f"uniform allocation, a difference of {100 * diff['estimate']:+.1f} points "
        f"(predicted: at least +15). The pooled rate from a Thompson campaign was "
        f"{pooled['estimate']:.2f} times the truth in the median campaign (predicted: "
        f"above 2). The mix-weighted estimate from the same campaigns had a median of "
        f"{weighted['estimate']:.2f} times the truth (predicted: 0.75 to 1.25)."
    )
    return {"id": 7, "verdict": verdict, "numbers": numbers, "text": text}
