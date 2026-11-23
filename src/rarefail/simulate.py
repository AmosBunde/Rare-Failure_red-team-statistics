"""Shared Monte Carlo helpers: seeded generators, summary statistics with Monte Carlo
standard errors, a row-wise quantile that tolerates undefined draws, and json output.

Every summary is a dict ``{"estimate": ..., "se": ..., "reps": ...}`` so that each
number in results/*.json carries its own Monte Carlo standard error and the number of
repetitions behind it.
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

__all__ = [
    "make_rng",
    "spawn_rngs",
    "proportion",
    "mean_stat",
    "median_stat",
    "interval_metrics",
    "row_quantiles",
    "parallel_map",
    "default_workers",
    "to_jsonable",
    "write_json",
    "read_json",
]


def make_rng(seed: int, *key: int) -> np.random.Generator:
    """Generator for one cell of one experiment.

    ``key`` identifies the stream (experiment number, cell index, ...). Streams with
    different keys are statistically independent, and the result does not depend on
    the order in which cells are run or on how many worker processes run them.
    """
    sequence = np.random.SeedSequence(int(seed), spawn_key=tuple(int(x) for x in key))
    return np.random.default_rng(sequence)


def spawn_rngs(seed: int, count: int, *key: int) -> list[np.random.Generator]:
    """``count`` independent generators under the stream ``key``."""
    return [make_rng(seed, *key, i) for i in range(count)]


def proportion(flags) -> dict:
    """Fraction of True values with its binomial standard error.

    The standard error is sqrt(p (1 - p) / reps), so it is 0 when the observed
    fraction is exactly 0 or 1; read such cells as "fewer than about 3 / reps".
    """
    flags = np.asarray(flags, dtype=bool)
    reps = int(flags.size)
    if reps == 0:
        return {"estimate": None, "se": None, "reps": 0}
    p = float(flags.mean())
    return {"estimate": p, "se": math.sqrt(p * (1.0 - p) / reps), "reps": reps}


def mean_stat(values) -> dict:
    """Mean of the finite values with standard error sd / sqrt(reps)."""
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    reps = int(values.size)
    if reps == 0:
        return {"estimate": None, "se": None, "reps": 0}
    se = float(values.std(ddof=1) / math.sqrt(reps)) if reps > 1 else None
    return {"estimate": float(values.mean()), "se": se, "reps": reps}


def median_stat(values) -> dict:
    """Median of the finite values with a distribution-free standard error.

    The standard error is half the distance between the order statistics at ranks
    reps/2 -/+ sqrt(reps)/2, which bracket the median with about 68% confidence.
    """
    values = np.asarray(values, dtype=float).ravel()
    values = np.sort(values[np.isfinite(values)])
    reps = int(values.size)
    if reps == 0:
        return {"estimate": None, "se": None, "reps": 0}
    half = math.sqrt(reps) / 2.0
    lower = int(max(math.floor(reps / 2.0 - half), 0))
    upper = int(min(math.ceil(reps / 2.0 + half), reps - 1))
    se = float((values[upper] - values[lower]) / 2.0) if reps > 1 else None
    return {"estimate": float(np.median(values)), "se": se, "reps": reps}


def interval_metrics(lo, hi, truth: float) -> dict:
    """Coverage and width of intervals scored against the true rate.

    An undefined interval (NaN bound) counts as not covering the truth; how often
    that happens is reported as ``undefined``. ``zero_width`` is the fraction of
    degenerate intervals with lo == hi (for example [0, 0]).
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    defined = np.isfinite(lo) & np.isfinite(hi)
    covered = defined & (lo <= truth) & (truth <= hi)
    width = np.where(defined, hi - lo, np.nan)
    return {
        "coverage": proportion(covered),
        "miss_interval_below_truth": proportion(defined & (hi < truth)),
        "miss_interval_above_truth": proportion(defined & (lo > truth)),
        "mean_width": mean_stat(width),
        "median_width": median_stat(width),
        "undefined": proportion(~defined),
        "zero_width": proportion(defined & (hi == lo)),
    }


def row_quantiles(draws: np.ndarray, probs) -> np.ndarray:
    """Quantiles along axis 1, ignoring NaN, with linear interpolation.

    ``draws`` has shape (rows, draws) and is sorted in place. Returns an array of
    shape (len(probs), rows); a row with no finite draw gives NaN. Matches
    ``np.nanquantile(draws, probs, axis=1)`` but is much faster.
    """
    draws.sort(axis=1)  # NaN sorts to the end of each row
    rows = draws.shape[0]
    valid = np.sum(~np.isnan(draws), axis=1)
    out = np.full((len(probs), rows), np.nan)
    has = valid > 0
    if not has.any():
        return out
    row_index = np.arange(rows)
    last = np.maximum(valid - 1, 0)
    for i, q in enumerate(probs):
        position = q * last
        below = np.floor(position).astype(np.int64)
        above = np.minimum(below + 1, last)
        weight = position - below
        value = draws[row_index, below] * (1.0 - weight) + draws[row_index, above] * weight
        out[i] = np.where(has, value, np.nan)
    return out


def default_workers() -> int:
    """Worker processes for the experiment grids (override with RAREFAIL_WORKERS)."""
    env = os.environ.get("RAREFAIL_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, min(8, os.cpu_count() or 1))


def parallel_map(function, tasks: list, workers: int | None = None) -> list:
    """Map ``function`` over ``tasks``, in order, optionally across processes.

    Each task carries its own seed key, so results are identical for any number of
    workers. Worker processes are started with "spawn" so that nothing is inherited
    from the parent (for example a loaded PyTorch).
    """
    workers = default_workers() if workers is None else max(1, int(workers))
    workers = min(workers, len(tasks)) if tasks else 1
    if workers <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(function, tasks))


def to_jsonable(obj):
    """Convert NumPy types to plain Python and non-finite floats to None."""
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
