"""Stopping rules for the claim "the failure rate is below the limit".

A campaign is looked at after a schedule of cumulative sizes (for example every 100
attempts up to 3,000). ``cumulative`` holds the running failure count at each look,
shape (campaigns, looks); ``sizes`` holds the cumulative number of attempts at each
look. Every rule returns ``(claim, attempts_used)`` per campaign: whether a safe
claim was made, and how many attempts had been run when the campaign stopped.

The error rate that matters is the false safe claim: claiming "below the limit" when
the true rate is at or above it. Its nominal one-sided level is alpha = 0.025.
"""

from __future__ import annotations

import math

import numpy as np

from .intervals import clopper_pearson_upper

__all__ = [
    "look_schedule",
    "simulate_cumulative",
    "critical_counts",
    "naive_peeking",
    "bonferroni_peeking",
    "sprt_boundaries",
    "sprt",
    "fixed_size",
    "RULES",
]


def look_schedule(max_attempts: int = 3000, step: int = 100) -> np.ndarray:
    """Cumulative sizes at which the tally is checked: step, 2*step, ..., max."""
    sizes = np.arange(step, max_attempts + 1, step, dtype=np.int64)
    if sizes.size == 0 or sizes[-1] != max_attempts:
        sizes = np.append(sizes, max_attempts)
    return sizes


def simulate_cumulative(rng: np.random.Generator, reps: int, p: float, sizes) -> np.ndarray:
    """Running failure counts at each look for ``reps`` independent campaigns."""
    sizes = np.asarray(sizes, dtype=np.int64)
    increments = np.diff(sizes, prepend=0)
    counts = rng.binomial(increments[None, :], p, size=(reps, sizes.size))
    return np.cumsum(counts, axis=1)


def critical_counts(sizes, limit: float, level: float) -> np.ndarray:
    """For each look, the largest failure count whose one-sided Clopper-Pearson upper
    bound at ``level`` is strictly below ``limit``; -1 if even zero failures is not
    enough at that size."""
    sizes = np.asarray(sizes, dtype=np.int64)
    critical = np.full(sizes.shape, -1, dtype=np.int64)
    for i, n in enumerate(sizes):
        k = 0
        while k <= n and clopper_pearson_upper(k, int(n), level) < limit:
            critical[i] = k
            k += 1
    return critical


def _first_stop(stop: np.ndarray, sizes: np.ndarray):
    """Index logic shared by the rules: where each campaign first meets ``stop``."""
    any_stop = stop.any(axis=1)
    first = np.where(any_stop, stop.argmax(axis=1), sizes.size - 1)
    return any_stop, first


def _claim_at_looks(cumulative, sizes, limit, level):
    cumulative = np.asarray(cumulative)
    sizes = np.asarray(sizes, dtype=np.int64)
    safe = cumulative <= critical_counts(sizes, limit, level)[None, :]
    claim, first = _first_stop(safe, sizes)
    return claim, sizes[first]


def naive_peeking(cumulative, sizes, limit: float, alpha: float = 0.025):
    """Stop at the first look where the one-sided (1 - alpha) Clopper-Pearson upper
    bound is below the limit, and claim safe. No correction for the repeated looks.
    A campaign that never gets there runs to the last look and makes no claim."""
    return _claim_at_looks(cumulative, sizes, limit, 1.0 - alpha)


def bonferroni_peeking(cumulative, sizes, limit: float, alpha: float = 0.025):
    """The same rule with alpha divided by the number of looks: each look uses the
    one-sided (1 - alpha / looks) Clopper-Pearson upper bound."""
    looks = np.asarray(sizes).size
    return _claim_at_looks(cumulative, sizes, limit, 1.0 - alpha / looks)


def sprt_boundaries(alpha: float = 0.025, beta: float = 0.2) -> tuple[float, float]:
    """Wald's boundaries for the log likelihood ratio log L(p1) / L(p0).

    Returns ``(lower, upper)`` with upper = log((1 - beta) / alpha) (cross it and
    claim safe) and lower = log(beta / (1 - alpha)) (cross it and stop without a
    claim)."""
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def sprt(cumulative, sizes, limit: float, p1: float | None = None, alpha: float = 0.025, beta: float = 0.2):
    """Sequential probability ratio test of H0: p = p0 = limit against
    H1: p = p1 (default limit / 2), evaluated at each look only.

    The statistic after n attempts with k failures is

        llr = k * log(p1 / p0) + (n - k) * log((1 - p1) / (1 - p0)).

    At the first look where llr >= log((1 - beta) / alpha) the campaign stops and
    claims safe. At the first look where llr <= log(beta / (1 - alpha)) it stops with
    no claim. If neither boundary is crossed by the last look the test is truncated
    there with no safe claim. alpha is the intended false-safe-claim rate at
    p = limit and beta the intended miss rate at p = p1.
    """
    cumulative = np.asarray(cumulative, dtype=float)
    sizes = np.asarray(sizes, dtype=np.int64)
    p0 = float(limit)
    p1 = p0 / 2.0 if p1 is None else float(p1)
    lower, upper = sprt_boundaries(alpha, beta)
    llr = cumulative * math.log(p1 / p0) + (sizes[None, :] - cumulative) * math.log((1.0 - p1) / (1.0 - p0))
    crossed_upper = llr >= upper
    crossed_lower = llr <= lower
    stopped, first = _first_stop(crossed_upper | crossed_lower, sizes)
    rows = np.arange(cumulative.shape[0])
    claim = stopped & crossed_upper[rows, first]
    return claim, sizes[first]


def fixed_size(cumulative, sizes, limit: float, alpha: float = 0.025):
    """One test at the last look: claim safe if the one-sided (1 - alpha)
    Clopper-Pearson upper bound at the full size is below the limit."""
    cumulative = np.asarray(cumulative)
    sizes = np.asarray(sizes, dtype=np.int64)
    n = int(sizes[-1])
    claim = clopper_pearson_upper(cumulative[:, -1], n, 1.0 - alpha) < limit
    return claim, np.full(cumulative.shape[0], n, dtype=np.int64)


RULES = {
    "naive_peeking": naive_peeking,
    "bonferroni": bonferroni_peeking,
    "sprt": sprt,
    "fixed_size": fixed_size,
}
