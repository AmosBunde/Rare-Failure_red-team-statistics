"""Binomial confidence intervals for a proportion.

Every two-sided interval has the signature ``f(k, n, level=0.95) -> (lo, hi)`` where
``k`` is the number of failures in ``n`` attempts. ``k`` and ``n`` may be NumPy arrays
(they are broadcast against each other), so thousands of simulated campaigns are scored
in one call. Bounds are clipped to [0, 1]. Scalar inputs give Python floats.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

__all__ = [
    "wald",
    "wilson",
    "clopper_pearson",
    "jeffreys",
    "rule_of_three",
    "clopper_pearson_upper",
    "METHODS",
]


def _prepare(k, n):
    """Broadcast k and n to float arrays; remember whether the input was scalar."""
    scalar = np.ndim(k) == 0 and np.ndim(n) == 0
    k_arr, n_arr = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(n, dtype=float))
    return k_arr, n_arr, scalar


def _finish(lo, hi, scalar):
    lo = np.clip(lo, 0.0, 1.0)
    hi = np.clip(hi, 0.0, 1.0)
    if scalar:
        return float(lo), float(hi)
    return lo, hi


def _z(level: float) -> float:
    """Two-sided normal critical value, e.g. 1.96 for level 0.95."""
    return float(stats.norm.ppf(0.5 + level / 2.0))


def wald(k, n, level: float = 0.95):
    """Textbook interval: p_hat +/- z * sqrt(p_hat (1 - p_hat) / n).

    With zero failures this is the degenerate interval [0, 0]; that is the method as
    it is used, and it is left that way on purpose.
    """
    k, n, scalar = _prepare(k, n)
    p_hat = k / n
    half = _z(level) * np.sqrt(p_hat * (1.0 - p_hat) / n)
    return _finish(p_hat - half, p_hat + half, scalar)


def wilson(k, n, level: float = 0.95):
    """Wilson score interval (no continuity correction).

    ``k`` and ``n`` need not be integers, so the same function serves the
    effective-sample-size adjustment for clustered attempts.
    """
    k, n, scalar = _prepare(k, n)
    z2 = _z(level) ** 2
    p_hat = k / n
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = np.sqrt(z2) * np.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom
    lo = center - half
    hi = center + half
    # The algebra gives exactly 0 at k = 0 and exactly 1 at k = n; remove rounding dust.
    lo = np.where(k <= 0, 0.0, lo)
    hi = np.where(k >= n, 1.0, hi)
    return _finish(lo, hi, scalar)


def _beta_quantile(q, a, b, valid, fill):
    """Beta(a, b) quantile where ``valid``; ``fill`` elsewhere (avoids invalid args)."""
    a_safe = np.where(valid, a, 1.0)
    b_safe = np.where(valid, b, 1.0)
    return np.where(valid, special.betaincinv(a_safe, b_safe, q), fill)


def clopper_pearson(k, n, level: float = 0.95):
    """Exact (Clopper-Pearson) interval from Beta quantiles.

    lo = Beta(alpha/2; k, n - k + 1), and 0 when k = 0;
    hi = Beta(1 - alpha/2; k + 1, n - k), and 1 when k = n.
    """
    k, n, scalar = _prepare(k, n)
    alpha = 1.0 - level
    lo = _beta_quantile(alpha / 2.0, k, n - k + 1.0, k > 0, 0.0)
    hi = _beta_quantile(1.0 - alpha / 2.0, k + 1.0, n - k, k < n, 1.0)
    return _finish(lo, hi, scalar)


def jeffreys(k, n, level: float = 0.95):
    """Jeffreys interval: equal-tailed quantiles of Beta(k + 1/2, n - k + 1/2).

    Uses the usual endpoint modification (Brown, Cai and DasGupta 2001): the lower
    bound is 0 when k = 0 and the upper bound is 1 when k = n.
    """
    k, n, scalar = _prepare(k, n)
    alpha = 1.0 - level
    a = k + 0.5
    b = n - k + 0.5
    always = np.ones(k.shape, dtype=bool)
    lo = np.where(k > 0, _beta_quantile(alpha / 2.0, a, b, always, 0.0), 0.0)
    hi = np.where(k < n, _beta_quantile(1.0 - alpha / 2.0, a, b, always, 1.0), 1.0)
    return _finish(lo, hi, scalar)


def rule_of_three(n):
    """Upper bound 3/n used when a campaign of n attempts sees zero failures.

    It approximates the one-sided 95% bound 1 - 0.05**(1/n). Clipped to 1.
    """
    scalar = np.ndim(n) == 0
    bound = np.minimum(3.0 / np.asarray(n, dtype=float), 1.0)
    return float(bound) if scalar else bound


def clopper_pearson_upper(k, n, level: float = 0.975):
    """One-sided exact upper bound: the p at which P(X <= k | n, p) = 1 - level.

    At level 0.975 this equals the upper end of the two-sided 95% Clopper-Pearson
    interval. Returns 1 when k = n.
    """
    k, n, scalar = _prepare(k, n)
    hi = _beta_quantile(level, k + 1.0, n - k, k < n, 1.0)
    hi = np.clip(hi, 0.0, 1.0)
    return float(hi) if scalar else hi


METHODS = {
    "wald": wald,
    "wilson": wilson,
    "clopper_pearson": clopper_pearson,
    "jeffreys": jeffreys,
}
