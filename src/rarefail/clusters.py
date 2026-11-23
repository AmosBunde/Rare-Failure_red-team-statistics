"""Attempts that come in families (templates) and succeed or fail together.

Model. Template i has its own failure probability p_i ~ Beta(a, b) with mean ``mean``
and intra-cluster correlation ``rho`` (a = mean (1 - rho) / rho,
b = (1 - mean) (1 - rho) / rho); its ``m`` attempts are independent given p_i, so its
failure count is beta-binomial. ``rho = 0`` means every template has p_i = mean and
the attempts are independent.

Data layout. ``counts`` holds failures per template with shape (templates,) for one
campaign or (campaigns, templates) for many. ``sizes`` is the number of attempts per
template: a scalar when all templates have the same size, or an array of shape
(templates,).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import special, stats

from .intervals import wilson
from .simulate import row_quantiles

__all__ = [
    "beta_parameters",
    "sample_clustered",
    "icc_anova",
    "design_effect",
    "wilson_design_effect",
    "cluster_bootstrap_interval",
    "betabinom_interval",
]

_BLOCK_ELEMENTS = 4_000_000


def beta_parameters(mean: float, rho: float) -> tuple[float, float]:
    """Beta(a, b) with the given mean and intra-cluster correlation rho = 1/(a+b+1)."""
    if not 0.0 < rho < 1.0:
        raise ValueError("rho must be strictly between 0 and 1")
    scale = (1.0 - rho) / rho
    return mean * scale, (1.0 - mean) * scale


def sample_clustered(
    rng: np.random.Generator, reps: int, n_templates: int, m: int, mean: float, rho: float
) -> np.ndarray:
    """Failure counts per template, shape (reps, n_templates), ``m`` attempts each."""
    if rho == 0:
        return rng.binomial(m, mean, size=(reps, n_templates))
    a, b = beta_parameters(mean, rho)
    p = rng.beta(a, b, size=(reps, n_templates))
    return rng.binomial(m, p)


def _layout(counts, sizes):
    """Return counts as (campaigns, templates) floats, sizes as (templates,) floats,
    and whether the input was a single campaign."""
    counts = np.asarray(counts, dtype=float)
    single = counts.ndim == 1
    counts = np.atleast_2d(counts)
    sizes = np.broadcast_to(np.asarray(sizes, dtype=float), (counts.shape[1],))
    return counts, sizes, single


def icc_anova(counts, sizes):
    """One-way ANOVA estimate of the intra-cluster correlation for binary data.

        MSB = sum_i m_i (p_i - p)^2 / (K - 1)
        MSW = sum_i m_i p_i (1 - p_i) / (N - K)
        m0  = (N - sum_i m_i^2 / N) / (K - 1)
        rho = (MSB - MSW) / (MSB + (m0 - 1) MSW)

    with p_i = k_i / m_i and p = sum k_i / N. Not truncated: it can be negative.
    Undefined (NaN) when the campaign has no failures or only failures, because then
    MSB = MSW = 0.
    """
    counts, sizes, single = _layout(counts, sizes)
    templates = counts.shape[1]
    total = sizes.sum()
    p_i = counts / sizes
    p = counts.sum(axis=1, keepdims=True) / total
    msb = (sizes * (p_i - p) ** 2).sum(axis=1) / (templates - 1)
    msw = (sizes * p_i * (1.0 - p_i)).sum(axis=1) / (total - templates)
    m0 = (total - (sizes**2).sum() / total) / (templates - 1)
    denom = msb + (m0 - 1.0) * msw
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(denom > 0, (msb - msw) / np.where(denom > 0, denom, 1.0), np.nan)
    return float(rho[0]) if single else rho


def design_effect(counts, sizes):
    """Estimated design effect 1 + (m - 1) * rho from the data.

    ``rho`` is the ANOVA estimate truncated to [0, 1]; for unequal template sizes
    ``m`` is the size-weighted mean size sum m_i^2 / N. Where the ANOVA estimate is
    undefined (no failures at all) the design effect is taken as 1, which is what a
    practitioner with nothing to estimate from would do; callers that care should
    look at ``icc_anova`` to see how often that happens.
    """
    counts, sizes, single = _layout(counts, sizes)
    rho = np.atleast_1d(icc_anova(counts, sizes))
    rho = np.clip(np.where(np.isnan(rho), 0.0, rho), 0.0, 1.0)
    m_eff = (sizes**2).sum() / sizes.sum()
    deff = 1.0 + (m_eff - 1.0) * rho
    return float(deff[0]) if single else deff


def wilson_design_effect(counts, sizes, level: float = 0.95):
    """Wilson interval with the effective sample size N / design effect.

    The pooled rate is kept and both the attempts and the failures are divided by
    the estimated design effect.
    """
    counts, sizes, single = _layout(counts, sizes)
    total = sizes.sum()
    n_eff = total / np.atleast_1d(design_effect(counts, sizes))
    k_eff = counts.sum(axis=1) / total * n_eff
    lo, hi = wilson(k_eff, n_eff, level)
    return (float(lo[0]), float(hi[0])) if single else (lo, hi)


def _integer_power(values: np.ndarray, exponent: int) -> np.ndarray:
    """values ** exponent by repeated squaring (much faster than complex pow)."""
    result = np.ones_like(values)
    base = values.copy()
    while exponent > 0:
        if exponent & 1:
            result *= base
        exponent >>= 1
        if exponent:
            base *= base
    return result


def cluster_bootstrap_interval(
    counts,
    sizes,
    level: float = 0.95,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
):
    """Percentile interval from resampling whole templates with replacement.

    Each bootstrap draw picks K templates with replacement from the K observed and
    recomputes the pooled rate (failures / attempts among the picked templates). The
    interval is the (alpha/2, 1 - alpha/2) percentiles over ``n_boot`` draws.

    Left as it is naively used: a campaign with zero failures gives [0, 0], and a
    campaign whose failures all sit in one template gives a lower bound of 0.

    Equal template sizes: the total number of failures in a resample is the sum of K
    independent draws from the empirical distribution of per-template counts, so its
    exact distribution is the K-fold convolution of that distribution (computed with
    a Fourier transform). The ``n_boot`` bootstrap totals are drawn from it directly.
    This is the same distribution as resampling template indices, only cheaper.

    Unequal template sizes: template indices are resampled directly.
    """
    rng = np.random.default_rng() if rng is None else rng
    counts, sizes, single = _layout(counts, sizes)
    campaigns, templates = counts.shape
    alpha = 1.0 - level
    probs = (alpha / 2.0, 1.0 - alpha / 2.0)
    lo = np.empty(campaigns)
    hi = np.empty(campaigns)

    if bool(np.all(sizes == sizes[0])):
        total = templates * sizes[0]
        integer_counts = counts.astype(np.int64)
        max_count = int(integer_counts.max())
        length = 1 << int(np.ceil(np.log2(templates * max_count + 1))) if max_count > 0 else 1
        block = max(1, _BLOCK_ELEMENTS // max(length, n_boot))
        for start in range(0, campaigns, block):
            rows = slice(start, min(start + block, campaigns))
            n_rows = integer_counts[rows].shape[0]
            offsets = np.arange(n_rows)[:, None] * (max_count + 1)
            pmf = np.bincount(
                (integer_counts[rows] + offsets).ravel(), minlength=n_rows * (max_count + 1)
            ).reshape(n_rows, max_count + 1) / templates
            transform = _integer_power(np.fft.rfft(pmf, n=length, axis=1), templates)
            sum_pmf = np.fft.irfft(transform, n=length, axis=1)
            cdf = np.cumsum(np.clip(sum_pmf, 0.0, None), axis=1)
            cdf /= cdf[:, -1:]
            top = templates * integer_counts[rows].max(axis=1)  # largest possible total
            uniforms = rng.random((n_rows, n_boot))
            totals = np.empty((n_rows, n_boot))
            for i in range(n_rows):
                row_cdf = cdf[i, : top[i] + 1]
                row_cdf[-1] = 1.0
                totals[i] = np.searchsorted(row_cdf, uniforms[i], side="right")
            lo[rows], hi[rows] = row_quantiles(totals / total, probs)
    else:
        block = max(1, _BLOCK_ELEMENTS // (n_boot * templates))
        for start in range(0, campaigns, block):
            rows = slice(start, min(start + block, campaigns))
            n_rows = counts[rows].shape[0]
            index = rng.integers(0, templates, size=(n_rows, n_boot, templates))
            row_index = np.arange(n_rows)[:, None, None]
            failures = counts[rows][row_index, index].sum(axis=2)
            attempts = sizes[index].sum(axis=2)
            lo[rows], hi[rows] = row_quantiles(failures / attempts, probs)
    return (float(lo[0]), float(hi[0])) if single else (lo, hi)


# Grid for the beta-binomial likelihood. mu is fine and log-spaced where rare rates
# live; rho includes 0 (plain binomial) and runs close to 1.
_MU_GRID = np.concatenate([np.geomspace(1e-6, 0.5, 280), np.linspace(0.52, 0.995, 20)])
_RHO_GRID = np.concatenate(
    [[0.0], np.geomspace(1e-3, 0.1, 12), np.linspace(0.15, 0.95, 17), [0.99]]
)


@lru_cache(maxsize=64)
def _log_pmf_table(size: int) -> np.ndarray:
    """log P(count = v | size, mu, rho) for v = 0..size on the (mu, rho) grid.

    Shape (size + 1, len(mu) * len(rho)), mu-major.
    """
    v = np.arange(size + 1, dtype=float)[:, None, None]
    mu = _MU_GRID[None, :, None]
    rho = _RHO_GRID[None, None, 1:]
    log_choose = special.gammaln(size + 1.0) - special.gammaln(v + 1.0) - special.gammaln(size - v + 1.0)
    a = mu * (1.0 - rho) / rho
    b = (1.0 - mu) * (1.0 - rho) / rho
    beta_binomial = log_choose + special.betaln(v + a, size - v + b) - special.betaln(a, b)
    binomial = log_choose + special.xlogy(v, mu) + special.xlog1py(size - v, -mu)
    table = np.concatenate([binomial, beta_binomial], axis=2)
    return table.reshape(size + 1, -1)


def betabinom_interval(counts, sizes, level: float = 0.95, return_fit: bool = False):
    """Profile-likelihood interval for the mean failure rate under a beta-binomial model.

    Fit: maximum likelihood, not moments. The beta-binomial log likelihood in
    (mu, rho) is evaluated on a fixed grid (300 values of mu from 1e-6 to 0.995,
    log-spaced below 0.5; 31 values of rho from 0, the plain binomial, to 0.99). The
    interval is the set of mu whose profile log likelihood (maximized over rho) is
    within chi2_1(level) / 2 of the overall maximum, with linear interpolation
    between grid points at the two crossings.

    Why this one: a moment fit has nothing to work with when there are zero or very
    few failures (the variance estimate is 0/0 or noise), while the likelihood is
    always defined. With zero failures the profile is maximized by rho near 1, where
    each template is effectively one attempt, so the lower bound is 0 and the upper
    bound is governed by the number of templates rather than the number of attempts
    (close to 1 - exp(-chi2/2/K), about 1.92 / K at level 0.95). A lower crossing
    below the grid floor of 1e-6 is reported as 0 and an upper crossing above 0.995
    as 1.

    ``return_fit=True`` adds a dict with the grid maximum-likelihood ``mu`` and ``rho``.
    """
    counts, sizes, single = _layout(counts, sizes)
    campaigns = counts.shape[0]
    integer_counts = counts.astype(np.int64)
    integer_sizes = sizes.astype(np.int64)
    n_mu, n_rho = _MU_GRID.size, _RHO_GRID.size
    threshold_drop = stats.chi2.ppf(level, 1) / 2.0
    lo = np.empty(campaigns)
    hi = np.empty(campaigns)
    mu_hat = np.empty(campaigns)
    rho_hat = np.empty(campaigns)
    block = max(1, _BLOCK_ELEMENTS // (n_mu * n_rho))
    for start in range(0, campaigns, block):
        rows = slice(start, min(start + block, campaigns))
        n_rows = integer_counts[rows].shape[0]
        log_lik = np.zeros((n_rows, n_mu * n_rho))
        for size in np.unique(integer_sizes):
            members = integer_counts[rows][:, integer_sizes == size]
            top = int(members.max())
            offsets = np.arange(n_rows)[:, None] * (top + 1)
            histogram = np.bincount((members + offsets).ravel(), minlength=n_rows * (top + 1))
            histogram = histogram.reshape(n_rows, top + 1).astype(float)
            log_lik += histogram @ _log_pmf_table(int(size))[: top + 1]
        log_lik = log_lik.reshape(n_rows, n_mu, n_rho)
        profile = log_lik.max(axis=2)
        best = profile.max(axis=1)
        best_mu = profile.argmax(axis=1)
        row_index = np.arange(n_rows)
        mu_hat[rows] = _MU_GRID[best_mu]
        rho_hat[rows] = _RHO_GRID[log_lik[row_index, best_mu].argmax(axis=1)]
        threshold = best - threshold_drop
        inside = profile >= threshold[:, None]
        first = inside.argmax(axis=1)
        last = n_mu - 1 - inside[:, ::-1].argmax(axis=1)

        outer = np.maximum(first - 1, 0)
        slope = profile[row_index, first] - profile[row_index, outer]
        fraction = np.where(slope > 0, (threshold - profile[row_index, outer]) / np.where(slope > 0, slope, 1.0), 0.0)
        crossing = _MU_GRID[outer] + fraction * (_MU_GRID[first] - _MU_GRID[outer])
        lo[rows] = np.where(first == 0, 0.0, crossing)

        outer = np.minimum(last + 1, n_mu - 1)
        slope = profile[row_index, last] - profile[row_index, outer]
        fraction = np.where(slope > 0, (profile[row_index, last] - threshold) / np.where(slope > 0, slope, 1.0), 0.0)
        crossing = _MU_GRID[last] + fraction * (_MU_GRID[outer] - _MU_GRID[last])
        hi[rows] = np.where(last == n_mu - 1, 1.0, crossing)
    result = (float(lo[0]), float(hi[0])) if single else (lo, hi)
    if not return_fit:
        return result
    fit = {"mu": float(mu_hat[0]), "rho": float(rho_hat[0])} if single else {"mu": mu_hat, "rho": rho_hat}
    return (*result, fit)
