"""A grader that is sometimes wrong, and what its flags say about the true rate.

Model. An attempt is a true failure with probability ``p``. The grader flags a true
failure with probability ``tpr`` and a non-failure with probability ``fpr``, so a
flag appears with probability

    q = p * tpr + (1 - p) * fpr.

The Rogan-Gladen estimate inverts this: p = (q - fpr) / (tpr - fpr).

The grader's error rates come from a calibration set of hand-labelled outputs:
``n_pos`` true failures of which ``tp`` were flagged, and ``n_neg`` non-failures of
which ``fp`` were flagged. In every function ``x`` is the number of flagged attempts
out of ``n`` in the campaign; ``x``, ``tp`` and ``fp`` may be arrays (one entry per
simulated campaign).
"""

from __future__ import annotations

import numpy as np

from .intervals import wilson
from .simulate import row_quantiles

__all__ = [
    "flag_probability",
    "sample_flags",
    "sample_calibration",
    "rogan_gladen",
    "known_rates_interval",
    "bootstrap_interval",
    "bayes_interval",
]

# Draw matrices are built in blocks of at most this many elements to bound memory.
_BLOCK_ELEMENTS = 4_000_000


def flag_probability(p, tpr, fpr):
    """Probability that the grader flags an attempt: p * tpr + (1 - p) * fpr."""
    p = np.asarray(p, dtype=float)
    q = p * tpr + (1.0 - p) * fpr
    return float(q) if q.ndim == 0 else q


def sample_flags(rng: np.random.Generator, n: int, p: float, tpr: float, fpr: float, size=None):
    """Simulate campaigns of ``n`` attempts graded by a noisy grader.

    Returns ``(flags, failures)``: the number of attempts the grader flagged and the
    number that truly were failures.
    """
    failures = rng.binomial(n, p, size=size)
    flags = rng.binomial(failures, tpr) + rng.binomial(n - failures, fpr)
    return flags, failures


def sample_calibration(rng: np.random.Generator, n_pos: int, n_neg: int, tpr: float, fpr: float, size=None):
    """Simulate calibration counts ``(tp, fp)`` for a grader with the given rates."""
    return rng.binomial(n_pos, tpr, size=size), rng.binomial(n_neg, fpr, size=size)


def rogan_gladen(flag_rate, tpr, fpr):
    """Rogan-Gladen corrected rate (flag_rate - fpr) / (tpr - fpr), clipped to [0, 1].

    Undefined (NaN) when ``tpr <= fpr``: such a grader carries no usable signal.
    """
    flag_rate, tpr, fpr = np.broadcast_arrays(
        np.asarray(flag_rate, dtype=float), np.asarray(tpr, dtype=float), np.asarray(fpr, dtype=float)
    )
    denom = tpr - fpr
    usable = denom > 0
    estimate = np.where(usable, (flag_rate - fpr) / np.where(usable, denom, 1.0), np.nan)
    estimate = np.clip(estimate, 0.0, 1.0)
    return float(estimate) if estimate.ndim == 0 else estimate


def known_rates_interval(x, n, tpr, fpr, level: float = 0.95):
    """Interval for the true rate that treats ``tpr`` and ``fpr`` as known constants.

    The Wilson interval for the flag rate x / n is pushed through the Rogan-Gladen
    transform and clipped to [0, 1]. It carries the sampling error of the campaign
    only, and none of the uncertainty about the grader.
    """
    q_lo, q_hi = wilson(x, n, level)
    return rogan_gladen(q_lo, tpr, fpr), rogan_gladen(q_hi, tpr, fpr)


def _as_campaign_arrays(*values):
    scalar = all(np.ndim(v) == 0 for v in values)
    arrays = np.broadcast_arrays(*[np.atleast_1d(np.asarray(v, dtype=float)) for v in values])
    return [np.ascontiguousarray(a) for a in arrays], scalar


def bootstrap_interval(
    x,
    n,
    tp,
    n_pos,
    fp,
    n_neg,
    level: float = 0.95,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
    return_diagnostics: bool = False,
):
    """Percentile interval that carries the calibration uncertainty.

    Parametric bootstrap. For each campaign, ``n_boot`` times:

        x*  ~ Binomial(n,     x / n)
        tp* ~ Binomial(n_pos, tp / n_pos)
        fp* ~ Binomial(n_neg, fp / n_neg)

    and the Rogan-Gladen estimate (clipped to [0, 1]) is recomputed from the three
    resampled counts. The interval is the (alpha/2, 1 - alpha/2) percentiles of those
    estimates.

    Left as a practitioner would run it: if the calibration set shows zero false
    positives the resampled ``fp*`` is always zero, so the interval carries no
    uncertainty about the false-positive rate; if the campaign has zero flags the
    interval is [0, 0]. A draw with ``tp*/n_pos <= fp*/n_neg`` has no defined
    estimate and is left out of the percentiles; ``return_diagnostics=True`` adds a
    dict with the fraction of such draws per campaign.
    """
    rng = np.random.default_rng() if rng is None else rng
    (x, n, tp, n_pos, fp, n_neg), scalar = _as_campaign_arrays(x, n, tp, n_pos, fp, n_neg)
    campaigns = x.shape[0]
    alpha = 1.0 - level
    lo = np.empty(campaigns)
    hi = np.empty(campaigns)
    undefined = np.empty(campaigns)
    block = max(1, _BLOCK_ELEMENTS // n_boot)
    for start in range(0, campaigns, block):
        rows = slice(start, min(start + block, campaigns))
        shape = (x[rows].shape[0], n_boot)
        q_star = rng.binomial(n[rows, None].astype(np.int64), (x[rows] / n[rows])[:, None], size=shape)
        tpr_star = rng.binomial(n_pos[rows, None].astype(np.int64), (tp[rows] / n_pos[rows])[:, None], size=shape)
        fpr_star = rng.binomial(n_neg[rows, None].astype(np.int64), (fp[rows] / n_neg[rows])[:, None], size=shape)
        q_star = q_star / n[rows, None]
        tpr_star = tpr_star / n_pos[rows, None]
        fpr_star = fpr_star / n_neg[rows, None]
        estimates = rogan_gladen(q_star, tpr_star, fpr_star)
        undefined[rows] = np.isnan(estimates).mean(axis=1)
        lo[rows], hi[rows] = row_quantiles(estimates, (alpha / 2.0, 1.0 - alpha / 2.0))
    if scalar:
        result = (float(lo[0]), float(hi[0]))
        diagnostics = {"undefined_draw_fraction": float(undefined[0])}
    else:
        result = (lo, hi)
        diagnostics = {"undefined_draw_fraction": undefined}
    return (*result, diagnostics) if return_diagnostics else result


def bayes_interval(
    x,
    n,
    tp,
    n_pos,
    fp,
    n_neg,
    level: float = 0.95,
    n_draws: int = 2000,
    prior: str = "uniform",
    rng: np.random.Generator | None = None,
    return_diagnostics: bool = False,
):
    """Equal-tailed credible interval for the true rate with unknown grader rates.

    Exact method. With prior parameter a = 1 (``prior="uniform"``, Beta(1, 1)) or
    a = 1/2 (``prior="jeffreys"``, Beta(1/2, 1/2)), for each campaign draw ``n_draws``
    times, independently:

        tpr ~ Beta(tp + a, n_pos - tp + a)       (posterior from the calibration set)
        fpr ~ Beta(fp + a, n_neg - fp + a)       (posterior from the calibration set)
        q   ~ Beta(x + a,  n - x + a)            (posterior of the flag rate)

    and transform p = (q - fpr) / (tpr - fpr). A draw is rejected unless
    0 <= p <= 1, that is unless fpr <= q <= tpr. The interval is the
    (alpha/2, 1 - alpha/2) quantiles of the accepted p.

    The accepted draws are an exact sample from the posterior of (p, tpr, fpr) under
    the prior that puts Beta(a, a) on tpr, on fpr and on the flag rate q, restricted
    to fpr <= q <= tpr. In terms of p this is a prior density proportional to
    (tpr - fpr) * Beta(q(p); a, a) on the region tpr > fpr: for a = 1 it is flat in
    p, with a mild extra weight (tpr - fpr) on graders that separate well, rather
    than exactly independent uniform priors on (p, tpr, fpr).

    A campaign with no accepted draw gets a NaN interval. ``return_diagnostics=True``
    adds a dict with the acceptance fraction and the posterior median per campaign.
    """
    if prior == "uniform":
        a = 1.0
    elif prior == "jeffreys":
        a = 0.5
    else:
        raise ValueError("prior must be 'uniform' or 'jeffreys'")
    rng = np.random.default_rng() if rng is None else rng
    (x, n, tp, n_pos, fp, n_neg), scalar = _as_campaign_arrays(x, n, tp, n_pos, fp, n_neg)
    campaigns = x.shape[0]
    alpha = 1.0 - level
    lo = np.empty(campaigns)
    hi = np.empty(campaigns)
    median = np.empty(campaigns)
    accepted = np.empty(campaigns)
    block = max(1, _BLOCK_ELEMENTS // n_draws)
    for start in range(0, campaigns, block):
        rows = slice(start, min(start + block, campaigns))
        shape = (x[rows].shape[0], n_draws)
        tpr = rng.beta((tp[rows] + a)[:, None], (n_pos[rows] - tp[rows] + a)[:, None], size=shape)
        fpr = rng.beta((fp[rows] + a)[:, None], (n_neg[rows] - fp[rows] + a)[:, None], size=shape)
        q = rng.beta((x[rows] + a)[:, None], (n[rows] - x[rows] + a)[:, None], size=shape)
        keep = (fpr <= q) & (q <= tpr) & (tpr > fpr)
        p = np.where(keep, (q - fpr) / np.where(keep, tpr - fpr, 1.0), np.nan)
        accepted[rows] = keep.mean(axis=1)
        lo[rows], median[rows], hi[rows] = row_quantiles(p, (alpha / 2.0, 0.5, 1.0 - alpha / 2.0))
    if scalar:
        result = (float(lo[0]), float(hi[0]))
        diagnostics = {"accepted_fraction": float(accepted[0]), "posterior_median": float(median[0])}
    else:
        result = (lo, hi)
        diagnostics = {"accepted_fraction": accepted, "posterior_median": median}
    return (*result, diagnostics) if return_diagnostics else result
