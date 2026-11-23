import warnings

import numpy as np
import pytest

from rarefail import grader
from rarefail.intervals import wilson
from rarefail.simulate import row_quantiles


def test_flag_probability_and_inverse():
    q = grader.flag_probability(0.005, 0.9, 0.02)
    assert q == pytest.approx(0.005 * 0.9 + 0.995 * 0.02)
    assert grader.rogan_gladen(q, 0.9, 0.02) == pytest.approx(0.005)
    p = np.array([0.0, 0.001, 0.3, 1.0])
    assert np.allclose(grader.rogan_gladen(grader.flag_probability(p, 0.7, 0.05), 0.7, 0.05), p)


def test_rogan_gladen_clipping_and_undefined():
    assert grader.rogan_gladen(0.01, 0.9, 0.02) == 0.0  # fewer flags than false positives alone
    assert grader.rogan_gladen(0.95, 0.9, 0.02) == 1.0
    assert np.isnan(grader.rogan_gladen(0.1, 0.3, 0.3))
    assert np.isnan(grader.rogan_gladen(0.1, 0.2, 0.3))
    out = grader.rogan_gladen(np.array([0.01, 0.1]), np.array([0.9, 0.2]), np.array([0.02, 0.3]))
    assert out[0] == 0.0 and np.isnan(out[1])


def test_sample_flags_has_the_model_flag_rate():
    rng = np.random.default_rng(1)
    n, p, tpr, fpr = 2000, 0.02, 0.9, 0.05
    flags, failures = grader.sample_flags(rng, n, p, tpr, fpr, size=40000)
    q = grader.flag_probability(p, tpr, fpr)
    se = np.sqrt(q * (1 - q) / n / 40000)
    assert abs(flags.mean() / n - q) < 5 * se
    assert abs(failures.mean() / n - p) < 5 * np.sqrt(p * (1 - p) / n / 40000)
    # Flags are binomial(n, q): check the variance too.
    assert flags.var() == pytest.approx(n * q * (1 - q), rel=0.05)


def test_rogan_gladen_recovers_truth_in_expectation():
    # Away from the clipping boundary the corrected rate is unbiased when the
    # grader's rates are the true ones.
    rng = np.random.default_rng(2)
    n, p, tpr, fpr = 2000, 0.05, 0.9, 0.02
    flags, _ = grader.sample_flags(rng, n, p, tpr, fpr, size=100000)
    corrected = grader.rogan_gladen(flags / n, tpr, fpr)
    se = corrected.std() / np.sqrt(corrected.size)
    assert abs(corrected.mean() - p) < 4 * se
    # The naive rate is far off by comparison.
    assert abs(flags.mean() / n - p) > 100 * se


def test_known_rates_interval_is_transformed_wilson():
    x, n, tpr, fpr = 60, 2000, 0.9, 0.02
    q_lo, q_hi = wilson(x, n)
    lo, hi = grader.known_rates_interval(x, n, tpr, fpr)
    assert lo == pytest.approx((q_lo - fpr) / (tpr - fpr))
    assert hi == pytest.approx((q_hi - fpr) / (tpr - fpr))
    # Clipped at zero when the flag rate is at the false-positive rate.
    lo, hi = grader.known_rates_interval(40, 2000, 0.9, 0.02)
    assert lo == 0.0 and hi > 0.0
    lo, hi = grader.known_rates_interval(np.array([40, 60]), 2000, 0.9, 0.02)
    assert lo.shape == (2,)


def test_bootstrap_interval_shapes_and_degenerate_cases():
    rng = np.random.default_rng(3)
    lo, hi = grader.bootstrap_interval(60, 2000, 88, 100, 12, 500, n_boot=2000, rng=rng)
    assert isinstance(lo, float) and 0.0 <= lo < hi <= 1.0
    # Wider than the interval that ignores calibration uncertainty.
    known = grader.known_rates_interval(60, 2000, 0.88, 12 / 500)
    assert hi - lo > known[1] - known[0]
    # Zero flags: every resample has zero flags, so the interval collapses.
    assert grader.bootstrap_interval(0, 2000, 88, 100, 12, 500, n_boot=500, rng=rng) == (0.0, 0.0)
    # Zero calibration false positives: no uncertainty about FPR is carried, the
    # interval is about as wide as the one with the true-positive rate resampled only.
    lo0, hi0 = grader.bootstrap_interval(60, 2000, 88, 100, 0, 500, n_boot=4000, rng=rng)
    assert hi0 - lo0 < hi - lo
    x = np.array([30, 60, 90])
    lo, hi, info = grader.bootstrap_interval(
        x, 2000, np.array([85, 88, 91]), 100, np.array([10, 12, 9]), 500, n_boot=500, rng=rng, return_diagnostics=True
    )
    assert lo.shape == hi.shape == (3,) and np.all(lo <= hi)
    assert np.all(info["undefined_draw_fraction"] == 0.0)


def test_bootstrap_undefined_draws_are_counted():
    # A grader barely better than chance in a tiny calibration set: many resamples
    # have tpr* <= fpr* and no defined estimate.
    rng = np.random.default_rng(4)
    lo, hi, info = grader.bootstrap_interval(
        20, 100, 6, 10, 5, 10, n_boot=4000, rng=rng, return_diagnostics=True
    )
    assert 0.2 < info["undefined_draw_fraction"] < 0.8
    assert 0.0 <= lo <= hi <= 1.0


def test_bootstrap_is_reproducible():
    args = (np.array([40, 55, 70]), 2000, np.array([90, 85, 88]), 100, np.array([10, 9, 14]), 500)
    a = grader.bootstrap_interval(*args, n_boot=300, rng=np.random.default_rng(7))
    b = grader.bootstrap_interval(*args, n_boot=300, rng=np.random.default_rng(7))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def _simulate(rng, reps, n, p, tpr, fpr, n_pos, n_neg):
    flags, _ = grader.sample_flags(rng, n, p, tpr, fpr, size=reps)
    tp, fp = grader.sample_calibration(rng, n_pos, n_neg, tpr, fpr, size=reps)
    return flags, tp, fp


def test_intervals_with_calibration_uncertainty_cover():
    # A comfortable regime (5% rate, well above the false-positive rate): both intervals should be
    # close to nominal, and the known-rates interval should be no better.
    rng = np.random.default_rng(5)
    reps, n, p, tpr, fpr, n_pos, n_neg = 3000, 2000, 0.05, 0.9, 0.02, 100, 500
    flags, tp, fp = _simulate(rng, reps, n, p, tpr, fpr, n_pos, n_neg)
    lo, hi = grader.bootstrap_interval(flags, n, tp, n_pos, fp, n_neg, n_boot=500, rng=rng)
    boot = np.mean((lo <= p) & (p <= hi))
    lo, hi = grader.bayes_interval(flags, n, tp, n_pos, fp, n_neg, n_draws=500, rng=rng)
    bayes = np.mean((lo <= p) & (p <= hi))
    lo, hi = grader.known_rates_interval(flags, n, tp / n_pos, fp / n_neg)
    known = np.mean((lo <= p) & (p <= hi))
    assert 0.92 <= boot <= 0.98
    assert 0.92 <= bayes <= 0.98
    assert known < boot


def test_bayes_interval_options_and_diagnostics():
    rng = np.random.default_rng(6)
    lo, hi, info = grader.bayes_interval(60, 2000, 88, 100, 12, 500, n_draws=4000, rng=rng, return_diagnostics=True)
    assert 0.0 <= lo < info["posterior_median"] < hi <= 1.0
    assert 0.0 < info["accepted_fraction"] <= 1.0
    # Zero flags: unlike the bootstrap, the posterior still has width.
    lo, hi = grader.bayes_interval(0, 2000, 88, 100, 0, 500, n_draws=4000, rng=rng)
    assert 0.0 <= lo < hi < 0.01
    lo_j, hi_j = grader.bayes_interval(60, 2000, 88, 100, 12, 500, n_draws=4000, prior="jeffreys", rng=rng)
    assert 0.0 <= lo_j < hi_j <= 1.0
    with pytest.raises(ValueError):
        grader.bayes_interval(60, 2000, 88, 100, 12, 500, prior="flat")


def test_bayes_posterior_matches_direct_grid_calculation():
    # Check the rejection sampler against numerical integration of the posterior it
    # claims to sample: Beta posteriors on tpr, fpr and q restricted to fpr <= q <= tpr.
    from scipy import stats

    x, n, tp, n_pos, fp, n_neg = 30, 1000, 45, 50, 4, 200
    rng = np.random.default_rng(8)
    lo, hi = grader.bayes_interval(x, n, tp, n_pos, fp, n_neg, n_draws=400000, rng=rng)
    # Deterministic reference: every combination of the quantile midpoints of the
    # three Beta posteriors, keeping those with fpr <= q <= tpr.
    grid = (np.arange(150) + 0.5) / 150
    t = stats.beta.ppf(grid, tp + 1, n_pos - tp + 1)[:, None, None]
    f = stats.beta.ppf(grid, fp + 1, n_neg - fp + 1)[None, :, None]
    q = stats.beta.ppf(grid, x + 1, n - x + 1)[None, None, :]
    keep = (f <= q) & (q <= t)
    p = ((q - f) / (t - f))[keep]
    reference = np.quantile(p, [0.025, 0.975])
    assert lo == pytest.approx(reference[0], abs=0.002)
    assert hi == pytest.approx(reference[1], abs=0.002)


def test_row_quantiles_matches_nanquantile():
    rng = np.random.default_rng(9)
    draws = rng.normal(size=(50, 201))
    draws[rng.random(draws.shape) < 0.3] = np.nan
    draws[7] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the all-NaN row
        expected = np.nanquantile(draws, [0.025, 0.5, 0.975], axis=1)
    got = row_quantiles(draws.copy(), (0.025, 0.5, 0.975))
    assert np.all(np.isnan(got[:, 7]))
    assert np.allclose(np.delete(got, 7, axis=1), np.delete(expected, 7, axis=1))
