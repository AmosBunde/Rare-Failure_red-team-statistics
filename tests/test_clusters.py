import math

import numpy as np
import pytest

from rarefail import clusters
from rarefail.intervals import clopper_pearson, wilson


def test_beta_parameters():
    a, b = clusters.beta_parameters(0.02, 0.2)
    assert a / (a + b) == pytest.approx(0.02)
    assert 1 / (a + b + 1) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        clusters.beta_parameters(0.02, 0.0)


@pytest.mark.parametrize("rho", [0.0, 0.05, 0.2, 0.5])
def test_sampler_has_requested_mean_and_correlation(rho):
    rng = np.random.default_rng(1)
    mean, m, templates, reps = 0.1, 20, 100, 4000
    counts = clusters.sample_clustered(rng, reps, templates, m, mean, rho)
    assert counts.shape == (reps, templates)
    assert counts.min() >= 0 and counts.max() <= m
    flat = counts.ravel().astype(float)
    # Mean: template counts are independent, variance m p (1 - p) (1 + (m - 1) rho).
    variance = m * mean * (1 - mean) * (1 + (m - 1) * rho)
    assert flat.mean() == pytest.approx(m * mean, abs=5 * math.sqrt(variance / flat.size))
    # Intra-cluster correlation from the variance of template counts.
    implied_rho = (flat.var() / (m * mean * (1 - mean)) - 1) / (m - 1)
    assert implied_rho == pytest.approx(rho, abs=0.01)
    # The ANOVA estimator recovers it on a large pooled sample.
    assert clusters.icc_anova(flat[:100000], m) == pytest.approx(rho, abs=0.015)


def test_sampler_rare_rate_mean():
    rng = np.random.default_rng(2)
    counts = clusters.sample_clustered(rng, 20000, 100, 20, 0.02, 0.5)
    rate = counts.sum(axis=1) / 2000
    assert rate.mean() == pytest.approx(0.02, abs=5 * rate.std() / math.sqrt(rate.size))


def test_icc_and_design_effect_edge_cases():
    zeros = np.zeros(50)
    assert np.isnan(clusters.icc_anova(zeros, 20))
    assert clusters.design_effect(zeros, 20) == 1.0
    # Perfectly clustered: templates are all-or-nothing, rho = 1 and deff = m.
    counts = np.array([20, 0, 0, 20, 0, 0, 0, 0, 0, 0])
    assert clusters.icc_anova(counts, 20) == pytest.approx(1.0)
    assert clusters.design_effect(counts, 20) == pytest.approx(20.0)
    # Perfectly even: more regular than binomial, negative rho, truncated to deff 1.
    even = np.full(10, 2)
    assert clusters.icc_anova(even, 20) < 0
    assert clusters.design_effect(even, 20) == 1.0
    # Batch input gives one value per campaign.
    batch = np.stack([zeros[:10], counts, even])
    assert clusters.design_effect(batch, 20).tolist() == pytest.approx([1.0, 20.0, 1.0])


def test_icc_unequal_sizes_matches_equal_sizes_formula():
    counts = np.array([3, 0, 1, 0, 5, 0, 0, 2])
    assert clusters.icc_anova(counts, np.full(8, 25.0)) == pytest.approx(clusters.icc_anova(counts, 25))
    assert np.isfinite(clusters.icc_anova(counts, np.array([25, 30, 10, 40, 25, 5, 60, 20])))


def test_wilson_design_effect():
    even = np.full(10, 2)
    assert clusters.wilson_design_effect(even, 20) == pytest.approx(wilson(20, 200))
    clustered = np.array([12, 0, 0, 8, 0, 0, 0, 0, 0, 0])
    lo, hi = clusters.wilson_design_effect(clustered, 20)
    pooled = wilson(20, 200)
    assert lo < pooled[0] and hi > pooled[1]
    # Zero failures: nothing to estimate from, falls back to the pooled interval.
    assert clusters.wilson_design_effect(np.zeros(10), 20) == pytest.approx(wilson(0, 200))


def test_cluster_bootstrap_degenerate_cases():
    rng = np.random.default_rng(3)
    assert clusters.cluster_bootstrap_interval(np.zeros(100), 20, rng=rng) == (0.0, 0.0)
    # All failures in one template of 100: it is left out of a resample with
    # probability (1 - 1/100)^100 = 0.366, so the lower bound is 0.
    one = np.zeros(100)
    one[3] = 7
    lo, hi = clusters.cluster_bootstrap_interval(one, 20, rng=rng)
    assert lo == 0.0 and hi >= 7 * 2 / 2000


def test_cluster_bootstrap_matches_direct_resampling():
    rng = np.random.default_rng(4)
    counts = clusters.sample_clustered(rng, 1, 100, 20, 0.03, 0.2)[0]
    fast = clusters.cluster_bootstrap_interval(counts, 20, n_boot=100000, rng=rng)
    index = rng.integers(0, 100, size=(100000, 100))
    direct = np.quantile(counts[index].sum(axis=1) / 2000, [0.025, 0.975])
    # Bootstrap totals are integers / 2000, so allow one or two steps of Monte Carlo noise.
    assert fast[0] == pytest.approx(direct[0], abs=1.01 / 2000)
    assert fast[1] == pytest.approx(direct[1], abs=1.01 / 2000)
    # The unequal-size route gives the same answer when the sizes happen to be equal
    # except for one template (forces index resampling).
    sizes = np.full(100, 20.0)
    sizes[0] = 21.0
    slow = clusters.cluster_bootstrap_interval(counts, sizes, n_boot=20000, rng=rng)
    assert slow[0] == pytest.approx(fast[0], abs=3 / 2000)
    assert slow[1] == pytest.approx(fast[1], abs=3 / 2000)


def test_cluster_bootstrap_batch_and_independent_data():
    rng = np.random.default_rng(5)
    counts = clusters.sample_clustered(rng, 3000, 100, 20, 0.05, 0.0)
    lo, hi = clusters.cluster_bootstrap_interval(counts, 20, n_boot=500, rng=rng)
    assert lo.shape == hi.shape == (3000,)
    coverage = np.mean((lo <= 0.05) & (0.05 <= hi))
    assert 0.91 <= coverage <= 0.97


def test_betabinom_interval_zero_failures():
    for templates in (20, 100, 400):
        lo, hi = clusters.betabinom_interval(np.zeros(templates), 2000 // templates)
        assert lo == 0.0
        # Limit rho -> 1: each template counts as one attempt.
        assert hi == pytest.approx(1 - math.exp(-1.9207 / templates), rel=0.05)
        # Never tighter than treating all attempts as independent.
        assert hi > clopper_pearson(0, 2000)[1] * 0.99


def test_betabinom_interval_independent_data_close_to_binomial():
    # Spread evenly, the data look binomial and the interval is close to Wilson.
    counts = np.zeros(100)
    counts[:40] = 1
    lo, hi, fit = clusters.betabinom_interval(counts, 20, return_fit=True)
    w_lo, w_hi = wilson(40, 2000)
    assert fit["rho"] == 0.0
    assert fit["mu"] == pytest.approx(0.02, rel=0.03)
    assert lo == pytest.approx(w_lo, rel=0.06)
    assert hi == pytest.approx(w_hi, rel=0.06)


def test_betabinom_interval_widens_with_clustering():
    spread = np.zeros(100)
    spread[:40] = 1
    lumped = np.zeros(100)
    lumped[:4] = 10
    lo_s, hi_s = clusters.betabinom_interval(spread, 20)
    lo_l, hi_l, fit = clusters.betabinom_interval(lumped, 20, return_fit=True)
    assert fit["rho"] > 0.2
    assert hi_l - lo_l > 1.5 * (hi_s - lo_s)
    assert lo_l < 0.02 < hi_l


def test_betabinom_interval_batch_and_unequal_sizes():
    rng = np.random.default_rng(6)
    counts = clusters.sample_clustered(rng, 50, 100, 20, 0.02, 0.2)
    lo, hi = clusters.betabinom_interval(counts, 20)
    assert lo.shape == hi.shape == (50,) and np.all(lo < hi)
    one = clusters.betabinom_interval(counts[7], 20)
    assert one == pytest.approx((lo[7], hi[7]))
    # Sizes given as an array take the same route and give the same answer.
    assert clusters.betabinom_interval(counts[7], np.full(100, 20)) == pytest.approx(one)
    mixed = clusters.betabinom_interval([3, 0, 1, 0, 0, 2], [10, 20, 30, 40, 50, 60])
    assert 0.0 < mixed[0] < 6 / 210 < mixed[1] < 1.0


def test_betabinom_interval_coverage_under_the_model():
    rng = np.random.default_rng(7)
    counts = clusters.sample_clustered(rng, 3000, 100, 20, 0.02, 0.2)
    lo, hi = clusters.betabinom_interval(counts, 20)
    coverage = np.mean((lo <= 0.02) & (0.02 <= hi))
    assert 0.92 <= coverage <= 0.98
