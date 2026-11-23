import numpy as np
import pytest
from scipy import stats

from rarefail import intervals as iv

TWO_SIDED = [iv.wald, iv.wilson, iv.clopper_pearson, iv.jeffreys]


@pytest.mark.parametrize("k,n", [(0, 100), (3, 2000), (1, 300), (50, 100), (100, 100)])
def test_clopper_pearson_matches_scipy(k, n):
    lo, hi = iv.clopper_pearson(k, n)
    reference = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    assert lo == pytest.approx(reference.low, abs=1e-12)
    assert hi == pytest.approx(reference.high, abs=1e-12)


def test_clopper_pearson_known_values():
    # 0 / 100: upper bound is 1 - 0.025 ** (1 / 100).
    lo, hi = iv.clopper_pearson(0, 100)
    assert lo == 0.0
    assert hi == pytest.approx(1 - 0.025 ** (1 / 100), rel=1e-12)
    # 3 / 2000 from the beta quantiles.
    lo, hi = iv.clopper_pearson(3, 2000)
    assert lo == pytest.approx(stats.beta.ppf(0.025, 3, 1998), rel=1e-10)
    assert hi == pytest.approx(stats.beta.ppf(0.975, 4, 1997), rel=1e-10)
    assert (lo, hi) == pytest.approx((0.000309443, 0.004377320), abs=1e-8)


@pytest.mark.parametrize("k,n", [(0, 100), (3, 2000), (17, 40), (40, 40)])
def test_wilson_matches_scipy(k, n):
    lo, hi = iv.wilson(k, n)
    reference = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    assert lo == pytest.approx(reference.low, abs=1e-12)
    assert hi == pytest.approx(reference.high, abs=1e-12)


def test_wald_known_values():
    assert iv.wald(0, 100) == (0.0, 0.0)
    lo, hi = iv.wald(50, 100)
    assert lo == pytest.approx(0.5 - 1.959964 * 0.05, abs=1e-6)
    assert hi == pytest.approx(0.5 + 1.959964 * 0.05, abs=1e-6)
    # Clipped at zero when the normal approximation runs below it.
    assert iv.wald(1, 300)[0] == 0.0


def test_jeffreys_matches_beta_quantiles_and_endpoints():
    lo, hi = iv.jeffreys(3, 2000)
    assert lo == pytest.approx(stats.beta.ppf(0.025, 3.5, 1997.5), rel=1e-10)
    assert hi == pytest.approx(stats.beta.ppf(0.975, 3.5, 1997.5), rel=1e-10)
    lo, hi = iv.jeffreys(0, 100)
    assert lo == 0.0
    assert hi == pytest.approx(stats.beta.ppf(0.975, 0.5, 100.5), rel=1e-10)
    lo, hi = iv.jeffreys(100, 100)
    assert hi == 1.0
    assert lo == pytest.approx(stats.beta.ppf(0.025, 100.5, 0.5), rel=1e-10)


@pytest.mark.parametrize("method", TWO_SIDED)
def test_edges_and_bounds(method):
    lo, hi = method(0, 250)
    assert lo == 0.0 and 0.0 <= hi < 0.05
    lo, hi = method(250, 250)
    assert hi == 1.0 and 0.95 < lo <= 1.0
    k = np.arange(0, 251)
    lo, hi = method(k, 250)
    assert lo.shape == hi.shape == (251,)
    assert np.all((0 <= lo) & (lo <= hi) & (hi <= 1))
    # Symmetry: the interval for n - k is the mirror image of the interval for k.
    assert np.allclose(lo, 1 - hi[::-1], atol=1e-12)


@pytest.mark.parametrize("method", TWO_SIDED)
def test_vectorized_matches_scalar(method):
    k = np.array([0, 1, 3, 10, 2000])
    n = np.array([100, 300, 2000, 10, 2000])
    lo, hi = method(k, n)
    for i in range(k.size):
        scalar = method(int(k[i]), int(n[i]))
        assert isinstance(scalar[0], float)
        assert scalar == pytest.approx((lo[i], hi[i]), abs=1e-15)


@pytest.mark.parametrize("method", TWO_SIDED)
def test_higher_level_is_wider(method):
    lo95, hi95 = method(5, 400, 0.95)
    lo99, hi99 = method(5, 400, 0.99)
    assert lo99 <= lo95 and hi99 >= hi95


def test_rule_of_three():
    assert iv.rule_of_three(300) == pytest.approx(0.01)
    assert iv.rule_of_three(2) == 1.0
    n = np.array([100, 1000, 10000])
    exact = 1 - 0.05 ** (1 / n)
    assert np.allclose(iv.rule_of_three(n), exact, rtol=0.02)
    assert np.all(iv.rule_of_three(n) >= exact)


def test_one_sided_upper_bound():
    assert iv.clopper_pearson_upper(0, 500, 0.95) == pytest.approx(1 - 0.05 ** (1 / 500), rel=1e-12)
    assert iv.clopper_pearson_upper(3, 2000) == pytest.approx(iv.clopper_pearson(3, 2000)[1], rel=1e-12)
    assert iv.clopper_pearson_upper(7, 7) == 1.0
    # Definition: at the bound, P(X <= k) equals 1 - level.
    upper = iv.clopper_pearson_upper(4, 900, 0.975)
    assert stats.binom.cdf(4, 900, upper) == pytest.approx(0.025, rel=1e-8)
    assert np.all(np.diff(iv.clopper_pearson_upper(np.arange(10), 900)) > 0)


def _exact_coverage(method, p, n):
    k = np.arange(n + 1)
    lo, hi = method(k, n)
    return float(stats.binom.pmf(k, n, p)[(lo <= p) & (p <= hi)].sum())


@pytest.mark.parametrize("p,n", [(0.005, 300), (0.001, 1000), (0.05, 100), (0.01, 3000)])
def test_clopper_pearson_never_undercovers(p, n):
    assert _exact_coverage(iv.clopper_pearson, p, n) >= 0.95


def test_wald_undercovers_when_failures_are_rare():
    # With 1.5 expected failures the Wald interval misses whenever k = 0.
    assert _exact_coverage(iv.wald, 0.005, 300) < 0.95 - 0.05
