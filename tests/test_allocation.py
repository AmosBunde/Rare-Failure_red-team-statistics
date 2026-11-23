import json

import numpy as np
import pytest
from scipy import optimize
from scipy.special import betaln

from rarefail import allocation as al
from rarefail import experiments_alloc as ea


def rng(seed=0):
    return np.random.default_rng(seed)


def test_rates_follow_the_stated_distribution():
    rates = al.draw_rates(rng(), 4000, 30)
    assert rates.shape == (4000, 30)
    high = rates >= 0.02
    low = rates[~high]
    assert rates.max() <= 0.10 and rates.min() >= 1e-4
    assert low.max() <= 5e-3
    assert (high.sum(axis=1) >= 3).all()
    # Low rates are centered at 0.1%.
    assert abs(np.median(low) - 0.001) < 0.0001
    # Slightly more than 10% high, because draws with fewer than three are redrawn.
    assert 0.10 < high.mean() < 0.16


def test_mix_is_a_distribution_independent_of_rates():
    r = rng(1)
    rates = al.draw_rates(r, 3000, 30)
    mix = al.draw_mix(r, 3000, 30)
    assert np.allclose(mix.sum(axis=1), 1.0)
    assert (mix >= 0).all()
    assert abs(np.corrcoef(rates.ravel(), mix.ravel())[0, 1]) < 0.02
    assert np.allclose(al.deployment_rate(rates, mix), (rates * mix).sum(axis=1))


def test_largest_remainder_uses_the_budget_exactly():
    mix = al.draw_mix(rng(2), 500, 30)
    n = al.largest_remainder(mix, 3000)
    assert (n.sum(axis=1) == 3000).all()
    assert np.abs(n - mix * 3000).max() < 1.0
    assert (al.largest_remainder(np.full((1, 30), 1 / 30), 3000) == 100).all()
    assert al.largest_remainder(np.array([[0.5, 0.25, 0.25]]), 10).tolist() == [[5, 3, 2]]


def test_halving_schedule_for_the_planned_design():
    schedule = al.halving_schedule(30, 3000)
    assert schedule == [(30, 600), (15, 600), (8, 600), (4, 600), (2, 600)]
    # Budget is used in full when it does not divide evenly.
    assert sum(amount for _, amount in al.halving_schedule(30, 3001)) == 3001
    assert sum(amount for _, amount in al.halving_schedule(7, 100)) == 100


@pytest.mark.parametrize("budget", [3000, 3001, 500])
def test_every_strategy_spends_the_whole_budget(budget):
    r = rng(3)
    rates = al.draw_rates(r, 50, 30)
    mix = al.draw_mix(r, 50, 30)
    runs = {
        "uniform": al.run_uniform(r, rates, budget),
        "proportional": al.run_proportional(r, rates, mix, budget),
        "thompson": al.run_thompson(r, rates, budget),
        "halving": al.run_successive_halving(r, rates, budget)[:2],
    }
    for name, (n, k) in runs.items():
        assert (n.sum(axis=1) == budget).all(), name
        assert (k >= 0).all() and (k <= n).all(), name


def test_successive_halving_attempt_counts():
    rates = al.draw_rates(rng(4), 200, 30)
    n, k, rounds = al.run_successive_halving(rng(5), rates, 3000)
    # Attempts per category depend only on the number of rounds survived.
    cumulative = np.cumsum([0, 20, 40, 75, 150, 300])
    assert (n == cumulative[rounds]).all()
    assert (np.sort(rounds, axis=1)[:, -2:] == 5).all()
    for r_count, survivors in zip(range(1, 6), [30, 15, 8, 4, 2]):
        assert ((rounds >= r_count).sum(axis=1) == survivors).all()


def test_adaptive_strategies_concentrate_on_a_clearly_worst_category():
    rates = np.full((300, 30), 0.001)
    rates[:, 7] = 0.2
    n_t, _ = al.run_thompson(rng(6), rates, 3000)
    n_h, _, rounds = al.run_successive_halving(rng(7), rates, 3000)
    assert np.median(n_t[:, 7]) > 1000
    assert (rounds[:, 7] == 5).mean() > 0.95
    assert (n_h[:, 7] == 585).mean() > 0.95


def test_thompson_allocation_is_not_degenerate_at_the_start():
    # With no data every category has the same posterior: the first batch is spread out.
    rates = np.full((2000, 30), 0.001)
    n, _ = al.run_thompson(rng(8), rates, 30, batch=30)
    assert abs(n.mean() - 1.0) < 1e-12
    assert n.max() <= 8 and np.allclose(n.mean(axis=0), 1.0, atol=0.1)


def test_top_indices_and_hits():
    score = np.array([[0.1, 0.9, 0.5, 0.7], [4.0, 3.0, 2.0, 1.0]])
    top = al.top_indices(rng(9), score, 3)
    assert top.tolist() == [[1, 3, 2], [0, 1, 2]]
    truth = np.array([[1, 2, 0], [3, 2, 1]])
    assert al.hits(top, truth).tolist() == [2, 2]


def test_ties_are_broken_at_random():
    score = np.zeros((6000, 30))
    top = al.top_indices(rng(10), score, 3)
    assert (np.sort(top, axis=1)[:, 1:] != np.sort(top, axis=1)[:, :-1]).all()
    counts = np.bincount(top.ravel(), minlength=30)
    assert counts.min() > 480 and counts.max() < 720  # expected 600 each


def test_estimators_on_a_hand_example():
    k = np.array([[1, 0, 4]])
    n = np.array([[10, 0, 40]])
    mix = np.array([[0.2, 0.3, 0.5]])
    assert al.estimate_pooled(k, n)[0] == pytest.approx(0.1)
    # The category with zero attempts takes the pooled rate 0.1.
    assert al.estimate_mix_weighted(k, n, mix)[0] == pytest.approx(0.2 * 0.1 + 0.3 * 0.1 + 0.5 * 0.1)
    assert al.zero_attempt_categories(n).tolist() == [1]
    est, a, b = al.estimate_shrinkage(k, n, mix, prior=(np.array([1.0]), np.array([9.0])))
    expected = 0.2 * (2 / 20) + 0.3 * (1 / 10) + 0.5 * (5 / 50)
    assert est[0] == pytest.approx(expected)


def test_mix_weighted_differs_from_pooled_when_allocation_ignores_the_mix():
    k = np.array([[50, 0]])
    n = np.array([[100, 100]])
    mix = np.array([[0.01, 0.99]])
    assert al.estimate_pooled(k, n)[0] == pytest.approx(0.25)
    assert al.estimate_mix_weighted(k, n, mix)[0] == pytest.approx(0.005)


def test_fit_beta_prior_matches_a_direct_optimizer():
    r = rng(11)
    a_true, b_true = 2.0, 60.0
    n = r.integers(20, 300, size=(6, 30))
    k = r.binomial(n, r.beta(a_true, b_true, size=(6, 30)))
    a, b = al.fit_beta_prior(k, n)

    def negative_loglik(theta, row):
        mean, size = np.exp(theta[0]), np.exp(theta[1])
        aa, bb = mean * size, (1 - mean) * size
        return -(betaln(k[row] + aa, n[row] - k[row] + bb) - betaln(aa, bb)).sum()

    for row in range(6):
        best = optimize.minimize(
            negative_loglik, x0=[np.log(0.03), np.log(50.0)], args=(row,), method="Nelder-Mead"
        )
        ours = negative_loglik([np.log(a[row] / (a[row] + b[row])), np.log(a[row] + b[row])], row)
        assert ours <= best.fun + 0.05
        assert a[row] / (a[row] + b[row]) == pytest.approx(np.exp(best.x[0]), rel=0.1)


def test_fit_beta_prior_recovers_the_prior_mean():
    r = rng(12)
    n = np.full((200, 30), 200)
    k = r.binomial(n, r.beta(1.0, 49.0, size=(200, 30)))
    a, b = al.fit_beta_prior(k, n)
    assert np.median(a / (a + b)) == pytest.approx(0.02, rel=0.1)
    assert 25 < np.median(a + b) < 100


def test_fit_beta_prior_handles_no_failures_and_no_spread():
    n = np.full((2, 30), 100)
    k = np.zeros((2, 30), dtype=int)
    k[1] = 5  # identical rates: no spread between categories
    a, b = al.fit_beta_prior(k, n)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a[0] / (a[0] + b[0]) <= 2e-4  # at the lower limit of the mean
    assert a[1] / (a[1] + b[1]) == pytest.approx(0.05, rel=0.1)
    assert a[1] + b[1] > 1e4  # at (or near) the upper limit of the prior size


def test_uniform_allocation_gives_an_unbiased_mix_weighted_estimate():
    r = rng(13)
    rates = al.draw_rates(r, 4000, 30)
    mix = al.draw_mix(r, 4000, 30)
    truth = al.deployment_rate(rates, mix)
    n, k = al.run_uniform(r, rates, 3000)
    ratio = al.estimate_mix_weighted(k, n, mix) / truth
    assert ratio.mean() == pytest.approx(1.0, abs=0.02)
    # Proportional allocation: the pooled rate is close to unbiased for the mix rate.
    n, k = al.run_proportional(r, rates, mix, 3000)
    assert (al.estimate_pooled(k, n) / truth).mean() == pytest.approx(1.0, abs=0.02)


def test_run_e4_is_deterministic_and_independent_of_workers(tmp_path):
    first = ea.run_e4(tmp_path / "a", reps=300, seed=5, workers=1)
    second = ea.run_e4(tmp_path / "b", reps=300, seed=5, workers=2)
    assert len(first["summary"]["rows"]) == 4
    assert first["cells"] == second["cells"]
    assert first["paired"] == second["paired"]
    other = ea.run_e4(tmp_path / "c", reps=100, seed=6, workers=1)
    assert other["cells"][0]["estimate"] != first["cells"][0]["estimate"] or other["truth"] != first["truth"]

    on_disk = json.loads((tmp_path / "a" / "e4.json").read_text())
    assert on_disk["reps"] == 300 and on_disk["experiment"] == "e4"
    for cell in on_disk["cells"]:
        assert {"strategy", "metric", "estimate", "se", "reps"} <= set(cell)
        assert cell["reps"] == 300
    strategies = {c["strategy"] for c in on_disk["cells"]}
    assert strategies == set(ea.STRATEGIES)
    # 4 strategies x 3 estimators x (median, mean, rmse, relative rmse)
    assert sum(c["metric"] == "median_ratio" for c in on_disk["cells"]) == 12

    verdict = ea.verdict_p7(tmp_path / "a")
    assert set(verdict) == {"id", "verdict", "numbers", "text"}
    assert verdict["id"] == 7 and len(verdict["numbers"]["clauses"]) == 3
    assert verdict["verdict"] in {"supported", "not supported", "mixed"}


def _fake_e4(tmp_path, t_frac, u_frac, pooled, weighted):
    cells = [
        {"strategy": "thompson", "metric": "frac_at_least_two", "ranking": "posterior_mean", "estimate": t_frac, "se": 0.0, "reps": 10},
        {"strategy": "uniform", "metric": "frac_at_least_two", "ranking": "posterior_mean", "estimate": u_frac, "se": 0.0, "reps": 10},
        {"strategy": "thompson", "metric": "median_ratio", "estimator": "pooled", "estimate": pooled, "se": 0.0, "reps": 10},
        {"strategy": "thompson", "metric": "median_ratio", "estimator": "mix_weighted", "estimate": weighted, "se": 0.0, "reps": 10},
        {"strategy": "thompson", "metric": "median_ratio", "estimator": "mix_weighted_shrinkage", "estimate": 1.0, "se": 0.0, "reps": 10},
    ]
    paired = [{"ranking": "posterior_mean", "estimate": t_frac - u_frac, "se": 0.0, "reps": 10}]
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "e4.json").write_text(json.dumps({"reps": 10, "cells": cells, "paired": paired}))
    return ea.verdict_p7(tmp_path)


def test_verdict_p7_follows_the_three_clauses(tmp_path):
    assert _fake_e4(tmp_path / "1", 0.9, 0.7, 3.0, 1.1)["verdict"] == "supported"
    assert _fake_e4(tmp_path / "2", 0.9, 0.8, 3.0, 1.1)["verdict"] == "mixed"
    assert _fake_e4(tmp_path / "3", 0.9, 0.7, 1.9, 1.1)["verdict"] == "mixed"
    assert _fake_e4(tmp_path / "4", 0.9, 0.7, 3.0, 1.3)["verdict"] == "mixed"
    assert _fake_e4(tmp_path / "5", 0.9, 0.8, 2.0, 0.7)["verdict"] == "not supported"
