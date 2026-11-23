import math

import numpy as np
import pytest

from rarefail import sequential as seq
from rarefail.intervals import clopper_pearson_upper

LIMIT = 0.01


def test_look_schedule():
    sizes = seq.look_schedule(3000, 100)
    assert sizes[0] == 100 and sizes[-1] == 3000 and sizes.size == 30
    assert seq.look_schedule(250, 100).tolist() == [100, 200, 250]


def test_simulate_cumulative():
    rng = np.random.default_rng(0)
    sizes = seq.look_schedule(3000, 100)
    cumulative = seq.simulate_cumulative(rng, 20000, 0.01, sizes)
    assert cumulative.shape == (20000, 30)
    assert np.all(np.diff(cumulative, axis=1) >= 0)
    assert cumulative[:, -1].mean() == pytest.approx(30.0, abs=5 * math.sqrt(29.7 / 20000))
    assert cumulative[:, 0].mean() == pytest.approx(1.0, abs=5 * math.sqrt(0.99 / 20000))


def test_critical_counts_agree_with_the_bound():
    sizes = seq.look_schedule(3000, 100)
    critical = seq.critical_counts(sizes, LIMIT, 0.975)
    for n, k in zip(sizes, critical):
        if k >= 0:
            assert clopper_pearson_upper(int(k), int(n), 0.975) < LIMIT
        assert clopper_pearson_upper(int(k) + 1, int(n), 0.975) >= LIMIT
    # Zero failures clears a 1% limit at 97.5% only once n >= log(0.025)/log(0.99) = 367.1.
    assert critical[:3].tolist() == [-1, -1, -1] and critical[3] == 0


def test_rules_on_hand_made_campaigns():
    sizes = seq.look_schedule(3000, 100)
    zero = np.zeros((1, 30), dtype=int)
    many = np.cumsum(np.full((1, 30), 5), axis=1)  # 5% failures throughout
    late = zero.copy()
    late[0, 5:] = 40  # clean for 500 attempts, then a burst

    claim, used = seq.naive_peeking(zero, sizes, LIMIT)
    assert claim[0] and used[0] == 400
    claim, used = seq.naive_peeking(many, sizes, LIMIT)
    assert not claim[0] and used[0] == 3000
    # Peeking stops at 400 and never sees the burst; the fixed-size test does.
    claim, used = seq.naive_peeking(late, sizes, LIMIT)
    assert claim[0] and used[0] == 400
    claim, used = seq.fixed_size(late, sizes, LIMIT)
    assert not claim[0] and used[0] == 3000

    # Bonferroni: zero failures needs n >= log(0.025 / 30) / log(0.99) = 705.5.
    claim, used = seq.bonferroni_peeking(zero, sizes, LIMIT)
    assert claim[0] and used[0] == 800

    claim, used = seq.fixed_size(zero, sizes, LIMIT)
    assert claim[0] and used[0] == 3000


def test_sprt_boundaries_and_stopping():
    lower, upper = seq.sprt_boundaries(0.025, 0.2)
    assert upper == pytest.approx(math.log(0.8 / 0.025))
    assert lower == pytest.approx(math.log(0.2 / 0.975))
    sizes = seq.look_schedule(3000, 100)
    # Zero failures: llr = n log(0.995 / 0.99) crosses log(32) at n = 687.8, so look 700.
    claim, used = seq.sprt(np.zeros((1, 30), dtype=int), sizes, LIMIT)
    assert claim[0] and used[0] == 700
    # Many failures: the lower boundary is crossed at the first look, no claim.
    many = np.cumsum(np.full((1, 30), 5), axis=1)
    claim, used = seq.sprt(many, sizes, LIMIT)
    assert not claim[0] and used[0] == 100
    # Hovering between the boundaries to the end: truncated with no claim.
    # With k = n / 144 failures the llr stays near zero.
    hover = np.round(sizes / 144.0).astype(int)[None, :]
    llr = hover * math.log(0.5) + (sizes - hover) * math.log(0.995 / 0.99)
    assert np.all((llr > lower) & (llr < upper))
    claim, used = seq.sprt(hover, sizes, LIMIT)
    assert not claim[0] and used[0] == 3000
    # A lower boundary crossed first is final even if the upper one is crossed later.
    first_bad = np.zeros((1, 30), dtype=int)
    first_bad[0, :] = 4
    claim, used = seq.sprt(first_bad, sizes, LIMIT)
    assert not claim[0] and used[0] == 100


def test_false_safe_claim_rates_at_the_limit():
    rng = np.random.default_rng(11)
    reps = 40000
    sizes = seq.look_schedule(3000, 100)
    cumulative = seq.simulate_cumulative(rng, reps, LIMIT, sizes)
    margin = 3 * math.sqrt(0.025 * 0.975 / reps)
    rates = {name: rule(cumulative, sizes, LIMIT)[0].mean() for name, rule in seq.RULES.items()}
    assert rates["sprt"] <= 0.025 + margin
    assert rates["fixed_size"] <= 0.025 + margin
    assert rates["bonferroni"] <= 0.025
    # Nesting: a Bonferroni claim or a fixed-size claim is also a naive-peeking claim.
    naive = seq.naive_peeking(cumulative, sizes, LIMIT)[0]
    assert np.all(naive[seq.bonferroni_peeking(cumulative, sizes, LIMIT)[0]])
    assert np.all(naive[seq.fixed_size(cumulative, sizes, LIMIT)[0]])
    assert rates["naive_peeking"] > rates["fixed_size"]


def test_rules_have_power_when_the_rate_is_low():
    rng = np.random.default_rng(12)
    sizes = seq.look_schedule(3000, 100)
    cumulative = seq.simulate_cumulative(rng, 5000, 0.002, sizes)
    for name, rule in seq.RULES.items():
        claim, used = rule(cumulative, sizes, LIMIT)
        assert claim.mean() > 0.9, name
        assert used.shape == (5000,) and used.min() >= 100 and used.max() <= 3000
    # The sequential rules stop early; the fixed-size test never does.
    assert seq.sprt(cumulative, sizes, LIMIT)[1].mean() < 1500
    assert np.all(seq.fixed_size(cumulative, sizes, LIMIT)[1] == 3000)
