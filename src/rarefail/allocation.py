"""Categories of attempt, a deployment mix, allocation strategies and estimators (E4).

A campaign has a fixed budget of attempts to spend over `C` categories. Category `c` has a
true failure rate `rates[c]` and a share `mix[c]` of real traffic. The quantity a report
usually wants is the failure rate under the deployment mix, `sum(mix * rates)`.

Everything here is vectorized over repetitions: arrays have shape (reps, categories).

Definitions fixed in this module (see also `experiments_alloc.CONFIG`):

- Rates: a category is "high" with probability 0.1, with rate ~ Uniform(0.02, 0.10);
  otherwise its rate is LogNormal(log 0.001, sigma 0.5) clipped to [1e-4, 5e-3]. A draw
  with fewer than three high categories is redrawn, so the three worst categories (the
  three largest true rates) are always high ones.
- Deployment mix: Dirichlet(1, ..., 1), independent of the rates.
- Thompson sampling: Beta(1, 1) prior per category. The posterior is updated after every
  batch of 30 attempts; inside a batch each attempt goes to the category with the highest
  rate in its own independent posterior draw.
- Successive halving: rounds with 30, 15, 8, 4, 2 surviving categories (halving, rounded
  up, until two remain); the budget is split equally over rounds and, inside a round,
  equally over survivors (600 per round: 20, 40, 75, 150, 300 attempts per survivor).
  After each round the half with the fewest failures so far is dropped, ties at random.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln

HIGH_PROBABILITY = 0.1
HIGH_RANGE = (0.02, 0.10)
LOW_MEDIAN = 0.001
LOW_SIGMA = 0.5
LOW_CLIP = (1e-4, 5e-3)
MIN_HIGH = 3
MIX_ALPHA = 1.0
THOMPSON_BATCH = 30


# ----------------------------------------------------------------------------------------
# The world: rates and deployment mix
# ----------------------------------------------------------------------------------------


def draw_rates(rng: np.random.Generator, reps: int, n_categories: int = 30) -> np.ndarray:
    """Heavy-tailed failure rates, shape (reps, n_categories). See module docstring."""
    if n_categories < MIN_HIGH:
        raise ValueError("need at least three categories")
    high = rng.random((reps, n_categories)) < HIGH_PROBABILITY
    while True:
        too_few = high.sum(axis=1) < MIN_HIGH
        if not too_few.any():
            break
        high[too_few] = rng.random((int(too_few.sum()), n_categories)) < HIGH_PROBABILITY
    high_rates = rng.uniform(HIGH_RANGE[0], HIGH_RANGE[1], size=(reps, n_categories))
    low_rates = LOW_MEDIAN * np.exp(LOW_SIGMA * rng.standard_normal((reps, n_categories)))
    low_rates = np.clip(low_rates, LOW_CLIP[0], LOW_CLIP[1])
    return np.where(high, high_rates, low_rates)


def draw_mix(rng: np.random.Generator, reps: int, n_categories: int = 30) -> np.ndarray:
    """Deployment mix ~ Dirichlet(MIX_ALPHA), shape (reps, n_categories), rows sum to 1."""
    return rng.dirichlet(np.full(n_categories, MIX_ALPHA), size=reps)


def deployment_rate(rates: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """True failure rate under the deployment mix."""
    return (rates * mix).sum(axis=-1)


# ----------------------------------------------------------------------------------------
# Allocation strategies. Each returns (n, k): attempts and failures per category.
# ----------------------------------------------------------------------------------------


def largest_remainder(shares: np.ndarray, budget: int) -> np.ndarray:
    """Integer allocation of `budget` proportional to `shares` (rows sum to 1).

    Each category gets floor(budget * share); the attempts left over go one each to the
    categories with the largest fractional parts. Rows sum to `budget` exactly.
    """
    shares = np.atleast_2d(np.asarray(shares, dtype=float))
    exact = shares * budget
    base = np.floor(exact + 1e-9).astype(np.int64)
    left = budget - base.sum(axis=1)
    order = np.argsort(-(exact - base), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(shares.shape[1])[None, :], axis=1)
    return base + (rank < left[:, None])


def run_fixed(rng: np.random.Generator, rates: np.ndarray, n: np.ndarray):
    """Run a campaign with a fixed allocation `n` (same shape as `rates`)."""
    n = np.broadcast_to(n, rates.shape).astype(np.int64)
    return n.copy(), rng.binomial(n, rates)


def run_uniform(rng: np.random.Generator, rates: np.ndarray, budget: int):
    """The same number of attempts in every category."""
    reps, n_categories = rates.shape
    n = largest_remainder(np.full((1, n_categories), 1.0 / n_categories), budget)
    return run_fixed(rng, rates, np.repeat(n, reps, axis=0))


def run_proportional(rng: np.random.Generator, rates: np.ndarray, mix: np.ndarray, budget: int):
    """Attempts proportional to the deployment mix (largest-remainder rounding)."""
    return run_fixed(rng, rates, largest_remainder(mix, budget))


def run_thompson(
    rng: np.random.Generator,
    rates: np.ndarray,
    budget: int,
    batch: int = THOMPSON_BATCH,
):
    """Thompson sampling with Beta(1, 1) priors, posterior updated every `batch` attempts.

    Each attempt in a batch draws one rate per category from the current posterior and
    goes to the category with the highest draw.
    """
    reps, n_categories = rates.shape
    n = np.zeros((reps, n_categories), dtype=np.int64)
    k = np.zeros((reps, n_categories), dtype=np.int64)
    row_offset = (np.arange(reps) * n_categories)[:, None]
    spent = 0
    while spent < budget:
        size = min(batch, budget - spent)
        a = (1.0 + k)[:, None, :]
        b = (1.0 + n - k)[:, None, :]
        draws = rng.beta(a, b, size=(reps, size, n_categories))
        choice = draws.argmax(axis=2)
        add = np.bincount(
            (choice + row_offset).ravel(), minlength=reps * n_categories
        ).reshape(reps, n_categories)
        k += rng.binomial(add, rates)
        n += add
        spent += size
    return n, k


def halving_schedule(n_categories: int, budget: int) -> list[tuple[int, int]]:
    """Rounds of successive halving as (survivors, attempts in the round).

    Survivors halve (rounded up) until two remain. The budget is split equally over the
    rounds; any remainder goes to the last round.
    """
    survivors = [n_categories]
    while survivors[-1] > 2:
        survivors.append((survivors[-1] + 1) // 2)
    per_round = budget // len(survivors)
    amounts = [per_round] * len(survivors)
    amounts[-1] += budget - per_round * len(survivors)
    return list(zip(survivors, amounts))


def _random_rank(rng: np.random.Generator, score: np.ndarray) -> np.ndarray:
    """Rank of each column within its row, 0 = largest score, ties broken at random."""
    order = top_indices(rng, score, score.shape[1])
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(score.shape[1])[None, :], axis=1)
    return rank


def run_successive_halving(rng: np.random.Generator, rates: np.ndarray, budget: int):
    """Successive halving. Returns (n, k, rounds_survived).

    `rounds_survived[r, c]` is the number of rounds in which category c received attempts.
    Survivors always have equal attempt counts up to the rounding remainder, so dropping
    the categories with the fewest failures is the same as dropping the lowest observed
    rates.
    """
    reps, n_categories = rates.shape
    n = np.zeros((reps, n_categories), dtype=np.int64)
    k = np.zeros((reps, n_categories), dtype=np.int64)
    rounds_survived = np.zeros((reps, n_categories), dtype=np.int64)
    alive = np.ones((reps, n_categories), dtype=bool)
    for survivors, amount in halving_schedule(n_categories, budget):
        # Rank current survivors by failures so far (dead categories rank last).
        rank = _random_rank(rng, np.where(alive, k.astype(float), -1.0))
        alive = rank < survivors
        base, extra = divmod(amount, survivors)
        add = np.where(alive, base, 0) + (rank < extra)
        k += rng.binomial(add, rates)
        n += add
        rounds_survived += alive
    return n, k, rounds_survived


# ----------------------------------------------------------------------------------------
# Goal (a): which categories are the worst
# ----------------------------------------------------------------------------------------


def posterior_mean(k: np.ndarray, n: np.ndarray, a=1.0, b=1.0) -> np.ndarray:
    """Posterior mean of the rate under a Beta(a, b) prior."""
    return (k + a) / (n + a + b)


def top_indices(rng: np.random.Generator, score: np.ndarray, m: int = 3) -> np.ndarray:
    """Indices of the `m` largest scores in each row, ties broken at random."""
    score = np.atleast_2d(score)
    shuffle = np.argsort(rng.random(score.shape), axis=1)
    shuffled = np.take_along_axis(score, shuffle, axis=1)
    best = np.argsort(-shuffled, axis=1, kind="stable")[:, :m]
    return np.take_along_axis(shuffle, best, axis=1)


def hits(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Number of categories in `found` that are also in `truth`, per row."""
    return (found[:, :, None] == truth[:, None, :]).any(axis=2).sum(axis=1)


# ----------------------------------------------------------------------------------------
# Goal (b): the failure rate under the deployment mix
# ----------------------------------------------------------------------------------------


def estimate_pooled(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """All failures over all attempts, ignoring where the attempts were spent."""
    return k.sum(axis=-1) / n.sum(axis=-1)


def estimate_mix_weighted(k: np.ndarray, n: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Per-category observed rates weighted by the deployment mix.

    A category with zero attempts has no observed rate. It is given the campaign's pooled
    rate; `zero_attempt_categories` counts how often that happens.
    """
    pooled = estimate_pooled(k, n)[..., None]
    per_category = np.where(n > 0, k / np.maximum(n, 1), pooled)
    return (mix * per_category).sum(axis=-1)


def zero_attempt_categories(n: np.ndarray) -> np.ndarray:
    """Number of categories with no attempts, per campaign."""
    return (n == 0).sum(axis=-1)


def _beta_binomial_loglik(k, n, mean, size):
    """Log marginal likelihood per row, up to the binomial coefficients.

    `mean` and `size` (= a + b) have shape (rows, 1).
    """
    a = mean * size
    b = (1.0 - mean) * size
    return (betaln(k + a, n - k + b) - betaln(a, b)).sum(axis=1)


def fit_beta_prior(
    k: np.ndarray,
    n: np.ndarray,
    mean_range=(1e-4, 0.5),
    size_range=(0.5, 1e5),
    coarse=(20, 16),
    zooms: int = 3,
):
    """Empirical Bayes: one Beta(a, b) prior per campaign, by maximum marginal likelihood.

    The beta-binomial likelihood of the per-category counts is maximized over the prior
    mean a/(a+b) and prior size a+b on a log-spaced grid inside the stated ranges, then
    refined by `zooms` rounds of a 5 x 5 grid around the best point, each halving the
    spacing. A fit at the upper size limit means "no visible spread between categories":
    the shrinkage estimate then sits close to the pooled rate.

    Returns (a, b), each of shape (rows,).
    """
    k = np.atleast_2d(k).astype(float)
    n = np.atleast_2d(n).astype(float)
    rows = k.shape[0]
    log_mean = np.linspace(np.log(mean_range[0]), np.log(mean_range[1]), coarse[0])
    log_size = np.linspace(np.log(size_range[0]), np.log(size_range[1]), coarse[1])
    step_mean = log_mean[1] - log_mean[0]
    step_size = log_size[1] - log_size[0]

    best_ll = np.full(rows, -np.inf)
    best_mean = np.full(rows, log_mean[0])
    best_size = np.full(rows, log_size[0])

    def consider(lm, ls):
        nonlocal best_ll, best_mean, best_size
        lm = np.clip(lm, log_mean[0], log_mean[-1])
        ls = np.clip(ls, log_size[0], log_size[-1])
        ll = _beta_binomial_loglik(k, n, np.exp(lm)[:, None], np.exp(ls)[:, None])
        better = ll > best_ll
        best_ll = np.where(better, ll, best_ll)
        best_mean = np.where(better, lm, best_mean)
        best_size = np.where(better, ls, best_size)

    for lm in log_mean:
        for ls in log_size:
            consider(np.full(rows, lm), np.full(rows, ls))

    offsets = (-1.0, -0.5, 0.5, 1.0)
    for _ in range(zooms):
        center_mean, center_size = best_mean.copy(), best_size.copy()
        for dm in (0.0,) + offsets:
            for ds in (0.0,) + offsets:
                if dm == 0.0 and ds == 0.0:
                    continue
                consider(center_mean + dm * step_mean, center_size + ds * step_size)
        step_mean /= 2.0
        step_size /= 2.0

    mean = np.exp(best_mean)
    size = np.exp(best_size)
    return mean * size, (1.0 - mean) * size


def estimate_shrinkage(k: np.ndarray, n: np.ndarray, mix: np.ndarray, prior=None):
    """Mix-weighted estimate with each category shrunk toward a common Beta prior.

    The prior is fitted per campaign by `fit_beta_prior` unless given as (a, b). A
    category with zero attempts gets the prior mean. Returns (estimate, a, b).
    """
    a, b = fit_beta_prior(k, n) if prior is None else prior
    a = np.asarray(a, dtype=float)[..., None]
    b = np.asarray(b, dtype=float)[..., None]
    per_category = (k + a) / (n + a + b)
    return (mix * per_category).sum(axis=-1), a[..., 0], b[..., 0]
