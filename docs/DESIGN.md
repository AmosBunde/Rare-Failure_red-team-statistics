# Design and interfaces

## Package layout

```
src/rarefail/
  intervals.py    binomial intervals: wald, wilson, clopper_pearson, jeffreys, rule_of_three
  grader.py       noisy-grader model, Rogan-Gladen correction, intervals with known and
                  with estimated error rates (bootstrap, Bayesian)
  clusters.py     beta-binomial sampling by template, design effect, cluster bootstrap,
                  beta-binomial interval
  allocation.py   categories, deployment mix, allocation strategies, estimators
  sequential.py   stopping rules: naive peeking, Bonferroni, SPRT, fixed size
  simulate.py     shared Monte Carlo runner: seeds, repetition, coverage and width tables
  experiments.py  E1 to E5 (simulation) -> results/*.json
  judges.py       language-model grader for film reviews, resumable score cache
  real.py         E6: campaigns resampled from graded reviews -> results/e6.json
  report.py       `campaign_report(...)`: the honest statement for one real campaign
  figures.py      plots from results/*.json into docs/img/
  cli.py          `rarefail run | summarize | judge | e6 | figures | report`
tests/
results/          one json per experiment, summary.json
```

## Conventions

- Every interval function has the signature `f(k, n, level=0.95) -> (lo, hi)` and accepts
  NumPy arrays for `k` so that 20,000 simulated campaigns are scored in one call.
- Every experiment takes a `seed` and a `reps` argument, is deterministic given them, and
  writes `results/<name>.json` with: the grid, and for each cell the estimate, its Monte
  Carlo standard error and the number of repetitions.
- `results/summary.json` holds a compact table per experiment and a `predictions` block:
  for each of the ten predictions in PLAN.md, the numbers used and a verdict of
  `supported`, `not supported` or `mixed`, following the wording in PLAN.md literally.
- `--quick` runs every experiment with 500 repetitions for tests and smoke runs.
- Simulation code is vectorized NumPy; nothing in E1 to E5 needs more than a few minutes
  on eight cores.

## Ownership while the code is being written

- Core statistics and E1, E2, E3, E5: intervals.py, grader.py, clusters.py, sequential.py,
  simulate.py, experiments.py (E1, E2, E3, E5), report.py, cli.py, and their tests.
- Allocation, real graders, figures: allocation.py, judges.py, real.py, figures.py,
  `experiments_alloc.py` (E4, merged into the runner later), and their tests.
