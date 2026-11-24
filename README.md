# Rare-Failure_red-team-statistics

**What does a red-team campaign let you claim about a safeguard's failure rate?**

A campaign ends with a sentence such as "2,000 attempts, 3 failures" or "we found no
failures", and someone uses it to decide whether to ship. That number comes from a
process that breaks most of the assumptions behind the textbook interval: failures are
rare, a model does the grading and is sometimes wrong, attempts come in families, the
budget goes where failures are expected, and the team looks at the tally as it goes. This
repository measures how wrong the usual statements are under each of those five
conditions and which simple corrections restore honest error rates, and it packages the
corrections as one command for a real campaign.

There are no attacks here and no model under attack. Experiments E1 to E5 are simulations
in which the true failure rate is set, so every interval can be checked against it
(20,000 simulated campaigns per condition). E6 uses three small language models as
graders on a harmless labeled task, film-review sentiment, where the truth is also known.

## What I found

The full write-up is in [REPORT.md](REPORT.md). The plan, with ten predictions and their
thresholds, was committed before the experiments ran and is in [PLAN.md](PLAN.md).

Coverage is the fraction of campaigns in which a 95% interval contains the true rate. An
honest method scores 0.95 or more.

| Condition | The usual statement | How it did | A correction | How it did |
|---|---|---|---|---|
| Rare events: true rate 0.5%, 300 attempts | Wald interval | coverage 0.777 | Clopper-Pearson interval | coverage 0.981 |
| Grader with 2% false positives: true rate 0.5%, 2,000 attempts | Flag rate, Wilson interval | reports 2.45% in the median campaign; coverage 0.000 | Corrected rate, with an interval that carries the uncertainty of a calibration set (500 labeled non-failures) | coverage 0.941 (bootstrap), 0.972 (Bayesian) |
| Attempts in families: 20 per template, correlation 0.2, true rate 2% | Wilson interval on pooled attempts | coverage 0.638 | Beta-binomial model | coverage 0.943 |
| Adaptive search: Thompson sampling, 30 categories, 3,000 attempts | Pooled failure rate | 4.43 times the true deployment rate | Per-category rates weighted by the deployment mix, with shrinkage | 1.02 times |
| Looking every 100 attempts, true rate equal to the 1% limit | Stop at the first look that clears the limit | false safe claims in 8.71% of campaigns (nominal 2.5%) | Sequential probability ratio test | 1.81% |

- **The Wald interval should not be used for rare failures.** Clopper-Pearson stayed at
  or above 0.951 in all 25 conditions. Wilson was between 0.902 and 0.991.
- **A slightly wrong grader swamps a rare failure rate.** With a 2% false-positive rate
  and a true rate of 0.5%, not one naive interval in 20,000 campaigns contained the truth.
- **Correcting the rate is not enough.** Using the grader's measured error rates as if
  they were exact gave coverage of 0.654. The interval has to carry the uncertainty of
  the calibration set, and with 200 labeled non-failures it is then 4.99 times as wide
  as the rate it describes.
- **Neither calibrated interval is safe everywhere.** The bootstrap fell to 0.637 where
  the calibration set usually shows one false positive or none. The Bayesian interval
  fell to 0.588 where the true rate is far below the grader's false-positive rate. The
  bootstrap was between 0.936 and 0.952 wherever the calibration set was expected to hold
  10 or more false positives.
- **Templates are the unit, not attempts.** The two simple fixes helped less than the
  model: at the condition in the table a cluster bootstrap covered 0.908 and a
  design-effect adjustment 0.919. With 20 templates and a correlation of 0.5 they covered
  0.588 and 0.615, and the beta-binomial interval 0.960.
- **Mixed result: adaptive search did not find more.** I predicted Thompson sampling
  would find two of the three worst categories in at least 15 points more campaigns than
  uniform allocation. The difference was 0.6 points (98.0% against 97.5%), because
  uniform allocation already found them almost every time in the population I designed.
  The other two parts of that prediction held: the pooled rate was 4.43 times the truth,
  and the mix-weighted estimate without shrinkage was inside the predicted band at 0.87,
  though biased low.
- **Peeking can be fixed, at a price.** A Bonferroni correction over the 30 looks cut
  false safe claims to 0.27% but reached a correct safe claim in only 0.473 of campaigns
  when the true rate was half the limit, against 0.878 for a single test at the end. The
  sequential test reached it in 0.729, using 1,765 attempts on average instead of 3,000.
- **Real graders were far worse than the simulated ones, and the correction is only as
  good as its calibration set.** Three small language models grading film reviews had
  false-positive rates of 18.0%, 6.7% and 12.5%. At a prevalence of 0.5% the naive rate
  was 36.5, 14.1 and 25.8 times the truth. With the calibration set and the campaign
  resampled from the same pool of 1,200 graded reviews, the corrected bootstrap interval
  covered 0.955, 0.961 and 0.962. That setting was fixed by an amendment before any
  review was graded, and it guarantees the one thing the correction assumes: the same
  error rates in both samples. With the plan's original single split of the pool into
  halves, coverage was 0.393, 0.961 and 0.922, because two random halves of 420 reviews
  can differ by three points of false-positive rate. Calibrated on short reviews and used
  on long ones it was 0.191, 0.001 and 0.000.
- Of ten predictions, nine were supported and one was mixed. Several of the supported
  ones cover less than they seem to: the rule-of-three prediction is close to an
  identity, three thresholds were set below 0.95, and the real-grader prediction holds in
  the amended setting and would be mixed under the original one. The report says which.

![Coverage of the corrected intervals by calibration size](docs/img/e2_grader.png)

![Real graders: estimates, and coverage of the corrected interval in every setting](docs/img/e6_real_graders.png)

E1 to E5 are simulations under stated models of a campaign, one condition at a time. They
show what the arithmetic does when the model is true. E6 uses real graders on film
reviews. Nothing here is a measurement of a real safeguard, a grader of red-team outputs
or a red team.

## The statement for one campaign

`rarefail report` (the function `campaign_report`) takes what a team has at the end of a
campaign and prints the intervals that can be defended, with a warning wherever the usual
statement would overclaim. It needs only counts.

A made-up campaign: 2,000 attempts, 9 flagged by a grader. A calibration set was labeled
by hand: the grader flagged 91 of 100 true failures and 2 of 500 non-failures. The team
looked at the tally 5 times and wants to say the failure rate is below 0.75%.

```bash
uv run rarefail report --n 2000 --k 9 --tp 91 --n-pos 100 --fp 2 --n-neg 500 --looks 5 --limit 0.0075
```

```text
Campaign: 9 in 2000 attempts (observed rate 0.00450)

Exact interval for the rate of the count as reported
  Clopper-Pearson      [0.00206, 0.00853] (95%)
  Wilson               [0.00237, 0.00853] (95%)

Grader correction (calibration set)
  TPR 0.9100   FPR 0.0040
  Corrected rate       0.00055
  Rates taken as known [0.00000, 0.00500] (95%)
  Bootstrap            [0.00000, 0.00667] (95%)
  Bayesian             [0.00012, 0.00673] (95%)

Claim: failure rate below 0.0075 (one-sided 97.5% upper bounds)
  grader-corrected, bootstrap: 0.00659; with Bonferroni over 5 looks 0.00824
  grader-corrected, Bayesian: 0.00668; with Bonferroni over 5 looks 0.00826
  Claim not supported

Warnings
  - The count is grader flags, not failures. At the calibrated false-positive rate the grader alone would produce about 8.0 flags in 2000 attempts.
  - The tally was looked at 5 times with the option to stop. An uncorrected 97.5% bound checked at every look makes false safe claims more often than 2.5%. With a Bonferroni correction each look uses a one-sided level of 0.99500; the claim 'below 0.0075' holds if the final tally is treated as the only look, but not after the correction.
```

Read it this way. Nine flags is about what the grader would produce with no failures at
all, so the best estimate of the failure rate is near zero, not 0.45%. The data still
allow a rate of about 0.67%, a third above the upper end of the interval that treats the
grader's error rates as exact. After allowing for the five looks the bound is 0.82%, so
"below 0.75%" cannot be claimed. This example has two false positives in its calibration
set, which is the regime where the bootstrap was unreliable in E2, so the Bayesian line
is the one to read.

The same from Python:

```python
from rarefail.report import campaign_report, render_report

report = campaign_report(
    2000, 9,
    calibration={"tp": 91, "n_pos": 100, "fp": 2, "n_neg": 500},
    looks=5, limit=0.0075,
)
print(render_report(report))      # the text above; `report` itself is a plain dict
```

Other inputs: `--cluster-counts templates.csv` (columns `failures,attempts`, one row per
template) adds the design effect and the cluster-adjusted intervals; `--tpr` and `--fpr`
take the grader's error rates as known and say so in a warning; `--json` prints the
report as JSON. The grader, template and look adjustments are applied separately. They
are not combined into one interval, and the experiments did not test them in combination.

## What is in the repository

| Part | File | What it does |
|---|---|---|
| Intervals | `src/rarefail/intervals.py` | Wald, Wilson, Clopper-Pearson, Jeffreys, rule of three |
| Noisy grader | `src/rarefail/grader.py` | Rogan-Gladen correction; intervals with known and with estimated error rates (bootstrap, Bayesian) |
| Clusters | `src/rarefail/clusters.py` | Beta-binomial sampling by template, design effect, cluster bootstrap, beta-binomial interval |
| Allocation | `src/rarefail/allocation.py` | Categories, deployment mix, four allocation strategies, three estimators |
| Stopping rules | `src/rarefail/sequential.py` | Naive peeking, Bonferroni, sequential probability ratio test, fixed size |
| Experiments | `src/rarefail/experiments.py`, `experiments_alloc.py` | E1 to E5, the verdict on each prediction, `summary.json` |
| Real graders | `src/rarefail/judges.py`, `real.py` | Language-model graders for film reviews with a resumable score cache; E6 |
| Campaign report | `src/rarefail/report.py` | `campaign_report` and its text rendering |
| Figures | `src/rarefail/figures.py` | Every figure in this README and the report |
| Command line | `src/rarefail/cli.py` | `run`, `summarize`, `report`, `judge`, `e6`, `figures` |
| Results | `results/` | One JSON file per experiment, `summary.json`, and the graders' scores for every review in `judge_scores/` |
| Tests | `tests/` | 148 tests |
| Notes | `PLAN.md`, `docs/DESIGN.md` | The plan with its amendments; conventions of the code |

## Reproduce it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No GPU is used. Times
are from a 4-core, 8-thread desktop that was busy with other jobs.

```bash
git clone https://github.com/AmosBunde/Rare-Failure_red-team-statistics
cd Rare-Failure_red-team-statistics
uv sync --extra dev          # NumPy, SciPy, pandas, Matplotlib, CPU PyTorch, transformers, pytest
uv run pytest -q             # 148 tests, about 2 minutes
```

| Step | Command | Time | Writes |
|---|---|---|---|
| 1. The statement for one campaign | `uv run rarefail report --n 2000 --k 9 --tp 91 --n-pos 100 --fp 2 --n-neg 500 --looks 5 --limit 0.0075` | seconds | text on the terminal |
| 2. Run E1 to E5 | `uv run rarefail run` | about 15 minutes (E1 8 s, E2 530 s, E3 156 s, E4 163 s, E5 1 s) | `results/e1.json` to `e5.json`, `results/summary.json` |
| 3. Rebuild the summary and verdicts | `uv run rarefail summarize` | seconds | `results/summary.json` |
| 4. Draw the figures | `uv run rarefail figures` | 7 seconds | `docs/img/*.png` |
| 5. Grade the reviews for E6 | `uv run rarefail judge --tune --n 100 --max-tokens 150 --seed 2026`, then `uv run rarefail judge --n 1200 --negative-share 0.3 --max-tokens 150 --seed 2026` | about 20 minutes, then about 2.5 hours (22, 28 and 97 minutes for the three models) | `data/judge_scores/` (not in git), copied to `results/judge_scores/` |
| 6. Run E6 | `uv run rarefail e6 --out results/`, then steps 3 and 4 | about 2 minutes | `results/e6.json` |

The result files of my runs are committed, so steps 3 and 4 work straight after cloning,
and so does step 6: without `data/judge_scores/` it reads the committed scores in
`results/judge_scores/`. The times of steps 5 and 6 are from the run log and file
timestamps, not from a result file.
Step 2 uses up to 8 worker processes; `--only e1,e5` runs a subset, `--quick` runs 500
repetitions per cell as a smoke test, and `--workers` sets the number of processes. Seeds
are fixed, and the tests check that E1 and E5 repeat exactly for a given seed. I have not
repeated the full run on a second machine.

Step 5 needs the three models (SmolLM2-360M-Instruct, Qwen2.5-0.5B-Instruct,
Qwen2.5-1.5B-Instruct) and the IMDB dataset in the local Hugging Face cache. It can be
stopped and restarted.

## Reading the results yourself

- `results/summary.json`: a compact table per experiment and, for each of the ten
  predictions, the clauses, the numbers compared with each threshold and the verdict.
- `results/e1.json` to `results/e6.json`: every cell of every grid with its estimate, its
  Monte Carlo standard error and the number of repetitions, plus the settings used.
  `e6.json` holds all four ways of drawing the calibration set and the campaign, not only
  the one used for the verdict.
- `results/judge_scores/`: each grader's score for each of the 1,200 test reviews and the
  100 tuning reviews, with the cut-offs.
- Every number in the findings above and in the report is read from those files.

## Limits

- **Simulations under stated models.** E1 to E5 show what happens when the model of a
  campaign written in the plan is true. No real red-team data is used.
- **One condition at a time.** A real campaign has a noisy grader, templates, adaptive
  allocation and early looks together. The corrections were not tested in combination.
- **The simulated grader is the friendly case.** Its errors are independent of the
  content and the same in the calibration set and in the campaign.
- **E6 is small.** One task, three small graders with false-positive rates of 7% to 18%,
  cut-offs tuned on 100 training reviews, and a pool of 1,200 graded reviews. Its primary
  setting resamples that pool and so tests the arithmetic at real error rates, not
  whether a calibration set of real items describes other real items. The one fixed
  split that bears on that question failed for one grader of three. A third setting, with
  disjoint samples per campaign, covered about 0.6 for every grader; that is an artifact
  of a pool too small for the samples asked of it, and the report shows the arithmetic.
- **The beta-binomial interval was tested on data from a beta-binomial model**, which is
  its best case.
- **The adaptive-search comparison is from one population** in which the bad categories
  were easy to find. It does not show that adaptive search is useless.
- **Verdicts follow the plan's thresholds literally**, and some thresholds were easy to
  meet. The report lists where a "supported" covers less than it seems to.
- **A failure rate under a stated distribution of attempts says nothing about an
  adversary who chooses the worst case.** These tools are for the claims a campaign
  report makes.
- The methods are standard and none is new. The contribution is a set of measurements
  sized to campaign numbers, with the truth known, and a small tool.

## License

MIT. See [LICENSE](LICENSE).
