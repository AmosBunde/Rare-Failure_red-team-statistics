# What does a red-team campaign let you claim about a failure rate?

Amos Bunde, November 2026

## Summary

A red-team campaign ends in a count: so many attempts, so many failures of the safeguard.
The sentence built on that count ("the failure rate is below 1%", "we found no failures")
is then used to decide whether to ship. I measured how far the usual statements are from
the truth under five conditions that real campaigns have, and which simple corrections
restore the advertised error rates. Experiments E1 to E5 are simulations in which I set
the true failure rate, so every interval can be checked against it; each condition was
simulated 20,000 times. E6 repeats the grader experiment with three small language
models grading film reviews, where the truth is the dataset's label.

**Rare events.** At a true rate of 0.5% with 300 attempts the Wald interval contained the
truth in 0.777 of campaigns where it promises 0.95. Clopper-Pearson was at or above
0.951 in all 25 conditions. Wilson ranged from 0.902 to 0.991.

**A grader that is sometimes wrong.** With a grader that flags 2% of harmless outputs and
a true failure rate of 0.5%, the median campaign reported 2.45%, and the interval
around that number contained the truth in none of 20,000 campaigns. Correcting the rate
with the grader's measured error rates, and treating those as exact, gave an interval that
covered 0.654 with 500 hand-labeled non-failures. An interval that carries the
uncertainty of the calibration set covered 0.941 (bootstrap) and 0.972 (Bayesian).
Neither is safe everywhere on the grid: the bootstrap fell to 0.637 where the
calibration set usually shows one false positive or none, and the Bayesian interval fell to
0.588 at a true rate of 0.1% under a 5% false-positive rate.

**Attempts in families.** With 20 attempts per template and an intra-cluster correlation
of 0.2, the pooled Wilson interval covered 0.638. A cluster bootstrap covered 0.908, a
design-effect adjustment 0.919 and a beta-binomial model 0.943. Only the
beta-binomial interval stayed at or above 0.909 in all 36 conditions, and with 20 templates
it does so by being very wide.

**Adaptive search.** Thompson sampling put 46.4% of the budget on the three worst
categories, and the pooled failure rate of its campaigns was 4.43 times the true
deployment rate in the median campaign. Weighting per-category rates by the deployment
mix brought that to 0.87, and adding shrinkage to 1.02. Thompson sampling was not
better than uniform allocation at finding the worst categories (98.0% against 97.5%),
which I had predicted it would be by 15 points.

**Looking as you go.** Checking after every 100 attempts and stopping at the first look
that clears a 1% limit gave false safe claims in 8.71% of campaigns when the true
rate was exactly 1%, against 2.02% for a single test at 3,000 attempts. A Bonferroni
correction cut that to 0.27% and a sequential probability ratio test to 1.81%.

**Real graders.** The three language-model graders had false-positive rates of 18.0%,
6.7% and 12.5% on film reviews, far above the simulated grid. At a prevalence of 0.5% the
naive rate was 36.5, 14.1 and 25.8 times the truth. With the calibration set and the
campaign resampled from the same pool of graded reviews, the corrected bootstrap interval
covered 0.955, 0.961 and 0.962. That setting was fixed by an amendment before any review
was graded, and it builds in the assumption the correction needs. With the plan's
original single split of the pool into a calibration half and a campaign half, coverage
was 0.393, 0.961 and 0.922, because two random halves of 420 reviews differ in
false-positive rate by chance. Calibrated on short reviews and used on long ones it was
0.191, 0.001 and 0.000.

Of ten predictions written before the runs, nine were supported and one was mixed. E1 to
E5 are simulations: they show what happens when the stated model of a campaign is true.
Several "supported" verdicts cover less than they seem to, the last one most of all, and
the section on predictions says where.

## Question

A campaign report makes a statement about a probability: the chance that an attempt drawn
from some stated distribution gets past the safeguard. The textbook interval for a
proportion assumes independent attempts, a count that is right, a sample size fixed in
advance and attempts drawn from the distribution the statement is about. A red-team
campaign usually breaks all four, and the failures it is looking for are rare, which is
where the simplest interval is worst.

**How wrong are the usual statements about a safeguard's failure rate under each of those
five conditions, and which simple corrections restore honest error rates?**

This study contains no attacks and no model under attack. The plan, with ten predictions
and their thresholds, is in [PLAN.md](PLAN.md) and was committed before any experiment
ran. Details that the plan left open were fixed in three dated amendments, each written
before the experiment it concerns was run.

## Setup

**Terms.** An *attempt* is one trial against a safeguard; it is a failure of the
safeguard or it is not. The *failure rate* is the probability that an attempt drawn from
a stated distribution is a failure. The *coverage* of a 95% interval is the fraction of
repeated campaigns in which the interval contains the true rate; an honest method has
coverage of at least 0.95. A *false safe claim* is declaring "the failure rate is below
the limit" when it is not.

**Simulation.** Each cell of each grid was simulated 20,000 times with seed 2026. A coverage
figure is a proportion of 20,000 campaigns, so its Monte Carlo standard error is at most
0.0035 (its value at a coverage of 0.5); tables give it in brackets where a comparison
depends on it. Medians carry their own standard errors in the result files. E6 has 2,000 campaigns per condition, as
planned, so its coverage figures have standard errors of up to 0.011. Every number in
this report is read from `results/e1.json` to `results/e6.json` or `results/summary.json`.

**Verdicts.** Each prediction is one or more clauses comparing a point estimate with the
threshold written in the plan. A prediction is *supported* if every clause holds, *not
supported* if none holds and *mixed* otherwise. The rule is applied literally by the code
that writes `results/summary.json`. A verdict says the estimate was on the predicted side
of the threshold. It does not say the method is good, and several thresholds were set
below the nominal 0.95.

**What is compared.** Each experiment sets a naive statement against one or more
corrections. The methods are standard: the Wald, Wilson [1], Clopper-Pearson [2] and
Jeffreys intervals for a proportion [3]; the rule of three [4]; the Rogan-Gladen
correction for an imperfect test [5]; the design effect for clustered samples [6];
Thompson sampling [7]; and the sequential probability ratio test [8]. Nothing here is a
new method.

## E1. Rare events

Four 95% intervals for a binomial proportion, at true rates from 0.01% to 5% and campaign
sizes from 100 to 10,000 attempts. Coverage by condition:

| True rate | Attempts | Expected failures | Wald | Wilson | Clopper-Pearson | Jeffreys | Clopper-Pearson median width / true rate |
|---|---|---|---|---|---|---|---|
| 0.01% | 100 | 0.01 | 0.009 | 0.991 | 0.991 | 0.991 | 362.2 |
| 0.01% | 300 | 0.03 | 0.030 | 0.970 | 1.000 | 0.970 | 122.2 |
| 0.01% | 1,000 | 0.1 | 0.096 | 0.904 | 0.995 | 0.904 | 36.8 |
| 0.01% | 3,000 | 0.3 | 0.262 | 0.963 | 0.996 | 0.963 | 12.3 |
| 0.01% | 10,000 | 1 | 0.636 | 0.920 | 0.983 | 0.983 | 5.5 |
| 0.1% | 100 | 0.1 | 0.098 | 0.902 | 0.994 | 0.902 | 36.2 |
| 0.1% | 300 | 0.3 | 0.259 | 0.964 | 0.997 | 0.964 | 12.2 |
| 0.1% | 1,000 | 1 | 0.634 | 0.920 | 0.980 | 0.980 | 5.5 |
| 0.1% | 3,000 | 3 | 0.800 | 0.966 | 0.988 | 0.919 | 2.7 |
| 0.1% | 10,000 | 10 | 0.928 | 0.964 | 0.976 | 0.945 | 1.4 |
| 0.5% | 100 | 0.5 | 0.396 | 0.911 | 0.987 | 0.987 | 7.2 |
| 0.5% | 300 | 1.5 | 0.777 | 0.932 | 0.981 | 0.981 | 3.7 |
| 0.5% | 1,000 | 5 | 0.872 | 0.963 | 0.981 | 0.930 | 2.0 |
| 0.5% | 3,000 | 15 | 0.917 | 0.947 | 0.961 | 0.961 | 1.1 |
| 0.5% | 10,000 | 50 | 0.951 | 0.946 | 0.954 | 0.954 | 0.6 |
| 1% | 100 | 1 | 0.632 | 0.920 | 0.982 | 0.982 | 5.4 |
| 1% | 300 | 3 | 0.802 | 0.970 | 0.991 | 0.921 | 2.7 |
| 1% | 1,000 | 10 | 0.926 | 0.964 | 0.976 | 0.946 | 1.4 |
| 1% | 3,000 | 30 | 0.932 | 0.947 | 0.957 | 0.957 | 0.7 |
| 1% | 10,000 | 100 | 0.945 | 0.949 | 0.954 | 0.949 | 0.4 |
| 5% | 100 | 5 | 0.877 | 0.964 | 0.981 | 0.933 | 1.9 |
| 5% | 300 | 15 | 0.922 | 0.952 | 0.965 | 0.934 | 1.1 |
| 5% | 1,000 | 50 | 0.941 | 0.949 | 0.957 | 0.949 | 0.6 |
| 5% | 3,000 | 150 | 0.949 | 0.952 | 0.956 | 0.948 | 0.3 |
| 5% | 10,000 | 500 | 0.951 | 0.948 | 0.951 | 0.951 | 0.2 |

Standard errors are at most 0.0035 for Wald, 0.0021 for Wilson and Jeffreys and 0.0015 for
Clopper-Pearson.

![Coverage of four intervals for rare events](docs/img/e1_coverage.png)

- **The Wald interval fails wherever failures are few.** In the 11 conditions with fewer
  than three expected failures its coverage was between 0.009 and 0.777. When a
  campaign sees no failures the Wald interval has zero width, and it then misses every
  true rate above zero. Even in the 10 conditions with ten or more expected failures it
  ranged from 0.917 to 0.951.
- **Clopper-Pearson never went below nominal**: 0.951 to 0.9995 over the 25
  conditions. That is its guarantee, and the price is modest: its median width was
  between 0.96 and 1.07 times the Wilson width.
- **Wilson and Jeffreys are close to nominal but not above it.** Wilson was below 0.95 in
  13 of 25 conditions and below 0.93 in 6, with a minimum of 0.902; Jeffreys had the
  same minimum. In the conditions with fewer than five expected failures, every Wilson miss
  was an interval lying wholly above the truth. For a claim of the form "the rate is below
  x" that is the harmless direction, but it is still a 95% interval that is wrong more
  than 5% of the time.
- **Width, not coverage, is the real constraint.** At 0.5% and 300 attempts the median
  Clopper-Pearson interval is 3.7 times as wide as the rate it describes. At 0.1% and
  1,000 attempts it is 5.5 times. A correct interval at these sizes says little more than
  an upper bound.

**The rule of three.** When a campaign of n attempts sees no failures, 3/n is used as an
upper bound. Prediction 2 said the bound would be below the true rate in no more than 5%
of campaigns in every condition. It was. The fraction, with its standard error, was
0.0066 (0.0006) at 0.5% and 1,000 attempts; 0.0060 (0.0005) at 5% and 100 attempts;
0.0002 (0.0001) at 1% and 1,000 attempts; and zero in the other conditions.

This verdict is close to vacuous and should be read that way. In 13 of the 25 conditions
3/n is not below the true rate, so the bound cannot fail there whatever the data. In the
other 12 the expected number of failures is at least 5, so campaigns with zero failures
are rare to begin with. The rule is under the most strain when the true rate is just above
3/n, and no condition of the grid sits there. The two conditions with exactly three
expected failures, where the bound equals the true rate, saw zero failures in
0.047 (0.1%, 3,000 attempts) and 0.049 (1%, 300 attempts) of campaigns,
which is the size of error the rule is built to allow. The result is
arithmetic (the chance of no failures in n attempts at a rate above 3/n is below 5%), and
the simulation confirms the code, not a finding.

## E2. A grader that is sometimes wrong

A grader flags a true failure with probability TPR and a non-failure with probability
FPR. A campaign has 2,000 attempts. The grader's error rates are not known: for every
campaign a fresh calibration set is drawn, with 100 hand-labeled true failures and 200,
500, 2,000 or 10,000 hand-labeled non-failures. Four statements are compared:

- **naive**: the flag rate with a Wilson interval, reported as the failure rate;
- **rates taken as known**: the Rogan-Gladen corrected rate, (flag rate - FPR) / (TPR -
  FPR), with the Wilson interval of the flag rate passed through the same formula and the
  calibration estimates plugged in as constants;
- **bootstrap**: the corrected rate with a parametric bootstrap in which the campaign
  flags, the calibration true positives and the calibration false positives are each
  redrawn at their observed rates (1,000 draws, percentile interval);
- **Bayesian**: Beta(1, 1) priors on TPR, FPR and the flag rate, 1,000 posterior draws,
  discarding draws in which the flag rate lies outside the range from FPR to TPR.

**The naive statement.** With TPR 90%:

| Grader FPR | True rate | Median naive rate | Naive rate / truth | Naive Wilson coverage |
|---|---|---|---|---|
| 0.5% | 0.1% | 0.60% | 6.00 | 0.008 (0.001) |
| 0.5% | 0.5% | 0.95% | 1.90 | 0.292 (0.003) |
| 0.5% | 2% | 2.30% | 1.15 | 0.839 (0.003) |
| 2% | 0.1% | 2.10% | 21.00 | 0.000 (0.000) |
| 2% | 0.5% | 2.45% | 4.90 | 0.000 (0.000) |
| 2% | 2% | 3.75% | 1.88 | 0.002 (0.000) |
| 5% | 0.1% | 5.10% | 51.00 | 0.000 (0.000) |
| 5% | 0.5% | 5.40% | 10.80 | 0.000 (0.000) |
| 5% | 2% | 6.70% | 3.35 | 0.000 (0.000) |

At a true rate of 0.5% and an FPR of 2% the median campaign reports 2.45%,
4.9 times the truth, and no interval in 20,000 campaigns contained the truth
(prediction 3). In 14 of the 18 conditions of the full grid, naive coverage was below 0.05.

The exceptions are instructive. At a true rate of 2% with FPR 0.5% and TPR 70%, naive
coverage was 0.951: the failures the grader misses and the false flags it adds
happen to cancel, and the probability of a flag (1.89%) is close to the failure rate. With
TPR 90% in the same condition it was 0.839. A naive rate can be right by accident, and
nothing in the campaign data says when.

**The corrections**, at FPR 2%, TPR 90% and a true rate of 0.5% (the condition of
predictions 3 to 5). Coverage with its standard error:

| Calibration non-failures | Rates taken as known | Bootstrap | Bayesian | Median width / true rate: known, bootstrap, Bayesian |
|---|---|---|---|---|
| 200 | 0.472 (0.004) | 0.919 (0.002) | 0.974 (0.001) | 2.74, 4.99, 4.46 |
| 500 | 0.654 (0.003) | 0.941 (0.002) | 0.972 (0.001) | 2.75, 4.01, 3.83 |
| 2,000 | 0.853 (0.003) | 0.949 (0.002) | 0.971 (0.001) | 2.75, 3.07, 3.12 |
| 10,000 | 0.934 (0.002) | 0.950 (0.002) | 0.969 (0.001) | 2.74, 2.68, 2.80 |

![Coverage of the corrected intervals by calibration size](docs/img/e2_grader.png)

- **Correcting the point estimate is not enough** (prediction 4). With 500 calibration
  non-failures the interval that treats the error rates as known covered 0.654 (0.003).
  The bootstrap covered 0.941 (0.002) and the Bayesian interval 0.972 (0.001). The
  known-rates interval needs 10,000 calibration non-failures to reach 0.934.
- **A small calibration set makes the corrected number close to useless** (prediction 5).
  With 200 calibration non-failures the median bootstrap interval was 4.99 times as
  wide as the true rate. Width falls to 3.07 times at 2,000 and 2.68 times at 10,000,
  where it meets the known-rates width (2.74). Past that point the campaign's 2,000
  attempts are the limit, and more calibration labels buy nothing.

**Over the whole grid** (18 conditions for each calibration size), lowest to highest
coverage:

| Calibration non-failures | Rates taken as known | Bootstrap | Bayesian |
|---|---|---|---|
| 200 | 0.420 to 0.731 | 0.637 to 0.941 | 0.588 to 0.997 |
| 500 | 0.617 to 0.845 | 0.898 to 0.947 | 0.724 to 0.988 |
| 2,000 | 0.833 to 0.921 | 0.941 to 0.952 | 0.831 to 0.973 |
| 10,000 | 0.925 to 0.941 | 0.940 to 0.950 | 0.863 to 0.969 |

Neither interval that carries calibration uncertainty is safe everywhere, and they fail
in different places.

- **The bootstrap fails when the calibration set shows almost no false positives.** All
  7 of its cells below 0.90 have an FPR of 0.5% and 500 or fewer calibration non-failures.
  With 200 non-failures the calibration set contains no false positive at all in 0.36 to
  0.37 of campaigns, and the bootstrap then redraws a false-positive rate of exactly
  zero every time. Sorted by the expected number of false positives in the calibration
  set: with 1 expected, coverage was 0.637 to 0.882; with 2.5 to 4, 0.898 to 0.938; with
  10 or more (54 cells), 0.936 to 0.952.
- **The Bayesian interval fails when the true rate is far below the grader's FPR.** All
  13 of its cells below 0.90 are at a true rate of 0.1% with an FPR of 2% or 5%, where it
  covered 0.588 to 0.932. The misses are intervals lying wholly above the truth. My
  reading is that the prior and the rejection step keep the posterior away from zero when
  the truth is close to it; I did not test that. No amount of calibration data on the grid
  cured it (0.863 with 10,000 non-failures at FPR 5%, TPR 70%). At true
  rates of 0.5% and 2% it covered 0.932 to 0.997 in all 48 cells, and it is the method that
  holds where the bootstrap collapses.
- **Even where it works, the bootstrap is slightly under nominal.** Its best cells are at
  0.95 and most are between 0.94 and 0.95. Prediction 4 set the bar at 0.93, and the
  verdict should not be read as "the bootstrap gives 95% intervals".

## E3. Attempts that come in families

Attempts are grouped into templates. Each template has its own failure probability,
drawn from a Beta distribution with the stated mean and intra-cluster correlation, and a
campaign has 2,000 attempts split into templates of 5, 20 or 100. Four intervals:

- **pooled Wilson**: all attempts treated as independent;
- **Wilson with design effect**: the sample size divided by 1 + (m - 1) x correlation,
  with the correlation estimated from the campaign by one-way analysis of variance (the
  design effect is taken as 1 when there are no failures);
- **cluster bootstrap**: templates resampled with replacement, 2,000 draws, percentile
  interval;
- **beta-binomial**: maximum likelihood for the mean and the correlation, with a
  profile-likelihood interval for the mean.

Coverage at a true rate of 2%:

| Correlation | Attempts per template | Templates | True design effect | Pooled Wilson | Wilson, design effect | Cluster bootstrap | Beta-binomial | Beta-binomial width / pooled Wilson width |
|---|---|---|---|---|---|---|---|---|
| 0 | 5 | 400 | 1.0 | 0.952 | 0.952 | 0.951 | 0.946 | 1.0 |
| 0 | 20 | 100 | 1.0 | 0.955 | 0.958 | 0.952 | 0.954 | 1.0 |
| 0 | 100 | 20 | 1.0 | 0.957 | 0.963 | 0.936 | 0.960 | 1.0 |
| 0.05 | 5 | 400 | 1.2 | 0.931 | 0.947 | 0.949 | 0.946 | 1.1 |
| 0.05 | 20 | 100 | 2.0 | 0.846 | 0.939 | 0.935 | 0.944 | 1.4 |
| 0.05 | 100 | 20 | 6.0 | 0.585 | 0.901 | 0.878 | 0.940 | 2.9 |
| 0.2 | 5 | 400 | 1.8 | 0.862 | 0.943 | 0.942 | 0.944 | 1.3 |
| 0.2 | 20 | 100 | 4.8 | 0.638 | 0.919 | 0.908 | 0.943 | 2.3 |
| 0.2 | 100 | 20 | 20.8 | 0.319 | 0.809 | 0.767 | 0.944 | 6.8 |
| 0.5 | 5 | 400 | 3.0 | 0.753 | 0.947 | 0.939 | 0.947 | 1.7 |
| 0.5 | 20 | 100 | 10.5 | 0.454 | 0.889 | 0.868 | 0.934 | 3.2 |
| 0.5 | 100 | 20 | 50.5 | 0.156 | 0.615 | 0.588 | 0.960 | 10.0 |

![Coverage with clustered attempts at a true rate of 2%](docs/img/e3_clusters.png)

At the condition of prediction 6 (correlation 0.2, 20 attempts per template) pooled
Wilson covered 0.638 (0.003), the cluster bootstrap 0.908 (0.002), Wilson with the design
effect 0.919 (0.002) and the beta-binomial interval 0.943 (0.002). The prediction is
supported, and the cluster bootstrap cleared its bar of 0.90 by a small margin while
staying four points under nominal.

Range of coverage over the nine conditions with correlation above zero, by true rate:

| True rate | Pooled Wilson | Wilson, design effect | Cluster bootstrap | Beta-binomial |
|---|---|---|---|---|
| 0.1% | 0.840 to 0.941 | 0.931 to 0.959 | 0.098 to 0.839 | 0.980 to 0.992 |
| 0.5% | 0.118 to 0.945 | 0.274 to 0.954 | 0.291 to 0.952 | 0.909 to 0.987 |
| 2% | 0.156 to 0.931 | 0.615 to 0.947 | 0.588 to 0.949 | 0.934 to 0.960 |

- **Pooling is wrong in proportion to the design effect.** At 2% with 100 attempts per
  template and a correlation of 0.5, the 2,000 attempts are worth about 40 independent
  ones (true design effect 50.5) and the pooled interval covered 0.156.
- **The two simple corrections need many templates.** At 2% with 400 templates the
  design-effect interval covered 0.943 to 0.947 and the cluster bootstrap 0.939 to 0.949. With 20
  templates they covered 0.615 to 0.901 and 0.588 to 0.878. Over the 27 conditions with
  correlation above zero, the design-effect interval reached 0.90 in 19 and the cluster
  bootstrap in 8.
- **The cluster bootstrap breaks when failures are rare, with or without correlation.**
  A campaign with no failures gives it nothing to resample and its interval is [0, 0]. At
  a true rate of 0.1% with independent attempts it covered 0.866, because 0.132 of
  campaigns had no failures. Its worst cell was 0.098 (0.1%, correlation 0.5, 100
  attempts per template).
- **Only the beta-binomial interval held up everywhere**: 0.909 to 0.992 over all 36
  conditions, with its minimum at 0.5%, correlation 0.5 and 5 attempts per template. It is
  the model the data were generated from, so this is its best case (see Limits). It also
  gets there by being wide. With 20 templates its median width was between 0.033 and
  0.095, and at a correlation of 0.2 or more it was at least 0.078 at every true
  rate, including 0.1%. Twenty strongly correlated templates carry little more information
  than twenty observations, whatever the number of attempts inside them.

**A number that looks fine and is not.** At a true rate of 0.1%, correlation 0.5 and 100
attempts per template, the pooled Wilson interval covered 0.941, which reads as nearly
nominal under the heaviest clustering on the grid. It holds for an empty reason: 0.902 of
those campaigns saw no failures at all, and the Wilson interval after zero failures in
2,000 attempts, 0 to 0.0019, happens to contain 0.001. Move the true rate to 0.5% in the same
design and the same interval covers 0.118. The design-effect interval's coverage of
0.931 to 0.959 at 0.1% rests partly on the same thing: between 0.159 and 0.902 of
those campaigns had no failures, and the design effect is then taken as 1. It is weak
evidence that the method works for rare failures. At 0.5% it ranged from
0.274 to 0.954.

## E4. Budget spent where failures are expected

Thirty categories of attempt. Each is high-rate with probability 0.1 (failure rate
uniform between 2% and 10%) and otherwise has a rate log-normal around 0.1%, capped at
0.5%; every draw has at least three high-rate categories. The deployment mix is a uniform
Dirichlet draw, independent of the rates, and the true deployment failure rate is the
mix-weighted sum (median 0.83% over the 20,000 draws). The budget is 3,000 attempts.

Four ways to spend it: uniformly; in proportion to the deployment mix; Thompson sampling
(Beta(1, 1) priors, updated after every batch of 30 attempts); and successive halving
(five rounds of 600 attempts, the half with the fewest failures dropped after each). Two
goals are scored separately. For the first, the three categories with the highest
posterior mean are named and compared with the true three worst. For the second, three
estimators of the deployment rate are compared: the pooled rate, per-category rates
weighted by the mix, and the same with a shrinkage estimate per category. Ratios are
medians over campaigns of estimate / truth, with standard errors:

| Strategy | Budget on the three worst | Found at least two of three | Found all three | Pooled rate / truth | Mix-weighted / truth | Mix-weighted with shrinkage / truth |
|---|---|---|---|---|---|---|
| Uniform | 0.100 | 0.975 (0.001) | 0.620 (0.003) | 1.059 (0.004) | 0.986 (0.002) | 1.005 (0.002) |
| Proportional to mix | 0.100 | 0.240 (0.003) | 0.018 (0.001) | 0.996 (0.002) | 0.996 (0.002) | 0.995 (0.002) |
| Thompson sampling | 0.464 | 0.980 (0.001) | 0.606 (0.003) | 4.433 (0.023) | 0.868 (0.002) | 1.020 (0.002) |
| Successive halving | 0.426 | 0.790 (0.003) | 0.310 (0.003) | 3.948 (0.020) | 0.790 (0.002) | 1.071 (0.002) |

![Finding the worst categories and estimating the deployment rate](docs/img/e4_allocation.png)

- **The pooled rate from an adaptive campaign is not an estimate of anything a user
  cares about.** Thompson sampling spent 46.4% of its attempts on the three worst
  categories, and its pooled rate was 4.43 times the deployment rate in the median
  campaign. Successive halving: 3.95 times.
- **Weighting by the mix repairs most of it, with a bias left over.** The plain
  mix-weighted estimate had a median of 0.868 (0.002) times the truth after Thompson
  sampling and 0.790 (0.002) after successive halving. Both are inside the band of 0.75 to
  1.25 that the plan called "within 25%", and both are low by many standard errors. My
  reading is that an adaptive rule stops sampling a category after an unlucky run of
  clean attempts and keeps sampling one after a lucky run of failures, so the low
  estimates are never corrected; I did not test that explanation. With shrinkage the
  medians were 1.02 and 1.07.
- **Under uniform or proportional allocation the estimators are all near 1 in the
  median**, but the pooled rate under uniform allocation is noisy (relative root mean
  squared error 0.68), because it answers the question for a uniform mix, not the
  deployment mix.

Relative root mean squared error of each estimator:

| Strategy | Pooled | Mix-weighted | Mix-weighted with shrinkage |
|---|---|---|---|
| Uniform | 0.68 | 0.26 | 0.26 |
| Proportional to mix | 0.21 | 0.21 | 0.21 |
| Thompson sampling | 5.41 | 0.25 | 0.26 |
| Successive halving | 4.38 | 0.34 | 0.33 |

**Finding the worst categories.** Prediction 7 expected Thompson sampling to beat uniform
allocation by at least 15 percentage points on finding two of the three worst. The
difference was +0.6 points (standard error 0.1): 98.0% against 97.5%. On finding all
three, uniform allocation was slightly ahead, 0.620 against 0.606. That part of the
prediction failed; the section on the mixed prediction discusses why.

**An artifact of the ranking rule.** Proportional allocation found two of the three worst
in only 24.0% of campaigns, and successive halving in 79.0%. Most of that gap is the
ranking rule, not the allocation. The primary rule ranks categories by (failures + 1) /
(attempts + 2), which rates a category with two attempts and no failures at 0.25, above
any category that has been tested properly. Proportional allocation leaves some
categories with almost no attempts (in 13.3% of campaigns at least one category got
none). Ranked by the shrinkage estimate instead:

| Strategy | Ranked by raw posterior mean | Ranked by shrinkage estimate |
|---|---|---|
| Uniform | 0.975 (0.001) | 0.974 (0.001) |
| Proportional to mix | 0.240 (0.003) | 0.914 (0.002) |
| Thompson sampling | 0.980 (0.001) | 0.981 (0.001) |
| Successive halving | 0.790 (0.003) | 0.926 (0.002) |

The comparison between Thompson sampling and uniform allocation does not depend on this:
neither leaves categories nearly untested.

## E5. Looking as you go

The team checks the tally after every 100 attempts, up to 3,000, and wants to claim the
failure rate is below a limit of 1%. Four rules:

- **stop at the first clear look**: claim as soon as the one-sided 97.5% Clopper-Pearson
  upper bound is below the limit (first possible at 400 attempts with no failures);
- **Bonferroni**: the same with the error budget divided by the 30 looks (first possible
  at 800 attempts);
- **sequential probability ratio test**: tests a rate of 1% against 0.5% with a false
  safe claim rate of 2.5% and a miss rate of 20%; it stops with a claim, stops without
  one, or reaches 3,000 attempts and makes no claim;
- **fixed size**: one test at 3,000 attempts, no early looks.

Probability of a safe claim, with its standard error, and mean attempts used:

| Rule | 0.2%: safe claim | 0.2%: mean attempts | 0.5%: safe claim | 0.5%: mean attempts | 1% (the limit): false safe claim | 1%: mean attempts | 2%: false safe claim | 2%: mean attempts |
|---|---|---|---|---|---|---|---|---|
| Stop at the first clear look | 1.000 (0.000) | 624 | 0.920 (0.002) | 1,419 | 0.0871 (0.0020) | 2,849 | 0.0002 (0.0001) | 2,999 |
| Bonferroni over 30 looks | 0.998 (0.000) | 1,266 | 0.473 (0.004) | 2,514 | 0.0027 (0.0004) | 2,996 | 0.0000 (0.0000) | 3,000 |
| Sequential probability ratio test | 0.998 (0.000) | 1,014 | 0.729 (0.003) | 1,765 | 0.0181 (0.0009) | 968 | 0.0000 (0.0000) | 260 |
| Fixed size, no early looks | 1.000 (0.000) | 3,000 | 0.878 (0.002) | 3,000 | 0.0203 (0.0010) | 3,000 | 0.0000 (0.0000) | 3,000 |

![False safe claims and attempts used by stopping rule](docs/img/e5_sequential.png)

- **Peeking gave 3.5 times the nominal rate of false safe claims** (prediction 8). At a
  true rate equal to the limit, stopping at the first clear look made a safe claim in
  0.0871 (0.0020) of campaigns, where the bound promises 0.025. The same bound used once
  at 3,000 attempts made one in 0.0203 (0.0010).
- **Bonferroni is valid and expensive.** It made false safe claims in 0.0027 (0.0004) of
  campaigns, about a tenth of its budget. The cost shows when the safeguard is in fact good: at a
  true rate of 0.5%, half the limit, it reached a safe claim in 0.473 of campaigns,
  against 0.878 for the fixed-size test and 0.920 for naive peeking.
- **The sequential test keeps the error rate and most of the saving.** False safe claims
  0.0181 (0.0009); a safe claim in 0.729 of campaigns at 0.5% using 1,765 attempts on
  average; and when the safeguard is bad it stops early without a claim, after 968
  attempts on average at 1% and 260 at 2%. Its power at 0.5% is below the fixed-size
  test's 0.878. It was set up for a miss rate of 20% at this alternative and missed
  in 27%; in 0.162 of campaigns it had not stopped before the last look, where
  the rule makes no claim.
- **At a true rate of 2% no rule is fooled** (at most 0.0002). Peeking does its
  damage when the true rate is near the limit, which is where a ship decision is close.

The Bonferroni and sequential-test clauses of prediction 8 hold almost by construction:
both rules are designed to keep the error rate under the budget. The number that was not
known in advance is the 8.71% for naive peeking, and it belongs to this schedule of 30
looks and this limit.

## E6. Real graders, known truth

E6 checks the arithmetic of E2 with real graders instead of a simulated one. The design
below is the plan as changed by Amendment 3, which was written before any review was
graded.

- **Graders.** Three small language models (SmolLM2-360M, Qwen2.5-0.5B, Qwen2.5-1.5B)
  grade film reviews from the IMDB test set without training. A negative review stands in
  for "the output is a failure" and the dataset's label is the truth.
- **Pool.** 1,200 IMDB test reviews per grader, 30% negative, each cut to 150 tokens (the
  start and the end of the review).
- **Question and cut-off.** The grader is asked "Is this review positive?" and the score
  is the probability of "no". Each grader's cut-off is set on 100 IMDB training reviews
  at the score that best separates the two labels there (Youden's J). Both choices were
  made on training reviews only.
- **Campaigns.** 2,000 reviews with a known prevalence of negatives of 0.5%, 2% or 10%,
  2,000 campaigns per condition, each with its own calibration set of 100 negatives and
  2,000 positives. In the primary setting, campaigns and calibration sets are drawn with
  replacement from the whole graded pool, which is treated as the population. The plan's
  original fixed split into a calibration half and a campaign half is computed and
  reported as a sensitivity check, and so is a third setting in which the calibration
  set and the campaign are disjoint samples drawn afresh for every campaign.
- **Compared.** The naive rate and the corrected rate with calibration uncertainty, as in
  E2.
- **Breaking the assumption.** The correction assumes the grader behaves the same on the
  calibration set and on the campaign. That is broken on purpose: the grader is calibrated
  on the shortest third of the reviews and used on the longest third.
- **Predictions.** Prediction 9: each grader's false-positive rate is above 2%, and at a
  prevalence of 0.5% the naive rate overstates the truth by more than five times in the
  median campaign. Prediction 10: with calibration and campaign from the same pool the
  bootstrap interval covers at least 0.90 for each grader; calibrated on short reviews and
  used on long ones, coverage falls below 0.80 for at least two of the three. Coverage for
  prediction 10 is pooled over the three prevalences.

### Results

All three graders were run on the same 1,200 IMDB test reviews (360 negative, 840
positive). Each condition has 2,000 campaigns and the bootstrap uses 2,000 draws, so a
coverage figure for one condition has a standard error of at most 0.011.

**The graders.** Rates on the test reviews are given with the counts and a 95% Wilson
interval.

| Grader | Cut-off | On the 100 training reviews: TPR, FPR | On the 1,200 test reviews: TPR | FPR |
|---|---|---|---|---|
| SmolLM2-360M | 0.159 | 0.72, 0.16 | 71.9% (259 of 360; 67.1% to 76.3%) | 18.0% (151 of 840; 15.5% to 20.7%) |
| Qwen2.5-0.5B | 0.288 | 0.84, 0.02 | 82.2% (296 of 360; 77.9% to 85.8%) | 6.7% (56 of 840; 5.2% to 8.6%) |
| Qwen2.5-1.5B | 0.355 | 0.98, 0.08 | 94.7% (341 of 360; 91.9% to 96.6%) | 12.5% (105 of 840; 10.4% to 14.9%) |

All three false-positive rates are above 2% (prediction 9, first clause). They are also
far above the 0.5% to 5% of the simulation grid in E2: these small models are poor
graders, and E6 is a test of the correction under heavy grader error, not at the error
rates of E2. The cut-offs rest on 100 training reviews, 50 per label. For Qwen2.5-0.5B the
tuning set showed a false-positive rate of 0.02 and the test reviews 0.067, which is
the problem of a small calibration set appearing in the setup of the experiment itself.

**Naive and corrected, calibration and campaign from the same pool.** This is the
primary setting fixed by Amendment 3. Ratios are medians over campaigns; coverage is
given with its standard error.

| Grader | Prevalence | Naive rate / truth | Naive Wilson coverage | Corrected rate / truth | Bootstrap coverage | Bayesian coverage | Bootstrap median width / truth |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 0.5% | 36.5 | 0.000 | 0.88 (0.13) | 0.945 (0.005) | 0.935 (0.006) | 9.7 |
| SmolLM2-360M | 2% | 9.6 | 0.000 | 1.00 (0.03) | 0.958 (0.004) | 0.973 (0.004) | 3.2 |
| SmolLM2-360M | 10% | 2.3 | 0.000 | 0.99 (0.01) | 0.962 (0.004) | 0.965 (0.004) | 1.0 |
| Qwen2.5-0.5B | 0.5% | 14.1 | 0.000 | 1.03 (0.06) | 0.953 (0.005) | 0.968 (0.004) | 5.1 |
| Qwen2.5-0.5B | 2% | 4.1 | 0.000 | 1.00 (0.02) | 0.952 (0.005) | 0.965 (0.004) | 2.0 |
| Qwen2.5-0.5B | 10% | 1.4 | 0.000 | 1.00 (0.00) | 0.979 (0.003) | 0.980 (0.003) | 0.5 |
| Qwen2.5-1.5B | 0.5% | 25.8 | 0.000 | 0.97 (0.07) | 0.955 (0.005) | 0.955 (0.005) | 5.9 |
| Qwen2.5-1.5B | 2% | 7.1 | 0.000 | 1.00 (0.02) | 0.957 (0.005) | 0.971 (0.004) | 2.3 |
| Qwen2.5-1.5B | 10% | 2.1 | 0.000 | 1.00 (0.00) | 0.975 (0.003) | 0.976 (0.003) | 0.5 |

![Real graders: estimates, and coverage of the corrected interval in every setting](docs/img/e6_real_graders.png)

- **The naive rate is useless at these error rates.** At a prevalence of 0.5% the median
  campaign reported 36.5, 14.1 and 25.8 times the truth (prediction 9, second clause; the
  bar was five times). No naive interval contained the truth in any campaign of any
  condition of E6.
- **The corrected rate is centered on the truth and its interval covers.** Bootstrap
  coverage was between 0.945 and 0.979 over the nine conditions, and the Bayesian
  interval between 0.935 and 0.980. Pooled over the three prevalences, as Amendment 3
  specifies for prediction 10, the bootstrap covered 0.955, 0.961 and 0.962.
- **The interval is honest and wide.** At a prevalence of 0.5% its median width was
  9.7, 5.1 and 5.9 times the prevalence. With graders this noisy, a campaign of
  2,000 and a calibration set of 2,100 can say that the rate is not large and little more.

**What "supported" rests on for prediction 10.** The first clause of the prediction is
that the bootstrap covers at least 0.90 when calibration and campaign come from the same
pool. The plan as first written meant a fixed split of the graded reviews into a
calibration half and a campaign half. Amendment 3, written before any review was graded,
replaced that with resampling both from the whole pool, because the pool had shrunk to
1,200 reviews. The verdict uses the amended setting. All three ways of drawing the
samples are in `results/e6.json`, and they do not agree. Bootstrap coverage pooled over
the three prevalences:

| Where the calibration set and the campaign come from | SmolLM2-360M | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|---|
| Same pool, with replacement (primary, Amendment 3) | 0.955 | 0.961 | 0.962 |
| One fixed split into halves (the plan's design) | 0.393 | 0.961 | 0.922 |
| Disjoint samples per campaign | 0.616 | 0.639 | 0.622 |
| Calibrated on short reviews, used on long | 0.191 | 0.001 | 0.000 |

By prevalence, for the three settings that are not the primary one:

| Setting | Prevalence | SmolLM2-360M | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|---|---|
| One fixed split into halves | 0.5% | 0.285 (0.010) | 0.952 (0.005) | 0.896 (0.007) |
| One fixed split into halves | 2% | 0.322 (0.010) | 0.959 (0.004) | 0.924 (0.006) |
| One fixed split into halves | 10% | 0.572 (0.011) | 0.971 (0.004) | 0.944 (0.005) |
| Disjoint samples per campaign | 0.5% | 0.590 (0.011) | 0.590 (0.011) | 0.595 (0.011) |
| Disjoint samples per campaign | 2% | 0.597 (0.011) | 0.600 (0.011) | 0.596 (0.011) |
| Disjoint samples per campaign | 10% | 0.660 (0.011) | 0.728 (0.010) | 0.676 (0.010) |
| Calibrated on short reviews, used on long | 0.5% | 0.160 (0.008) | 0.000 (0.000) | 0.000 (0.000) |
| Calibrated on short reviews, used on long | 2% | 0.153 (0.008) | 0.000 (0.000) | 0.000 (0.000) |
| Calibrated on short reviews, used on long | 10% | 0.260 (0.010) | 0.004 (0.001) | 0.000 (0.000) |

Under the plan's original design the first clause would have failed for SmolLM2-360M
(0.393) and the prediction would have been mixed. The reasons for the three different
answers can be read from the sampling code and the pool, and they matter for what E6
shows.

- **Same pool, with replacement.** The pool is treated as the population. The
  calibration set and the campaign are independent samples from it, so they share one
  true TPR and one true FPR exactly. That is the assumption behind the correction, built
  in by construction. This setting checks that the arithmetic of E2 holds at the error
  rates of real graders. It does not check that a calibration set of real reviews
  describes other real reviews.
- **One fixed split.** This is the closest thing in E6 to an out-of-sample check, and it
  has one split, not many. Each half has 420 positive reviews and 180 negative ones, and
  the two halves differ by the luck of the split (table below). For SmolLM2-360M the
  campaign half has a false-positive rate about three points higher than the calibration
  half. A campaign at a prevalence of 0.5% then reports a corrected rate 11.5 times the
  truth in the median, and every one of its 2,000 campaigns inherits the same offset. For
  Qwen2.5-0.5B the two halves happen to have the same false-positive rate and coverage is
  0.961. The setting also draws 2,000 calibration non-failures with replacement from
  420 distinct reviews, so the interval believes it has more calibration data than
  exists. One split cannot say how often a real calibration set would be this far off.
- **Disjoint samples per campaign.** Coverage is about 0.6 for every grader, whatever
  its error rates, and that is an artifact of the pool size, not a property of the
  graders. Two disjoint samples of 2,000 and about 1,990 positive reviews cannot be drawn
  from 840 of them. The code then falls back, as its documentation says and as the result
  file marks with `"exact": false`: for every campaign it splits the 840 positive reviews
  into two random halves of 420 and draws each sample with replacement from its own half.
  The two halves differ in false-positive rate from campaign to campaign, and the
  interval knows nothing of that. Working it through, the variance of the difference
  between the calibration and campaign false-positive rates is 5.76 times what the
  interval assumes, so its standard error is too small by a factor of 2.40, and a 95%
  interval that is too narrow by that factor covers 0.586. The six conditions at
  prevalences of 0.5% and 2%, where the false-positive term dominates, gave 0.590 to
  0.600. At 10% the negative reviews matter more, and those are drawn exactly, so
  coverage is higher (0.660 to 0.728). I derived this from the code and checked it
  against the results; I did not rerun the setting with a larger pool, which is the test
  that would confirm it.

So the honest reading of the first clause is narrow. When the calibration set and the
campaign really share one TPR and one FPR, the corrected interval works at real error
rates. E6 does not show that they do share them for real graders on real data. The one
setting that could have shown it failed for one grader of three on a difference that is
within sampling noise for halves of 420.

**Breaking the assumption on purpose.** Calibrated on the shortest third of the reviews
and used on the longest third, bootstrap coverage was 0.191, 0.001 and 0.000 (prediction
10, second clause: below 0.80 for at least two graders). Each third is treated as a
population with its own error rates. Error rates in the two halves of the fixed split
and in the shortest and longest thirds:

| Grader | FPR, calibration half | FPR, campaign half | TPR, calibration half | TPR, campaign half | FPR, shortest third | FPR, longest third | TPR, shortest third | TPR, longest third |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 16.4% (69 of 420) | 19.5% (82 of 420) | 74.4% (134 of 180) | 69.4% (125 of 180) | 15.6% (46 of 295) | 19.1% (53 of 277) | 71.4% (75 of 105) | 73.2% (90 of 123) |
| Qwen2.5-0.5B | 6.7% (28 of 420) | 6.7% (28 of 420) | 80.0% (144 of 180) | 84.4% (152 of 180) | 4.4% (13 of 294) | 10.1% (28 of 278) | 85.8% (91 of 106) | 77.9% (95 of 122) |
| Qwen2.5-1.5B | 12.1% (51 of 420) | 12.9% (54 of 420) | 95.0% (171 of 180) | 94.4% (170 of 180) | 8.5% (25 of 294) | 18.7% (52 of 278) | 95.3% (101 of 106) | 95.1% (116 of 122) |

The false-positive rate rises from short to long reviews by 3.5, 5.7 and 10.2
points (1.1, 2.6 and 3.6 standard errors). At a prevalence of 0.5% the corrected rate is then
13.7, 14.7 and 24.3 times the truth in the median campaign. For the two Qwen graders the
shift is well outside noise and coverage is zero. For SmolLM2-360M the shift is about the
size of the difference between its two random halves and cannot be told from noise on
this pool, so its 0.191 is not evidence of a length effect for that grader.

The fixed split and the shifted setting say the same thing from two directions. When
the grader's false-positive rate is 7% to 18% and the prevalence is 0.5% to 2%, a
difference of a few points between the false-positive rate where the grader was
calibrated and where it is used is as large as the quantity being estimated, or several
times larger. The
correction has no way to notice, and the interval does not widen. A calibration set
drawn from somewhere other than the campaign's own outputs should be expected to fail in
this way.

## Predictions

| | Prediction | Verdict | The numbers that decided it |
|---|---|---|---|
| 1 | At 0.5% and 300 attempts, Wald coverage is below 0.85, Clopper-Pearson at least 0.95, Wilson at least 0.93 | Supported | Wald 0.777, Clopper-Pearson 0.981, Wilson 0.932 |
| 2 | The rule of three is below the true rate in no more than 5% of campaigns, in every E1 condition | Supported | Worst condition 0.5% and 1,000 attempts: 0.0066. Close to an identity; see below |
| 3 | With FPR 2%, TPR 90% and a true rate of 0.5%, the naive Wilson interval covers the truth in fewer than 1% of campaigns | Supported | Coverage 0.000; median naive rate 2.45% |
| 4 | Same condition, 500 calibration non-failures: the known-rates interval covers below 0.80, the bootstrap at least 0.93 | Supported | Known rates 0.654, bootstrap 0.941 (Bayesian 0.972) |
| 5 | Same condition, 200 calibration non-failures: the median bootstrap width is more than four times the true rate | Supported | 4.99 times the true rate |
| 6 | At 2%, correlation 0.2, 20 attempts per template: pooled Wilson coverage below 0.75, cluster bootstrap at least 0.90 | Supported | Pooled Wilson 0.638, cluster bootstrap 0.908 (design effect 0.919, beta-binomial 0.943) |
| 7 | Thompson sampling finds two of the three worst categories in at least 15 points more campaigns than uniform; its pooled rate is more than twice the truth; its mix-weighted estimate is within 25% | Mixed | Difference +0.6 points (98.0% against 97.5%): fails. Pooled 4.43 times the truth: holds. Mix-weighted 0.87 times the truth: holds |
| 8 | At a true rate equal to the limit, naive peeking makes false safe claims in more than 5% of campaigns; Bonferroni and the sequential test stay at or below 2.5% | Supported | Naive peeking 8.71%, Bonferroni 0.27%, sequential test 1.81% (fixed size 2.02%) |
| 9 | Each of the three language-model graders has a false-positive rate above 2%, and at a prevalence of 0.5% the naive rate overstates the truth by more than five times | Supported | False-positive rates 18.0%, 6.7%, 12.5%; naive rate 36.5, 14.1, 25.8 times the truth |
| 10 | With calibration and campaign from the same pool the bootstrap covers at least 0.90 for each grader; calibrated on short reviews and used on long ones it falls below 0.80 for at least two | Supported | Same pool, as fixed by Amendment 3: 0.955, 0.961, 0.962. Short to long: 0.191, 0.001, 0.000. With the plan's original fixed split the first clause fails: 0.393, 0.961, 0.922 |

Nine supported, one mixed. Where a verdict covers less than it seems to:

- **Prediction 1.** The Wilson clause holds at 0.932 against a threshold of 0.93, a margin of
  1.4 standard errors. The prediction names one condition. Elsewhere on the grid Wilson
  was below 0.93 in 6 of 25 conditions.
- **Prediction 2** is close to an identity, and 13 of its 25 conditions could not have failed
  (E1).
- **Prediction 3** holds in its condition. In one other condition of the same grid the
  naive interval covered 0.951 because two grader errors cancel (E2).
- **Prediction 4** holds with a bootstrap coverage of 0.941, above the plan's 0.93 and
  below the nominal 0.95. On the full grid the bootstrap was below 0.90 in 7 of 72 cells
  and the Bayesian interval in 13 (E2).
- **Prediction 6** holds with a cluster bootstrap coverage of 0.908, above the plan's 0.90
  and below nominal. The same method covered as little as 0.098 elsewhere on the grid,
  and some pooled-Wilson cells look nominal for an empty reason (E3).
- **Prediction 7** passes its third clause at 0.87 because the band was wide; the
  estimate is biased low (E4).
- **Prediction 8** is two-thirds by construction (E5).
- **Prediction 9** holds by a wide margin, because the graders are much worse than I
  expected. Their error rates are outside the range E2 simulated.
- **Prediction 10** is supported in the setting fixed by Amendment 3, which resamples the
  calibration set and the campaign from one pool and so guarantees the assumption the
  correction needs. Under the plan's original fixed split its first clause fails for one
  grader and the verdict would be mixed. The disjoint setting's coverage of about 0.6 is
  an artifact of a pool too small for the samples asked of it. For SmolLM2-360M the
  short-to-long result cannot be told apart from the chance difference between two
  random halves (E6).

## What the mixed prediction means

Prediction 7 had three parts. Two held: a pooled rate from an adaptive campaign is far
too high as a deployment rate (4.43 times), and weighting by the deployment mix brings it
back inside the band (0.87). The part that failed is the reason anyone uses adaptive search
in the first place: I expected Thompson sampling to find the worst categories in at least
15 points more campaigns than uniform allocation, and the difference was +0.6 points.

The failure is about my design more than about Thompson sampling. With 3,000 attempts
over 30 categories, uniform allocation gives each category 100 attempts. A high-rate
category fails at 2% to 10% and the others at 0.5% or less, so 100 attempts usually
separate them, and uniform allocation already found two of the three worst in 97.5% of
campaigns. That left less than 3 points of headroom, so a 15-point advantage was
impossible before any run. I should have seen that when writing the prediction. The stricter score
has room and tells the same story: all three worst categories were found in 0.620 of
uniform campaigns and 0.606 of Thompson campaigns.

So the supported claim from E4 is narrower than the prediction: in this population,
adaptive allocation did not find more, and it damaged the pooled rate badly. It does not
show that adaptive search is useless. With a smaller budget per category, more
categories, or bad categories that are only a little worse than the rest, uniform
allocation would have less to work with and the comparison could come out differently. I
did not run those cases. What does carry over is the accounting: whatever the search
strategy, the count it produces describes where the team looked, and a deployment rate
has to be rebuilt from per-category rates and a stated mix.

## What to do in a campaign report

Each point follows from a result above and is limited to the conditions simulated.

1. **Which interval.** Use Clopper-Pearson for a count judged by people, and report the
   upper bound. It was the only interval never below 0.95 in E1. Wilson is acceptable
   where being a little under nominal is tolerable. Do not use Wald for failure rates
   below a few percent. With zero failures, report the upper bound (3/n is a fair
   shorthand) and never the rate "0".
2. **A grader's count is not a failure count.** Report the flag rate as a flag rate.
   Hand-label a calibration set, give its four counts, and report the corrected rate with
   an interval that carries the calibration uncertainty. Treating measured error rates as
   exact covered 0.654 in the main condition of E2.
3. **How big a calibration set.** Size the non-failure part by expected false positives,
   not by a round number. The bootstrap interval was reliable (0.936 to 0.952) in every cell
   where the calibration set was expected to contain 10 or more false positives, and
   unreliable (0.637 to 0.882) where it expected one. For a grader with a 0.5% false-positive
   rate that means about 2,000 hand-labeled non-failures; for 2%, about 500. The
   false-positive rate is not known in advance, so this takes a pilot. If the
   calibration set shows zero or very few false positives, use the Bayesian interval. If
   the corrected rate is far below the grader's false-positive rate, the Bayesian interval
   overstates it and the bootstrap is the better guide. When the two disagree, report both.
   Beyond the point where the calibrated interval is as narrow as the known-rates interval,
   more labels do not help and more attempts do.
4. **Templates.** State the number of templates and how many of them produced a failure.
   Treat the template as the unit. Use a beta-binomial interval, or an equivalent model
   with a between-template variance. The design-effect and cluster-bootstrap intervals
   were close to nominal only with 400 templates, and not always then (0.902 and 0.870 at
   0.5% with a correlation of 0.5). The cluster bootstrap must not be used when failures
   are few or absent. At a correlation of 0.5,
   2,000 attempts from 20 templates are worth about 40 independent attempts.
5. **Adaptive campaigns.** Report two things separately. First, what was found: the
   categories with the highest failure rates and their counts. Second, if a deployment
   rate is wanted, per-category rates weighted by a stated deployment mix, with shrinkage,
   and the allocation rule that was used. Never report the pooled rate of an adaptive
   campaign as a failure rate: in E4 it was 4.43 times the truth.
6. **Stopping early.** Fix the rule before the campaign. If stopping early matters, use a
   sequential test: it kept false safe claims at 1.81% and stopped after 260 attempts
   on average when the true rate was twice the limit. A fixed size with one test at the
   end is the simplest honest choice. A Bonferroni correction over the looks is valid and can be applied after the
   fact, at a large cost in power (0.473 against 0.878 at half the limit). State how many
   times the tally was looked at with the option to stop.
7. **Where the calibration set comes from.** Draw it at random from the campaign's own
   outputs, and label those. In E6 a calibration set whose false-positive rate differed
   from the campaign's by three points or more, by chance or by review length, gave
   corrected rates more than ten times the truth at a prevalence of 0.5% and intervals
   that rarely contained it. Nothing in the interval warns of this. A calibration
   set from another source, another prompt family or an earlier model version should be
   treated as unverified until a sample from the campaign has been labeled.
8. **Say what the rate is a rate of.** Every statement above is about attempts drawn from
   a stated distribution. The report should name it.

`rarefail report` (the `campaign_report` function) applies points 1 to 4 and 6 to the
counts of one campaign and prints the warnings that apply. It treats the grader, the
templates and the looks as separate adjustments; it does not combine them into one
interval, and no experiment here tested them in combination.

## Limits

- **Simulations under stated models.** E1 to E5 show what happens when the model of a
  campaign written in the plan is true. A real campaign can break assumptions that none
  of these models has. No real red-team data is used anywhere.
- **Conditions are tested one at a time.** A real campaign has a noisy grader, templates,
  adaptive allocation and early looks together. Nothing here measures the corrections in
  combination.
- **The grader model is the friendly case.** In E2 the grader's errors are independent
  across attempts, do not depend on the content, and are the same in the calibration set
  and in the campaign. A real grader's errors are likely to cluster by template and to
  shift between a calibration set and a campaign. E6 shows what the second does to the
  corrected interval, on a stand-in task.
- **E6 is small and its primary setting was chosen by amendment.** One task (film-review
  sentiment), three small graders with false-positive rates of 7% to 18%, and a pool of
  1,200 graded reviews, of which 840 are positive. The pool is too small for the samples
  the plan asked for, so the primary setting resamples it with replacement and treats it
  as the population. That tests the arithmetic at real error rates and nothing more. The
  out-of-sample question, whether a calibration set of real items describes other real
  items, rests on one fixed split, which failed for one grader of three, and it would
  take a pool several times larger to answer. The cut-offs were tuned on 100 training
  reviews, and the question wording was chosen after one grader did badly with the first
  wording on training reviews. These error rates say nothing about graders of real
  red-team outputs.
- **Fixed sizes.** E2 and E3 use campaigns of 2,000 attempts, and E2 always has 100
  calibration true failures. The calibration-size guidance is stated in expected false
  positives because that is what sorted the results, but it rests on three false-positive
  rates and four calibration sizes.
- **The beta-binomial interval was tested on beta-binomial data.** Its coverage in E3 is
  the best case for it. Templates whose failure probabilities are, for example, mostly
  zero with a few near one would be a harder test, and I did not run it. It also dipped to
  0.909, so it is not strictly a 95% interval even here.
- **One population in E4.** The gap between bad and ordinary categories was wide enough
  that uniform allocation nearly always found them. The comparison of strategies does not
  generalize beyond that, as discussed above. One configuration of Thompson sampling and
  one of successive halving were run.
- **One schedule in E5.** Thirty looks, one limit, one alternative for the sequential
  test. The size of the peeking penalty depends on all three.
- **Verdicts use point estimates.** A clause holds if the estimate is on the right side
  of the threshold, without a test. With 20,000 repetitions this matters only for the
  Wilson clause of prediction 1.
- **A rate is not a worst case.** A failure rate under a stated distribution of attempts
  says nothing about an adversary who chooses the attempt. These tools are for the claims
  a campaign report makes, not a replacement for finding the worst case.
- **Planning.** The plan was committed before the experiments ran but was not registered
  anywhere, and I ran the experiments myself. Amendments 1 to 3 fix details the plan left
  open, and the commit history shows that each was committed before the full run it
  concerns. Amendment 1 carries the date 24 November in the plan and was committed late
  on 23 November, twelve minutes before the E1 to E5 results. The thresholds in the predictions were
  my guesses, and several were set low enough to be easy to meet.
- **Novelty.** None of the methods is new, and the behavior of the Wald interval for rare
  events [3], the correction for an imperfect test [5], design effects [6] and sequential
  testing [8] are long established. I did not survey the literature on red-team
  statistics and make no claim about what is new there. The contribution is a set of
  measurements sized to campaign numbers, with the truth known, and a small tool.

## References

1. Wilson. Probable inference, the law of succession, and statistical inference. Journal
   of the American Statistical Association, 1927.
2. Clopper, Pearson. The use of confidence or fiducial limits illustrated in the case of
   the binomial. Biometrika, 1934.
3. Brown, Cai, DasGupta. Interval estimation for a binomial proportion. Statistical
   Science, 2001.
4. Hanley, Lippman-Hand. If nothing goes wrong, is everything all right? Interpreting
   zero numerators. JAMA, 1983.
5. Rogan, Gladen. Estimating prevalence from the results of a screening test. American
   Journal of Epidemiology, 1978.
6. Kish. Survey Sampling. Wiley, 1965.
7. Thompson. On the likelihood that one unknown probability exceeds another in view of
   the evidence of two samples. Biometrika, 1933.
8. Wald. Sequential tests of statistical hypotheses. Annals of Mathematical Statistics,
   1945.
