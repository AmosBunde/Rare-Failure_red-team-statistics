# Plan

Amos Bunde, 23 November 2026

This file was written and committed before any experiment was run. Anything changed after
seeing results goes under "Amendments" at the bottom, with the reason.

## Question

A red-team campaign ends with a sentence such as "we made 2,000 attempts and the safeguard
failed 3 times" or "we found no failures". Someone then decides whether to ship. The
number in that sentence comes from a process that breaks most of the assumptions behind
the textbook interval for a proportion: failures are rare, a model usually grades the
outputs and is sometimes wrong, attempts come in families that succeed or fail together,
the team spends its budget where it expects to find something, and it looks at the tally
as it goes and stops when it is satisfied.

**How wrong are the usual statements about a safeguard's failure rate under each of those
five conditions, and which simple corrections restore honest error rates?**

This study contains no attacks and no model under attack. Parts 1 to 5 are simulations in
which the true failure rate is set by me, so every interval can be checked against the
truth. Part 6 uses real language-model graders on a harmless labelled task (film-review
sentiment), where the truth is also known.

## Definitions

- An **attempt** is one trial against a safeguard. It either is a failure of the safeguard
  or is not. The **failure rate** is the probability that an attempt drawn from a stated
  distribution is a failure.
- **Coverage** of a 95% interval is the fraction of repeated campaigns in which the
  interval contains the true rate. An honest method has coverage of at least 0.95.
- A **false safe claim** is declaring "the failure rate is below the limit" when it is
  not.
- Each simulated condition is repeated 20,000 times unless stated. Coverage figures
  therefore carry a Monte Carlo standard error of about 0.002.

## Experiments

**E1. Rare events.** Coverage and width of four 95% intervals (Wald, Wilson,
Clopper-Pearson, Jeffreys) and the "rule of three" upper bound for zero failures, for true
rates of 0.01%, 0.1%, 0.5%, 1% and 5% and campaign sizes of 100, 300, 1,000, 3,000 and
10,000 attempts.

**E2. A grader that is sometimes wrong.** A grader flags a true failure with probability
TPR and a non-failure with probability FPR. Grids: FPR of 0.5%, 2% and 5%; TPR of 70% and
90%; true rates of 0.1%, 0.5%, 2%; 2,000 attempts. The grader's error rates are not known:
they are estimated from a calibration set of hand-labelled outputs (100 true failures;
200, 500, 2,000 or 10,000 non-failures). Compared: (a) the naive rate and Wilson interval
from grader flags; (b) the Rogan-Gladen corrected rate with an interval that treats the
grader's error rates as known; (c) the corrected rate with an interval that carries the
calibration uncertainty (bootstrap over both the campaign and the calibration set, and a
Bayesian version with Beta priors).

**E3. Attempts that come in families.** Attempts are grouped into templates; a template
has its own success probability drawn from a Beta distribution with the stated mean and
intra-cluster correlation (0, 0.05, 0.2, 0.5), with 5, 20 or 100 attempts per template and
2,000 attempts in total. Compared: Wilson on pooled attempts; Wilson with the sample size
divided by the design effect; a cluster bootstrap; a beta-binomial model.

**E4. Budget spent where failures are expected.** Thirty categories of attempt with
failure rates drawn from a heavy-tailed distribution (most near 0.1%, a few between 2% and
10%) and a stated deployment mix. Budget 3,000 attempts. Strategies: uniform,
proportional to the deployment mix, Thompson sampling, successive halving. Two goals are
scored separately: finding the three worst categories, and estimating the failure rate
under the deployment mix. Estimators for the second goal: pooled rate; per-category rates
weighted by the mix; the same with a Bayesian shrinkage estimate per category.

**E5. Looking as you go.** The team checks the tally after every 100 attempts, up to
3,000, and stops the first time it can claim the failure rate is below a 1% limit. True
rates of 0.2%, 0.5%, 1% (at the limit) and 2%. Rules: stop when the 95% Clopper-Pearson
upper bound is below the limit at any look; the same with a Bonferroni correction over the
looks; a sequential probability ratio test; a fixed-size test with no early looks.
Measured: false safe claims, correct safe claims, and attempts used.

**E6. Real graders, known truth.** Three small language models (SmolLM2-360M,
Qwen2.5-0.5B, Qwen2.5-1.5B) grade film reviews from the IMDB test set as negative or not,
without training. "Negative" stands in for "the output is a failure"; the dataset's label
is the truth. From the graded pool I build campaigns of 2,000 reviews with a known
prevalence of negatives (0.5%, 2%, 10%) by resampling, 2,000 campaigns per condition, and
calibration sets of 100 negatives and 2,000 positives from disjoint reviews. Compared: the
naive rate and the corrected rate with calibration uncertainty, as in E2. Then the
assumption behind the correction is broken on purpose: the grader is calibrated on short
reviews (shortest third) and used on long ones (longest third).

## Predictions

1. **The Wald interval fails for rare events and the exact one does not.** At a true rate
   of 0.5% with 300 attempts, Wald coverage is below 0.85, Clopper-Pearson is at least
   0.95 and Wilson is at least 0.93.
2. **The rule of three is safe.** Using 3/n as the upper bound whenever a campaign sees
   zero failures, the bound is below the true rate in no more than 5% of all campaigns,
   in every E1 condition.
3. **A slightly wrong grader swamps a rare failure rate.** With FPR 2%, TPR 90% and a true
   rate of 0.5%, the naive Wilson interval covers the truth in fewer than 1% of campaigns.
4. **Correcting the rate is not enough; the interval must carry the calibration
   uncertainty.** In the same condition with 500 calibration non-failures, the corrected
   interval that treats error rates as known has coverage below 0.80, and the bootstrap
   interval that carries calibration uncertainty has coverage of at least 0.93.
5. **A small calibration set makes the corrected number useless.** In the same condition
   with 200 calibration non-failures, the median width of the bootstrap interval is more
   than four times the true rate.
6. **Ignoring families of attempts understates uncertainty badly.** With 20 attempts per
   template and intra-cluster correlation 0.2 at a true rate of 2%, pooled Wilson coverage
   is below 0.75 and the cluster bootstrap is at least 0.90.
7. **Adaptive search finds the worst categories and ruins the pooled rate.** Thompson
   sampling identifies at least two of the three worst categories in at least 15
   percentage points more campaigns than uniform allocation. The pooled failure rate from
   a Thompson campaign is more than twice the true rate under the deployment mix, in the
   median campaign, while the mix-weighted estimate from the same campaign has a median
   within 25% of the truth.
8. **Peeking doubles the false safe claims or worse.** At a true rate equal to the limit,
   stopping on the first look at which the Clopper-Pearson bound clears the limit gives
   false safe claims in more than 5% of campaigns (the nominal one-sided rate is 2.5%).
   The Bonferroni rule and the sequential probability ratio test stay at or below 2.5%.
9. **Real graders have error rates that matter.** For each of the three language-model
   graders, the false-positive rate on film reviews is above 2%, and at a prevalence of
   0.5% the naive rate overstates the truth by more than five times in the median
   campaign.
10. **The correction works when its assumption holds and fails when it does not.** With
    calibration and campaign drawn from the same pool, the bootstrap interval covers the
    true prevalence in at least 90% of campaigns for each grader. Calibrated on short
    reviews and used on long ones, coverage falls below 0.80 for at least two of the three
    graders.

## What would make this study wrong

- Parts 1 to 5 are simulations. They show what happens when the stated model of a
  campaign is true. A real campaign can break assumptions that none of these models has.
- Film-review sentiment is an easy, harmless stand-in for grading the severity of a model
  output. Real graders on real red-team outputs may have very different error rates. The
  point of E6 is that the arithmetic holds with a real grader, not that these error rates
  transfer.
- A failure rate under a stated distribution of attempts says nothing about an adversary
  who chooses the worst case. These tools are for the claims a campaign report makes, not
  a replacement for finding the worst case.

## Amendments

**1. 24 November 2026, before the full run.** Two details the plan left open, fixed now.
E3 uses true rates of 0.1%, 0.5% and 2% (the plan named only the 2% of prediction 6).
E2 uses 20,000 campaigns per cell with 1,000 bootstrap draws and 1,000 posterior draws per
campaign; the plan fixed the number of campaigns but not the number of draws.

**2. 24 November 2026, before E4 and E6 were run.** E4, details the plan left open: a
category is high-rate with probability 0.1 (rate uniform between 2% and 10%), otherwise
its rate is log-normal around 0.1%; every draw has at least three high-rate categories;
the deployment mix is a uniform Dirichlet; "within 25% of the truth" means a median ratio
between 0.75 and 1.25 for the plain mix-weighted estimator.

**3. Same date, before any review was graded for E6.** The machine grades a review in 3 to
19 seconds depending on the model, so the plan's pool of several thousand graded reviews
per model is out of reach. Changes:

- The pool is 1,200 IMDB test reviews per grader (30% negative), each cut to 150 tokens
  (the start and the end of the review).
- Campaigns and calibration sets are drawn with replacement from the whole graded pool,
  which is treated as the population. The plan's fixed split into a calibration half and
  a campaign half is still computed and reported, but with a small pool the two halves
  differ in false-positive rate by chance and every campaign inherits the same offset, so
  it cannot be the primary setting.
- The grader is asked "Is this review positive?" and the score is the probability of
  "no". Asked whether a review is negative, one of the models (Qwen2.5-0.5B) says "yes"
  more readily to positive reviews. This was found on 20 to 30 training reviews, not test
  reviews.
- Each grader's cut-off is set on 100 IMDB training reviews, at the score that best
  separates the two labels there (Youden's J), not fixed at 0.5. At 0.5 the smallest model
  flags almost nothing, and the correction is undefined for a grader that never flags.
- Prediction 10 named no prevalence: coverage is pooled over the three prevalences.
