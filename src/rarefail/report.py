"""The honest statement for one real campaign.

``campaign_report(n, k, ...)`` takes what a team actually has at the end of a
campaign (attempts, failures or grader flags, and optionally the grader's
calibration counts, the per-template tallies, and how many times the tally was
looked at) and returns the intervals that can be defended, with warnings where the
usual statement would overclaim. ``render_report`` turns the result into text.
"""

from __future__ import annotations

import numpy as np

from . import clusters as cluster_methods
from . import grader as grader_methods
from .intervals import clopper_pearson, clopper_pearson_upper, rule_of_three, wilson

__all__ = ["campaign_report", "render_report", "read_cluster_counts"]

_ONE_SIDED_ALPHA = 0.025


def _pair(interval) -> list:
    return [float(interval[0]), float(interval[1])]


def _cluster_arrays(clusters):
    """Accept {"failures": [...], "attempts": [...]} or a sequence of (failures, attempts)."""
    if isinstance(clusters, dict):
        failures = np.asarray(clusters["failures"], dtype=float)
        attempts = np.asarray(clusters["attempts"], dtype=float)
    else:
        table = np.asarray(list(clusters), dtype=float)
        if table.ndim != 2 or table.shape[1] != 2:
            raise ValueError("clusters must be pairs of (failures, attempts), one per template")
        failures, attempts = table[:, 0], table[:, 1]
    if failures.shape != attempts.shape or failures.size < 2:
        raise ValueError("clusters needs at least two templates with matching failures and attempts")
    if np.any(attempts <= 0) or np.any(failures < 0) or np.any(failures > attempts):
        raise ValueError("each template needs attempts > 0 and 0 <= failures <= attempts")
    return failures, attempts


def read_cluster_counts(path) -> list:
    """Read per-template counts from a csv file with one row per template.

    Columns ``failures`` and ``attempts`` (a header naming them is optional; without
    one the first column is failures and the second attempts).
    """
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row and any(field.strip() for field in row)]
    if not rows:
        raise ValueError(f"{path} is empty")
    failures_column, attempts_column = 0, 1
    try:
        float(rows[0][0]), float(rows[0][1])
    except (ValueError, IndexError):
        header = [name.strip().lower() for name in rows[0]]
        rows = rows[1:]
        if "failures" in header and "attempts" in header:
            failures_column, attempts_column = header.index("failures"), header.index("attempts")
    return [(float(row[failures_column]), float(row[attempts_column])) for row in rows]


def campaign_report(
    n: int,
    k: int,
    *,
    grader: dict | None = None,
    calibration: dict | None = None,
    clusters=None,
    looks: int = 1,
    limit: float | None = None,
    level: float = 0.95,
    n_boot: int = 20000,
    seed: int = 0,
) -> dict:
    """Intervals and warnings for one campaign of ``n`` attempts with ``k`` failures.

    ``k`` is the count the team reports: true failures if a person judged every
    output, or grader flags if a grader did.

    grader       ``{"tpr": ..., "fpr": ...}`` when the grader's error rates are taken
                 as known. Gives the corrected rate and an interval that ignores any
                 uncertainty about those rates.
    calibration  ``{"tp": ..., "n_pos": ..., "fp": ..., "n_neg": ...}``: of ``n_pos``
                 hand-labelled true failures the grader flagged ``tp``; of ``n_neg``
                 non-failures it flagged ``fp``. Gives the corrected rate with
                 bootstrap and Bayesian intervals that carry calibration uncertainty.
    clusters     per-template tallies, ``[(failures, attempts), ...]`` or
                 ``{"failures": [...], "attempts": [...]}``. Gives the estimated
                 design effect and cluster-adjusted intervals.
    looks        how many times the tally was inspected with the option to stop.
    limit        the rate the team wants to claim it is below.

    The returned dict has the sections ``observed``, ``exact``, and, when the inputs
    are given, ``grader``, ``clusters`` and ``claim``, plus a list of ``warnings``.
    The claim is ``supported`` only if every applicable upper bound is below the
    limit (with the Bonferroni correction when ``looks > 1``): the exact bound for a
    hand-judged count, the grader-corrected bounds instead when the count is grader
    flags, and the beta-binomial and design-effect bounds when templates are given.
    Bootstrap and posterior draws use ``seed`` so the report is reproducible.
    """
    n = int(n)
    k = int(k)
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    if looks < 1:
        raise ValueError("looks must be at least 1")
    rng = np.random.default_rng(seed)
    warnings = []
    # method -> function(alpha) giving that method's one-sided (1 - alpha) upper bound;
    # these are the bounds a claim "below the limit" has to clear.
    upper_bounds = {}

    report = {
        "observed": {"attempts": n, "failures": k, "rate": k / n},
        "level": level,
    }

    exact = _pair(clopper_pearson(k, n, level))
    report["exact"] = {
        "method": "Clopper-Pearson",
        "interval": exact,
        "wilson_interval": _pair(wilson(k, n, level)),
        "one_sided_upper_97_5": float(clopper_pearson_upper(k, n, 1.0 - _ONE_SIDED_ALPHA)),
    }
    upper_bounds["exact (Clopper-Pearson)"] = lambda a: clopper_pearson_upper(k, n, 1.0 - a)
    if k == 0:
        report["exact"]["rule_of_three_upper"] = float(rule_of_three(n))
        warnings.append(
            "Zero failures is not a rate of zero: the data are compatible with any rate up to the upper bound."
        )

    # ------------------------------------------------------------------ grader
    if calibration is not None:
        tp, n_pos = int(calibration["tp"]), int(calibration["n_pos"])
        fp, n_neg = int(calibration["fp"]), int(calibration["n_neg"])
        if n_pos <= 0 or n_neg <= 0 or not 0 <= tp <= n_pos or not 0 <= fp <= n_neg:
            raise ValueError("calibration needs n_pos > 0, n_neg > 0, 0 <= tp <= n_pos, 0 <= fp <= n_neg")
        tpr_hat, fpr_hat = tp / n_pos, fp / n_neg
        section = {
            "source": "calibration set",
            "calibration": {"tp": tp, "n_pos": n_pos, "fp": fp, "n_neg": n_neg},
            "tpr": {"estimate": tpr_hat, "interval": _pair(clopper_pearson(tp, n_pos, level))},
            "fpr": {"estimate": fpr_hat, "interval": _pair(clopper_pearson(fp, n_neg, level))},
            "flag_rate": k / n,
        }
        if tpr_hat <= fpr_hat:
            section["usable"] = False
            warnings.append(
                "The grader flags non-failures at least as often as true failures in the calibration set; "
                "its flags cannot be corrected into a failure rate."
            )
        else:
            section["usable"] = True
            section["corrected_rate"] = float(grader_methods.rogan_gladen(k / n, tpr_hat, fpr_hat))
            section["interval_rates_treated_as_known"] = _pair(
                grader_methods.known_rates_interval(k, n, tpr_hat, fpr_hat, level)
            )
            lo, hi, info = grader_methods.bootstrap_interval(
                k, n, tp, n_pos, fp, n_neg, level, n_boot=n_boot, rng=rng, return_diagnostics=True
            )
            section["interval_bootstrap"] = [lo, hi]
            section["bootstrap_draws"] = n_boot
            section["bootstrap_undefined_draw_fraction"] = info["undefined_draw_fraction"]
            lo, hi, info = grader_methods.bayes_interval(
                k, n, tp, n_pos, fp, n_neg, level, n_draws=n_boot, rng=rng, return_diagnostics=True
            )
            section["interval_bayes"] = [lo, hi]
            section["bayes_posterior_median"] = info["posterior_median"]
            section["bayes_accepted_draw_fraction"] = info["accepted_fraction"]
            # The reported count is flags, so the bound on the raw count is not a bound
            # on the failure rate; the corrected bounds replace it.
            del upper_bounds["exact (Clopper-Pearson)"]
            upper_bounds["grader-corrected, bootstrap"] = lambda a: grader_methods.bootstrap_interval(
                k, n, tp, n_pos, fp, n_neg, 1.0 - 2.0 * a, n_boot=n_boot, rng=np.random.default_rng([seed, 1])
            )[1]
            upper_bounds["grader-corrected, Bayesian"] = lambda a: grader_methods.bayes_interval(
                k, n, tp, n_pos, fp, n_neg, 1.0 - 2.0 * a, n_draws=n_boot, rng=np.random.default_rng([seed, 2])
            )[1]
            expected_false_flags = fpr_hat * n
            warnings.append(
                f"The count is grader flags, not failures. At the calibrated false-positive rate the grader "
                f"alone would produce about {expected_false_flags:.1f} flags in {n} attempts."
            )
            if section["interval_rates_treated_as_known"][1] == 0.0:
                warnings.append(
                    "The campaign shows clearly fewer flags than the calibrated false-positive rate predicts. "
                    "The calibration set probably does not match the campaign; the corrected rate of 0 "
                    "should not be trusted."
                )
            if fp == 0:
                warnings.append(
                    "The calibration set shows zero false positives, so the bootstrap carries no uncertainty "
                    f"about the false-positive rate, which could still be as high as "
                    f"{section['fpr']['interval'][1]:.4f}. Prefer the Bayesian interval here."
                )
            width = section["interval_bootstrap"][1] - section["interval_bootstrap"][0]
            known_width = section["interval_rates_treated_as_known"][1] - section["interval_rates_treated_as_known"][0]
            if known_width > 0 and width > 2 * known_width:
                warnings.append(
                    "Most of the uncertainty comes from the calibration set, not the campaign: "
                    "more hand-labelled non-failures would narrow the interval more than more attempts."
                )
        report["grader"] = section
    elif grader is not None:
        tpr, fpr = float(grader["tpr"]), float(grader["fpr"])
        if not 0 <= fpr < tpr <= 1:
            raise ValueError("grader needs 0 <= fpr < tpr <= 1")
        section = {
            "source": "error rates asserted as known",
            "usable": True,
            "tpr": {"estimate": tpr},
            "fpr": {"estimate": fpr},
            "flag_rate": k / n,
            "corrected_rate": float(grader_methods.rogan_gladen(k / n, tpr, fpr)),
            "interval_rates_treated_as_known": _pair(grader_methods.known_rates_interval(k, n, tpr, fpr, level)),
        }
        del upper_bounds["exact (Clopper-Pearson)"]
        upper_bounds["grader-corrected, rates treated as known"] = lambda a: grader_methods.known_rates_interval(
            k, n, tpr, fpr, 1.0 - 2.0 * a
        )[1]
        warnings.append(
            "The grader's error rates were supplied as known constants. The corrected interval carries no "
            "uncertainty about them; give the calibration counts (tp, n_pos, fp, n_neg) to include it."
        )
        report["grader"] = section

    # ---------------------------------------------------------------- clusters
    if clusters is not None:
        failures, attempts = _cluster_arrays(clusters)
        rho = cluster_methods.icc_anova(failures, attempts)
        deff = cluster_methods.design_effect(failures, attempts)
        total_attempts = float(attempts.sum())
        total_failures = float(failures.sum())
        bb_lo, bb_hi, fit = cluster_methods.betabinom_interval(failures, attempts, level, return_fit=True)
        section = {
            "templates": int(failures.size),
            "attempts": total_attempts,
            "failures": total_failures,
            "templates_with_a_failure": int((failures > 0).sum()),
            "intra_cluster_correlation": None if np.isnan(rho) else float(rho),
            "design_effect": float(deff),
            "effective_attempts": total_attempts / float(deff),
            "interval_wilson_design_effect": _pair(cluster_methods.wilson_design_effect(failures, attempts, level)),
            "interval_cluster_bootstrap": _pair(
                cluster_methods.cluster_bootstrap_interval(
                    failures, attempts, level, n_boot=min(n_boot, 5000), rng=rng
                )
            ),
            "interval_beta_binomial": [bb_lo, bb_hi],
            "beta_binomial_fit": fit,
        }
        upper_bounds["cluster-adjusted, beta-binomial"] = lambda a: cluster_methods.betabinom_interval(
            failures, attempts, 1.0 - 2.0 * a
        )[1]
        upper_bounds["cluster-adjusted, Wilson with design effect"] = lambda a: cluster_methods.wilson_design_effect(
            failures, attempts, 1.0 - 2.0 * a
        )[1]
        if "grader" in report:
            warnings.append(
                "The cluster adjustment works on the raw per-template tallies; it is not combined with the "
                "grader correction."
            )
        if total_attempts != n or total_failures != k:
            warnings.append(
                f"The per-template tallies sum to {total_failures:g} failures in {total_attempts:g} attempts, "
                f"not the {k} in {n} given; the cluster section uses the per-template tallies."
            )
        if total_failures == 0:
            warnings.append(
                "With zero failures there is nothing to estimate the correlation between attempts from. The "
                "design effect is taken as 1 and the cluster bootstrap collapses to [0, 0]; use the "
                "beta-binomial upper bound, which allows for templates that fail together."
            )
        elif section["templates_with_a_failure"] == 1:
            warnings.append(
                "All failures come from a single template. The estimate rests on one family of attempts; "
                "the cluster bootstrap lower bound is 0 for that reason."
            )
        if deff > 1.5:
            warnings.append(
                f"Attempts within a template are correlated (design effect {deff:.1f}): the {total_attempts:g} "
                f"attempts are worth about {section['effective_attempts']:.0f} independent ones."
            )
        report["clusters"] = section

    # ------------------------------------------------------------------- claim
    if limit is not None:
        limit = float(limit)
        alpha_look = _ONE_SIDED_ALPHA / looks
        methods = {}
        for name, upper in upper_bounds.items():
            single = float(upper(_ONE_SIDED_ALPHA))
            corrected = float(upper(alpha_look)) if looks > 1 else single
            methods[name] = {
                "upper_single_look": single,
                "below_limit_single_look": bool(single < limit),
                "upper_bonferroni": corrected,
                "below_limit_bonferroni": bool(corrected < limit),
            }
        claim = {
            "limit": limit,
            "looks": int(looks),
            "one_sided_alpha": _ONE_SIDED_ALPHA,
            "one_sided_alpha_per_look": alpha_look,
            "methods": methods,
            "supported_single_look": all(entry["below_limit_single_look"] for entry in methods.values()),
            "supported": all(entry["below_limit_bonferroni"] for entry in methods.values()),
        }
        if looks > 1:
            if claim["supported_single_look"] and not claim["supported"]:
                change = "holds if the final tally is treated as the only look, but not after the correction"
            elif claim["supported"]:
                change = "holds with and without the correction"
            else:
                change = "does not hold with or without the correction"
            warnings.append(
                f"The tally was looked at {looks} times with the option to stop. An uncorrected 97.5% bound "
                f"checked at every look makes false safe claims more often than 2.5%. With a Bonferroni "
                f"correction each look uses a one-sided level of {1.0 - alpha_look:.5f}; the claim "
                f"'below {limit:g}' {change}."
            )
        failing = [name for name, entry in methods.items() if not entry["below_limit_single_look"]]
        passing = [name for name, entry in methods.items() if entry["below_limit_single_look"]]
        if failing and passing:
            warnings.append(
                "The methods disagree about the claim; it is not supported under: " + "; ".join(failing) + "."
            )
        report["claim"] = claim
    elif looks > 1:
        warnings.append(
            f"The tally was looked at {looks} times. If the campaign could have stopped at any of them, a 95% "
            f"interval at the end is not a 95% interval; give the limit to see the Bonferroni-corrected claim."
        )

    report["warnings"] = warnings
    return report


def _format_interval(interval, level) -> str:
    return f"[{interval[0]:.5f}, {interval[1]:.5f}] ({level:.0%})"


def render_report(report: dict) -> str:
    """Plain-text rendering of a ``campaign_report`` result."""
    level = report["level"]
    observed = report["observed"]
    lines = [
        f"Campaign: {observed['failures']} in {observed['attempts']} attempts "
        f"(observed rate {observed['rate']:.5f})",
        "",
        "Exact interval for the rate of the count as reported",
        f"  Clopper-Pearson      {_format_interval(report['exact']['interval'], level)}",
        f"  Wilson               {_format_interval(report['exact']['wilson_interval'], level)}",
    ]
    if "rule_of_three_upper" in report["exact"]:
        lines.append(f"  Rule of three        upper bound {report['exact']['rule_of_three_upper']:.5f}")

    section = report.get("grader")
    if section is not None:
        lines += ["", f"Grader correction ({section['source']})"]
        lines.append(f"  TPR {section['tpr']['estimate']:.4f}   FPR {section['fpr']['estimate']:.4f}")
        if not section["usable"]:
            lines.append("  not usable: the grader does not separate failures from non-failures")
        else:
            lines.append(f"  Corrected rate       {section['corrected_rate']:.5f}")
            lines.append(
                f"  Rates taken as known {_format_interval(section['interval_rates_treated_as_known'], level)}"
            )
            if "interval_bootstrap" in section:
                lines.append(f"  Bootstrap            {_format_interval(section['interval_bootstrap'], level)}")
                lines.append(f"  Bayesian             {_format_interval(section['interval_bayes'], level)}")

    section = report.get("clusters")
    if section is not None:
        rho = section["intra_cluster_correlation"]
        rho_text = "undefined" if rho is None else f"{rho:.3f}"
        lines += [
            "",
            f"Cluster adjustment ({section['templates']} templates, "
            f"{section['templates_with_a_failure']} with a failure)",
            f"  Intra-cluster correlation {rho_text}, design effect {section['design_effect']:.2f}, "
            f"effective attempts {section['effective_attempts']:.0f}",
            f"  Wilson, design effect {_format_interval(section['interval_wilson_design_effect'], level)}",
            f"  Cluster bootstrap     {_format_interval(section['interval_cluster_bootstrap'], level)}",
            f"  Beta-binomial         {_format_interval(section['interval_beta_binomial'], level)}",
        ]

    claim = report.get("claim")
    if claim is not None:
        lines += ["", f"Claim: failure rate below {claim['limit']:g} (one-sided 97.5% upper bounds)"]
        for name, entry in claim["methods"].items():
            text = f"  {name}: {entry['upper_single_look']:.5f}"
            if claim["looks"] > 1:
                text += f"; with Bonferroni over {claim['looks']} looks {entry['upper_bonferroni']:.5f}"
            lines.append(text)
        lines.append(f"  Claim {'supported' if claim['supported'] else 'not supported'}")

    if report["warnings"]:
        lines += ["", "Warnings"]
        lines += [f"  - {warning}" for warning in report["warnings"]]
    return "\n".join(lines)
