"""Figures from results/*.json into docs/img/ (PNG, 150 dpi).

    rarefail figures [--results results/] [--out docs/img/]

One figure per experiment. An experiment whose json is missing, or does not have the
expected content, is skipped with a message; the others are still drawn.

Colors follow the method, not the figure: the Wilson interval on raw counts (the usual
statement) is blue wherever it appears, bootstrap intervals are green, and so on. Every
series also has its own marker, so no figure depends on color alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

DPI = 150
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#52514e"

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREEN, VIOLET, RED = "#008300", "#6250d6", "#e34948"

# name -> (label, color, marker)
STYLE = {
    # intervals
    "wald": ("Wald", RED, "X"),
    "wilson": ("Wilson", BLUE, "o"),
    "clopper_pearson": ("Clopper-Pearson", AQUA, "s"),
    "jeffreys": ("Jeffreys", YELLOW, "D"),
    # noisy grader
    "naive": ("Naive (Wilson on flags)", BLUE, "o"),
    "known_rates": ("Corrected, error rates taken as known", ORANGE, "^"),
    "bootstrap": ("Corrected, bootstrap with calibration", GREEN, "s"),
    "bayes": ("Corrected, Bayesian with calibration", VIOLET, "D"),
    # clustered attempts
    "wilson_pooled": ("Wilson on pooled attempts", BLUE, "o"),
    "wilson_design_effect": ("Wilson with design effect", ORANGE, "^"),
    "cluster_bootstrap": ("Cluster bootstrap", GREEN, "s"),
    "beta_binomial": ("Beta-binomial model", VIOLET, "D"),
    # allocation strategies
    "uniform": ("Uniform", BLUE, "o"),
    "proportional": ("Proportional to mix", ORANGE, "^"),
    "thompson": ("Thompson sampling", AQUA, "s"),
    "successive_halving": ("Successive halving", YELLOW, "D"),
    # estimators of the deployment rate
    "pooled": ("Pooled rate", BLUE, "o"),
    "mix_weighted": ("Mix-weighted", ORANGE, "^"),
    "mix_weighted_shrinkage": ("Mix-weighted, shrinkage", AQUA, "s"),
    # stopping rules
    "naive_peeking": ("Stop at first clear look", BLUE, "o"),
    "bonferroni": ("Bonferroni over looks", ORANGE, "^"),
    "sprt": ("Sequential probability ratio test", AQUA, "s"),
    "fixed_size": ("Fixed size, no early looks", YELLOW, "D"),
    # E6
    "corrected": ("Corrected (Rogan-Gladen)", GREEN, "s"),
    "matched": ("Same pool, with replacement (primary)", GREEN, "s"),
    "matched_fixed_split": ("One fixed split into halves", ORANGE, "^"),
    "matched_disjoint": ("Disjoint samples per campaign", YELLOW, "D"),
    "shifted": ("Calibrated on short, used on long", RED, "X"),
}
_FALLBACK = [VIOLET, RED, GREEN, "#e87ba4"]


def style(name: str, position: int = 0):
    """(label, color, marker) for a series; unknown names get a readable default."""
    if name in STYLE:
        return STYLE[name]
    return name.replace("_", " "), _FALLBACK[position % len(_FALLBACK)], "v"


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------


def setup():
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
        }
    )


def est(stat):
    """The estimate of a {"estimate", "se", "reps"} dict; NaN when missing."""
    if isinstance(stat, dict):
        stat = stat.get("estimate")
    return float("nan") if stat is None else float(stat)


def err(stat):
    """The standard error of a statistic; 0 when missing."""
    value = stat.get("se") if isinstance(stat, dict) else None
    return 0.0 if value is None else float(value)


def percent(value: float) -> str:
    return f"{100 * value:g}%"


def reference_line(ax, y, label=None, horizontal=True):
    line = ax.axhline if horizontal else ax.axvline
    return line(y, color=REFERENCE, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1.5, label=label)


def category_axis(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.4, len(labels) - 0.6)
    ax.grid(axis="x", visible=False)


def legend_below(fig, handles, labels, ncol=4, y=0.0):
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), handlelength=2.2, columnspacing=1.6)


def unique_handles(axes):
    seen = {}
    for ax in np.ravel(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    return list(seen.values()), list(seen.keys())


def save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def reps_note(result) -> str:
    reps = result.get("reps")
    return f"{reps:,} simulated campaigns per point" if isinstance(reps, int) else ""


# ----------------------------------------------------------------------------------------
# E1: coverage for rare events
# ----------------------------------------------------------------------------------------


def figure_e1(result, out_dir: Path) -> Path:
    cells = result["cells"]
    rates = sorted({c["rate"] for c in cells})
    sizes = sorted({c["n"] for c in cells})
    methods = list(cells[0]["methods"])
    level = result.get("level", 0.95)

    fig, axes = plt.subplots(1, len(sizes), figsize=(2.5 * len(sizes) + 0.6, 3.5), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        by_rate = {c["rate"]: c for c in cells if c["n"] == n}
        for i, method in enumerate(methods):
            label, color, marker = style(method, i)
            y = [est(by_rate[r]["methods"][method]["coverage"]) if r in by_rate else np.nan for r in rates]
            ax.plot(range(len(rates)), y, color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=0.6)
        reference_line(ax, level, label=f"Nominal {level:g}")
        category_axis(ax, [percent(r) for r in rates])
        ax.set_title(f"{n:,} attempts")
        ax.set_xlabel("True failure rate")
        ax.set_ylim(-0.02, 1.03)
    axes[0][0].set_ylabel("Coverage of the 95% interval")
    fig.suptitle("E1. Coverage for rare events: the Wald interval collapses when failures are few", x=0.01, ha="left", fontsize=11)
    legend_below(fig, *unique_handles(axes), ncol=5, y=-0.02)
    fig.text(0.99, -0.07, reps_note(result), ha="right", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return save(fig, out_dir, "e1_coverage.png")


# ----------------------------------------------------------------------------------------
# E2: noisy grader, coverage against calibration size
# ----------------------------------------------------------------------------------------


def figure_e2(result, out_dir: Path) -> Path:
    cells = result["cells"]
    tpr = max(c["tpr"] for c in cells)
    cells = [c for c in cells if c["tpr"] == tpr]
    fprs = sorted({c["fpr"] for c in cells})
    rates = sorted({c["rate"] for c in cells})
    level = result.get("level", 0.95)
    series = [name for name in ("known_rates", "bootstrap", "bayes") if name in cells[0]["calibration"][0]]

    fig, axes = plt.subplots(len(rates), len(fprs), figsize=(3.1 * len(fprs) + 0.6, 2.3 * len(rates) + 1.0), sharex=True, sharey=True, squeeze=False)
    for row, rate in enumerate(rates):
        for col, fpr in enumerate(fprs):
            ax = axes[row][col]
            match = [c for c in cells if c["rate"] == rate and c["fpr"] == fpr]
            if not match:
                ax.set_visible(False)
                continue
            cell = match[0]
            calibration = sorted(cell["calibration"], key=lambda c: c["n_neg"])
            x = [c["n_neg"] for c in calibration]
            label, color, marker = style("naive")
            naive = est(cell["naive"]["wilson"]["coverage"])
            ax.plot(x, [naive] * len(x), color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=0.6)
            for name in series:
                label, color, marker = style(name)
                ax.plot(x, [est(c[name]["coverage"]) for c in calibration], color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=0.6)
            reference_line(ax, level, label=f"Nominal {level:g}")
            ax.set_xscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:,}" for v in x])
            ax.minorticks_off()
            ax.set_ylim(-0.03, 1.04)
            ax.set_title(f"True rate {percent(rate)}, grader FPR {percent(fpr)}")
            if row == len(rates) - 1:
                ax.set_xlabel("Non-failures in the calibration set")
            if col == 0:
                ax.set_ylabel("Coverage")
    attempts = result.get("settings", {}).get("attempts")
    subtitle = f"Grader TPR {percent(tpr)}" + (f", {attempts:,} attempts per campaign" if attempts else "")
    fig.suptitle(f"E2. A grader that is sometimes wrong: coverage by calibration size ({subtitle})", x=0.01, ha="left", fontsize=11)
    legend_below(fig, *unique_handles(axes), ncol=3, y=-0.03)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return save(fig, out_dir, "e2_grader.png")


# ----------------------------------------------------------------------------------------
# E3: clustered attempts
# ----------------------------------------------------------------------------------------


def figure_e3(result, out_dir: Path) -> Path:
    cells = result["cells"]
    rate = max(c["rate"] for c in cells)
    cells = [c for c in cells if c["rate"] == rate]
    sizes = sorted({c["attempts_per_template"] for c in cells})
    rhos = sorted({c["rho"] for c in cells})
    methods = list(cells[0]["methods"])
    level = result.get("level", 0.95)

    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes) + 0.6, 3.5), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], sizes):
        by_rho = {c["rho"]: c for c in cells if c["attempts_per_template"] == m}
        for i, method in enumerate(methods):
            label, color, marker = style(method, i)
            y = [est(by_rho[r]["methods"][method]["coverage"]) if r in by_rho else np.nan for r in rhos]
            ax.plot(range(len(rhos)), y, color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=0.6)
        reference_line(ax, level, label=f"Nominal {level:g}")
        category_axis(ax, [f"{r:g}" for r in rhos])
        ax.set_title(f"{m} attempts per template")
        ax.set_xlabel("Intra-cluster correlation")
        ax.set_ylim(-0.02, 1.03)
    axes[0][0].set_ylabel("Coverage of the 95% interval")
    fig.suptitle(f"E3. Attempts that come in families: coverage at a true rate of {percent(rate)}", x=0.01, ha="left", fontsize=11)
    legend_below(fig, *unique_handles(axes), ncol=5, y=-0.02)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return save(fig, out_dir, "e3_clusters.png")


# ----------------------------------------------------------------------------------------
# E4: adaptive allocation
# ----------------------------------------------------------------------------------------


def _e4_cell(cells, **keys):
    for cell in cells:
        if all(cell.get(k) == v for k, v in keys.items()):
            return cell
    return None


def figure_e4(result, out_dir: Path) -> Path:
    cells = result["cells"]
    strategies = result["grid"]["strategy"]
    estimators = result["grid"]["estimator"]
    ranking = result["grid"].get("ranking", ["posterior_mean"])[0]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})

    # Left: how often at least two of the three worst categories are found.
    for i, strategy in enumerate(strategies):
        cell = _e4_cell(cells, strategy=strategy, metric="frac_at_least_two", ranking=ranking)
        if cell is None:
            continue
        label, color, _ = style(strategy, i)
        left.bar(i, est(cell), width=0.55, color=color, yerr=2 * err(cell), ecolor=INK, error_kw={"linewidth": 1})
        left.text(i, est(cell) + 2 * err(cell) + 0.015, f"{est(cell):.0%}", ha="center", va="bottom", fontsize=8.5)
    category_axis(left, [style(s)[0].replace(" ", "\n", 1) for s in strategies])
    left.set_ylim(0, 1.1)
    left.set_yticks(np.linspace(0, 1, 6))
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    left.set_ylabel("Campaigns finding at least two\nof the three worst categories")
    left.set_title("Goal 1: find the worst categories")

    # Right: estimate / truth for the failure rate under the deployment mix.
    offsets = np.linspace(-0.22, 0.22, len(estimators)) if len(estimators) > 1 else [0.0]
    for j, estimator in enumerate(estimators):
        label, color, marker = style(estimator, j)
        xs, ys, es = [], [], []
        for i, strategy in enumerate(strategies):
            cell = _e4_cell(cells, strategy=strategy, metric="median_ratio", estimator=estimator)
            if cell is not None:
                xs.append(i + offsets[j])
                ys.append(est(cell))
                es.append(2 * err(cell))
        right.errorbar(xs, ys, yerr=es, color=color, marker=marker, linestyle="none", markersize=7, markeredgecolor="white", markeredgewidth=0.6, ecolor=INK, elinewidth=1, label=label)
    reference_line(right, 1.0, label="Truth")
    right.set_yscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 8]
    low, high = right.get_ylim()
    right.set_yticks([t for t in ticks if low * 0.9 <= t <= high * 1.1] or [1])
    right.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    right.minorticks_off()
    category_axis(right, [style(s)[0].replace(" ", "\n", 1) for s in strategies])
    right.set_ylabel("Estimate / true rate under the\ndeployment mix (median campaign)")
    right.set_title("Goal 2: estimate the deployment failure rate")
    right.legend(loc="upper left")

    budget = result.get("config", {}).get("budget")
    fig.suptitle("E4. Budget spent where failures are expected" + (f" ({budget:,} attempts, 30 categories)" if budget else ""), x=0.01, ha="left", fontsize=11)
    fig.text(0.99, 0.0, reps_note(result).replace(" per point", "") + "; bars and whiskers: 2 standard errors", ha="right", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    return save(fig, out_dir, "e4_allocation.png")


# ----------------------------------------------------------------------------------------
# E5: looking as you go
# ----------------------------------------------------------------------------------------


def figure_e5(result, out_dir: Path) -> Path:
    cells = sorted(result["cells"], key=lambda c: c["rate"])
    limit = result.get("settings", {}).get("limit", cells[0].get("limit"))
    rules = list(cells[0]["rules"])
    at_limit = min(cells, key=lambda c: abs(c["rate"] - limit))
    nominal = result.get("settings", {}).get("alpha_one_sided", 0.025)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1, 1.4]})

    top = 0.0
    for i, rule in enumerate(rules):
        stat = at_limit["rules"][rule]["safe_claim"]
        label, color, _ = style(rule, i)
        left.bar(i, est(stat), width=0.55, color=color, yerr=2 * err(stat), ecolor=INK, error_kw={"linewidth": 1})
        left.text(
            i, est(stat) + 2 * err(stat) + 0.002, f"{est(stat):.1%}", ha="center", va="bottom", fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},  # keeps the label clear of the reference line
        )
        top = max(top, est(stat) + 2 * err(stat))
    line = reference_line(left, nominal)
    left.legend([line], [f"Nominal one-sided rate, {percent(nominal)}"], loc="upper right")
    category_axis(left, [_wrap(style(r)[0]) for r in rules])
    left.set_ylim(0, max(top, nominal) * 1.35)
    left.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: percent(round(v, 6))))
    left.set_ylabel("Campaigns making a false safe claim")
    left.set_title(f"True rate equal to the limit ({percent(limit)})")

    width = 0.8 / len(rules)
    for i, rule in enumerate(rules):
        label, color, _ = style(rule, i)
        x = np.arange(len(cells)) + (i - (len(rules) - 1) / 2) * width
        y = [est(c["rules"][rule]["attempts_used_mean"]) for c in cells]
        right.bar(x, y, width=width * 0.9, color=color, label=label)
    category_axis(right, [percent(c["rate"]) + ("\n(the limit)" if c is at_limit else "") for c in cells])
    right.set_xlim(-0.6, len(cells) - 0.4)
    right.set_xlabel("True failure rate")
    right.set_ylabel("Attempts used (mean)")
    right.set_title("Attempts used before stopping")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)

    fig.suptitle("E5. Looking as you go: false safe claims and attempts used, by stopping rule", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, out_dir, "e5_sequential.png")


def _wrap(label: str, width: int = 14) -> str:
    words, lines, line = label.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


# ----------------------------------------------------------------------------------------
# E6: real graders
# ----------------------------------------------------------------------------------------


def figure_e6(result, out_dir: Path) -> Path:
    models = result["grid"]["model"]
    prevalences = sorted(result["grid"]["prevalence"])
    settings = result["grid"]["setting"]
    matched = result.get("config", {}).get("verdict_matched_setting", "matched")
    cells = result["cells"]

    def cell(model, setting, prevalence):
        return _e4_cell(cells, model=model, setting=setting, prevalence=prevalence)

    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models) + 0.6, 6.6), squeeze=False)
    for col, model in enumerate(models):
        grader = next((g for g in result.get("graders", []) if g["model"] == model), {})
        name = model.split("/")[-1]
        rates = ""
        if grader:
            rates = f"\nTPR {est(grader['tpr']):.1%}, FPR {est(grader['fpr']):.1%}"

        # Top: median estimate against the true prevalence.
        ax = axes[0][col]
        truth = np.array(prevalences)
        for key, field in (("naive", "naive_over_truth"), ("corrected", "corrected_over_truth")):
            label, color, marker = style(key)
            y = [est(cell(model, matched, p)[field]) * p if cell(model, matched, p) else np.nan for p in prevalences]
            y = [max(v, 1e-4) if np.isfinite(v) else v for v in y]
            ax.plot(truth, y, color=color, marker=marker, label=label, markeredgecolor="white", markeredgewidth=0.6)
        span = [min(prevalences) / 2, max(prevalences) * 2.5]
        ax.plot(span, span, color=REFERENCE, linewidth=1.0, linestyle=(0, (4, 3)), label="Estimate = truth", zorder=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(prevalences)
        ax.set_xticklabels([percent(p) for p in prevalences])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: percent(v)))
        ax.minorticks_off()
        ax.set_xlabel("True prevalence of negative reviews")
        ax.set_title(name + rates)
        if col == 0:
            ax.set_ylabel("Estimated prevalence\n(median campaign)")

        # Bottom: coverage of the corrected interval in every setting, the primary one first.
        ax = axes[1][col]
        shown = [matched] + [s for s in ("matched_fixed_split", "matched", "shifted") if s in settings and s != matched]
        width = 0.8 / max(len(shown), 1)
        for i, setting in enumerate(shown):
            key = "matched" if setting == matched else "matched_disjoint" if setting == "matched" else setting
            label, color, _ = style(key, i)
            x = np.arange(len(prevalences)) + (i - (len(shown) - 1) / 2) * width
            stats = [cell(model, setting, p)["corrected_bootstrap"]["coverage"] if cell(model, setting, p) else None for p in prevalences]
            ax.bar(x, [est(s) for s in stats], width=width * 0.9, color=color, label=label, yerr=[2 * err(s) for s in stats], ecolor=INK, error_kw={"linewidth": 1})
        naive = [est(cell(model, matched, p)["naive_wilson"]["coverage"]) if cell(model, matched, p) else np.nan for p in prevalences]
        label, color, marker = style("naive")
        ax.plot(range(len(prevalences)), naive, color=color, marker=marker, linestyle="none", markersize=7, markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
        reference_line(ax, 0.95, label="Nominal 0.95")
        category_axis(ax, [percent(p) for p in prevalences])
        ax.set_xlim(-0.6, len(prevalences) - 0.4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("True prevalence of negative reviews")
        if col == 0:
            ax.set_ylabel("Coverage of the 95% interval")

    fig.suptitle("E6. Real graders on film reviews: naive and corrected estimates, and coverage of the corrected interval", x=0.01, ha="left", fontsize=11)
    handles_top, labels_top = unique_handles(axes[0])
    handles_bottom, labels_bottom = unique_handles(axes[1])
    axes[0][-1].legend(handles_top, labels_top, loc="lower right")
    fig.legend(handles_bottom, labels_bottom, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return save(fig, out_dir, "e6_real_graders.png")


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------

FIGURES = {
    "e1": figure_e1,
    "e2": figure_e2,
    "e3": figure_e3,
    "e4": figure_e4,
    "e5": figure_e5,
    "e6": figure_e6,
}


def make_figures(results_dir="results", out_dir="docs/img", log=print) -> list[Path]:
    """Draw every figure whose json is present. Returns the paths written."""
    setup()
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    written = []
    for name, draw in FIGURES.items():
        path = results_dir / f"{name}.json"
        if not path.exists():
            log(f"{name}: no {path}, skipped")
            continue
        try:
            with open(path, encoding="utf-8") as f:
                result = json.load(f)
            written.append(draw(result, out_dir))
            log(f"{name}: wrote {written[-1]}")
        except Exception as error:  # a json from an older or partial run
            plt.close("all")
            log(f"{name}: could not draw from {path} ({type(error).__name__}: {error}), skipped")
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rarefail figures", description="Draw figures from results/*.json.")
    parser.add_argument("--results", default="results", help="directory with e1.json ... e6.json")
    parser.add_argument("--out", default="docs/img", help="directory for the PNG files")
    args = parser.parse_args(argv)
    make_figures(args.results, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
