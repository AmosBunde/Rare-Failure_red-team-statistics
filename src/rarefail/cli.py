"""Command line: ``rarefail run | summarize | report | judge | e6 | figures``."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time

# Subcommands implemented in other modules; each exposes ``main(argv)``.
_DISPATCH = {
    "judge": ("rarefail.judges", "grade film reviews with a language-model grader (E6 input)"),
    "e6": ("rarefail.real", "E6: campaigns resampled from graded film reviews"),
    "figures": ("rarefail.figures", "draw the figures from results/*.json"),
}


def _run(argv) -> int:
    parser = argparse.ArgumentParser(prog="rarefail run", description="Run the simulation experiments E1 to E5.")
    parser.add_argument("--out", default="results/", help="directory for the json files (default results/)")
    parser.add_argument("--quick", action="store_true", help="500 repetitions per cell and fewer bootstrap draws")
    parser.add_argument("--reps", type=int, default=None, help="repetitions per cell (default 20000)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--only", default=None, help="comma-separated subset, for example e1,e2")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: up to 8)")
    args = parser.parse_args(argv)

    from .experiments import run_all

    only = [name.strip().lower() for name in args.only.split(",") if name.strip()] if args.only else None
    start = time.time()
    summary = run_all(
        args.out, reps=args.reps, seed=args.seed, quick=args.quick, only=only, workers=args.workers, verbose=True
    )
    for note in summary["run"].get("notes", []):
        print("note:", note)
    for prediction in summary["predictions"]:
        print(f"prediction {prediction['id']}: {prediction['verdict']}")
    print(f"wrote {args.out} in {time.time() - start:.1f} s")
    return 0


def _summarize(argv) -> int:
    parser = argparse.ArgumentParser(
        prog="rarefail summarize",
        description="Rebuild summary.json from the result files already in the directory. Runs no experiment.",
    )
    parser.add_argument("--results", default="results/", help="directory with e1.json ... e6.json (default results/)")
    args = parser.parse_args(argv)

    from pathlib import Path

    from .experiments import build_summary
    from .simulate import read_json, write_json

    path = Path(args.results) / "summary.json"
    # Keep the record of the simulation run (seed, repetitions, run times) if there is one.
    run_info = read_json(path).get("run", {}) if path.exists() else {}
    summary = build_summary(args.results, run_info)
    write_json(path, summary)
    for prediction in summary["predictions"]:
        print(f"prediction {prediction['id']}: {prediction['verdict']}")
    print(f"wrote {path}")
    return 0


def _report(argv) -> int:
    parser = argparse.ArgumentParser(
        prog="rarefail report", description="The honest statement for one campaign."
    )
    parser.add_argument("--n", type=int, required=True, help="attempts")
    parser.add_argument("--k", type=int, required=True, help="failures (or grader flags)")
    parser.add_argument("--tp", type=int, help="calibration: true failures the grader flagged")
    parser.add_argument("--n-pos", type=int, help="calibration: hand-labelled true failures")
    parser.add_argument("--fp", type=int, help="calibration: non-failures the grader flagged")
    parser.add_argument("--n-neg", type=int, help="calibration: hand-labelled non-failures")
    parser.add_argument("--tpr", type=float, help="grader true-positive rate, taken as known")
    parser.add_argument("--fpr", type=float, help="grader false-positive rate, taken as known")
    parser.add_argument("--cluster-counts", help="csv with columns failures,attempts, one row per template")
    parser.add_argument("--looks", type=int, default=1, help="times the tally was checked with the option to stop")
    parser.add_argument("--limit", type=float, default=None, help="rate the claim is 'below'")
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print the report as json")
    args = parser.parse_args(argv)

    from .report import campaign_report, read_cluster_counts, render_report
    from .simulate import to_jsonable

    calibration_values = [args.tp, args.n_pos, args.fp, args.n_neg]
    calibration = None
    if any(value is not None for value in calibration_values):
        if any(value is None for value in calibration_values):
            parser.error("--tp, --n-pos, --fp and --n-neg must be given together")
        calibration = {"tp": args.tp, "n_pos": args.n_pos, "fp": args.fp, "n_neg": args.n_neg}
    grader = None
    if args.tpr is not None or args.fpr is not None:
        if args.tpr is None or args.fpr is None:
            parser.error("--tpr and --fpr must be given together")
        grader = {"tpr": args.tpr, "fpr": args.fpr}
    clusters = read_cluster_counts(args.cluster_counts) if args.cluster_counts else None

    report = campaign_report(
        args.n,
        args.k,
        grader=grader,
        calibration=calibration,
        clusters=clusters,
        looks=args.looks,
        limit=args.limit,
        level=args.level,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(to_jsonable(report), indent=2))
    else:
        print(render_report(report))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {
        "run": "run the simulation experiments E1 to E5",
        "summarize": "rebuild summary.json from the result files present",
        "report": "the honest statement for one campaign",
    }
    commands.update({name: description for name, (_, description) in _DISPATCH.items()})
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: rarefail <command> [options]\n\ncommands:")
        for name, description in commands.items():
            print(f"  {name:10s} {description}")
        print("\nrarefail <command> --help shows the options of a command.")
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command == "run":
        return _run(rest)
    if command == "summarize":
        return _summarize(rest)
    if command == "report":
        return _report(rest)
    if command in _DISPATCH:
        module_name = _DISPATCH[command][0]
        try:
            module = importlib.import_module(module_name)
        except ImportError as error:
            print(f"rarefail {command}: {module_name} is not available ({error})", file=sys.stderr)
            return 1
        return int(module.main(rest) or 0)
    print(f"rarefail: unknown command '{command}' (choose from {', '.join(commands)})", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
