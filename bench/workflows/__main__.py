"""CLI for the workflow evals. See bench/workflows/__init__.py for examples."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from bench import run as benchrun
from bench.workflows import SUITES
from bench.workflows.core import ARMS, NEEDS_CLOUD, calibration_entries, report, run_cells

if str(benchrun.SRC) not in sys.path:
    sys.path.insert(0, str(benchrun.SRC))
from subcortex import calibration  # noqa: E402
from subcortex.config import xdg_data_dir  # noqa: E402

DEFAULT_CALIBRATION = xdg_data_dir() / "calibration.json"


def cmd_list(_: argparse.Namespace) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="wf-list-"))
    try:
        for name, suite in SUITES.items():
            print(f"{name}: {suite.workflow} ({suite.persona})\n    {suite.description}")
            for case in suite.materialize(tmp / name):
                print(f"    - {case.id}: {case.title}  [arms: {', '.join(case.arms)}]"
                      + ("  [sensitive data]" if case.sensitive else ""))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\narms: local (needs --endpoint), cloud (needs --cloud), hybrid-tool and hybrid-draft (need both)")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.matrix.exists():
        sys.exit(f"{args.matrix} not found: cp bench/matrix.example.toml bench/matrix.toml and edit it")
    m = benchrun.load_matrix(args.matrix)
    unknown = set(args.suite or []) - set(SUITES)
    if unknown:
        sys.exit(f"unknown suite(s): {', '.join(sorted(unknown))}; see `python -m bench.workflows list`")
    arms = args.arm or list(ARMS)
    if not args.cloud and any(a in NEEDS_CLOUD for a in arms) and not args.all_clouds:
        arms = [a for a in arms if a not in NEEDS_CLOUD]
        print("no --cloud given: running local-only arms (pass --cloud MODEL or --all-clouds for the others)")
    if not arms:
        sys.exit("nothing to run")
    cloud = None if args.all_clouds else (args.cloud or [])
    sel = {"suite": args.suite, "case": args.case, "arm": arms, "cloud": cloud, "endpoint": args.endpoint}
    if cloud == [] and not any(a in NEEDS_CLOUD for a in arms):
        sel["cloud"] = []
    cal = None if args.no_calibration else (args.calibration or DEFAULT_CALIBRATION)
    if cal is not None and not cal.exists():
        if args.calibration:
            sys.exit(f"{cal} not found")
        cal = None
    if "hybrid-tool" in arms:
        print(f"hybrid-tool agents see measured accuracy from: {cal or 'nothing (no calibration file)'}")
    if args.no_warmup:
        m = {**m, "run": {**m["run"], "warm_cache": False}}
    out = run_cells(SUITES, sel, m, args.repeat, dry_run=args.dry_run, calibration=cal)
    return 0 if out or args.dry_run else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    entries = calibration_entries(args.dirs)
    if not entries:
        sys.exit("no local-arm runs with scores in those directories")
    print(f"{'model':<20}{'kind':<18}{'quality':>8}{'worst':>7}  cases")
    for e in entries:
        print(f"{e['model']:<20}{e['kind']:<18}{e['quality']:>8.2f}{e['worst']:>7.2f}  "
              + ", ".join(f"{c.split('/')[1]} {q:.2f}" for c, q in e["cases"].items()))
    if args.dry_run:
        return 0
    calibration.merge(args.out, entries)
    print(f"\nwrote {len(entries)} entries to {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.workflows", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list suites, cases and arms")
    r = sub.add_parser("run", help="run selected cells")
    r.add_argument("--matrix", type=Path, default=benchrun.BENCH / "matrix.toml")
    r.add_argument("--suite", action="append", help="suite name (repeatable; default all)")
    r.add_argument("--case", action="append", help="case id (repeatable; default all)")
    r.add_argument("--arm", action="append", choices=ARMS, help="arm (repeatable; default all)")
    r.add_argument("--cloud", action="append", help="frontier model id, e.g. claude-haiku-5-5 (repeatable)")
    r.add_argument("--all-clouds", action="store_true", help="every [[cloud]] in the matrix")
    r.add_argument("--endpoint", action="append", help="local endpoint name from the matrix (repeatable; default all)")
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--dry-run", action="store_true", help="print the plan without running anything")
    r.add_argument("--calibration", type=Path, default=None,
                   help=f"calibration file shown to hybrid-tool agents (default {DEFAULT_CALIBRATION} if it exists)")
    r.add_argument("--no-calibration", action="store_true", help="show hybrid-tool agents no measured accuracy")
    r.add_argument("--no-warmup", action="store_true",
                   help="skip the prompt-cache warm-up before each cloud run (costs then depend on run order)")
    c = sub.add_parser("calibrate", help="write measured local-model accuracy per kind of work from local-arm runs")
    c.add_argument("dirs", type=Path, nargs="+", help="results directories (later ones win per case)")
    c.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION)
    c.add_argument("--dry-run", action="store_true", help="print the entries without writing them")
    rp = sub.add_parser("report", help="rebuild summary.md for a results directory")
    rp.add_argument("dir", type=Path)
    an = sub.add_parser("analyze", help="explain runs in plain sentences: verdicts, side-by-side, run cards")
    an.add_argument("dirs", type=Path, nargs="+", help="results directories (cloud-only baselines can come from any)")
    an.add_argument("--out", type=Path, help="default: analysis.md in the newest directory")
    args = ap.parse_args()
    if args.cmd == "analyze":
        from bench.workflows.analyze import analyze
        print(analyze(args.dirs, args.out))
        return 0
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "calibrate":
        return cmd_calibrate(args)
    if args.cmd == "report":
        report(args.dir)
        return 0
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
