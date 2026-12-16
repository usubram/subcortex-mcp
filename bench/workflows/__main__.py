"""CLI for the workflow evals. See bench/workflows/__init__.py for examples."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from bench import run as benchrun
from bench.workflows import SUITES
from bench.workflows.core import ARMS, NEEDS_CLOUD, report, run_cells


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
    out = run_cells(SUITES, sel, m, args.repeat, dry_run=args.dry_run)
    return 0 if out or args.dry_run else 1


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
    rp = sub.add_parser("report", help="rebuild summary.md for a results directory")
    rp.add_argument("dir", type=Path)
    args = ap.parse_args()
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "report":
        report(args.dir)
        return 0
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
