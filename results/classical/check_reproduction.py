#!/usr/bin/env python3
"""Confirm that re-running the classical experiments reproduces the deposited tables.

The numeric results in results/classical/ are the ones the manuscript quotes. This
script re-runs the pipeline and compares column names, row counts and values
against the stored files, so the claim that the package reproduces its own tables
can be checked rather than asserted.

    python results/classical/check_reproduction.py --data "$(pwd)/data/raw"

Tolerance is 0.001 on raw values. Larger differences mean something has changed;
differences in the fourth decimal are ordinary floating-point variation between
library versions and can still flip a printed value that sits on a rounding
boundary, which is why the manuscript verifier compares at two decimals.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = {
    "calibration_summary.csv": "calibration",
    "learners_summary.csv": "learners",
    "learners_statistics.csv": "learners",
    "methods_summary.csv": "methods",
    "leakage_ablation.csv": "leakage",
    "subgroup_coverage.csv": "subgroup",
}


def compare(new: Path, old: Path, tol: float):
    a, b = pd.read_csv(new), pd.read_csv(old)
    problems = []
    if list(a.columns) != list(b.columns):
        problems.append(f"columns differ: {list(a.columns)} vs {list(b.columns)}")
    if len(a) != len(b):
        problems.append(f"row count differs: {len(a)} vs {len(b)}")
    if not problems:
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
        key = [c for c in a.columns if c not in num]
        a2 = a.sort_values(key).reset_index(drop=True)
        b2 = b.sort_values(key).reset_index(drop=True)
        d = (a2[num] - b2[num]).abs().max().max()
        if pd.notna(d) and d > tol:
            problems.append(f"max value difference {d:.6f} exceeds {tol}")
        return problems, d
    return problems, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the dataset repository")
    ap.add_argument("--repeats", type=int, default=20,
                    help="must match the deposited run (20) for the comparison "
                         "to mean anything; a smaller value only checks that the "
                         "pipeline runs")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--skip-run", action="store_true",
                    help="compare against an existing run instead of re-running")
    ap.add_argument("--deposited", default=None,
                    help="directory holding the deposited tables "
                         "(defaults to the directory of this script)")
    args = ap.parse_args()

    # the experiment script writes into results_out/tables relative to the
    # working directory, so run it there and read the result back from there
    work = Path.cwd()

    # experiments_classical imports the conformal module; make it importable
    # whether the script is run from here or from the repository root
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    sys.path.insert(0, str(HERE))

    if not args.skip_run:
        exps = sorted({v for v in TABLES.values()})
        cmd = [sys.executable, str(HERE / "experiments_classical.py"),
               "--exp", *exps, "--repeats", str(args.repeats), "--data", args.data]
        if args.repeats != 20:
            print(f"NOTE: running with {args.repeats} repeats; the deposited "
                  f"tables were produced with 20, so value differences below "
                  f"are expected and only the column and row checks are "
                  f"meaningful.\n")
        print("running:", " ".join(cmd))
        subprocess.run(cmd, cwd=work, check=True)

    deposited = Path(args.deposited) if args.deposited else HERE
    produced = work / "results_out" / "tables"
    failures = 0
    for name in TABLES:
        new, old = produced / name, deposited / name
        if not new.exists():
            print(f"  {name:<32} NOT PRODUCED"); failures += 1; continue
        problems, d = compare(new, old, args.tol)
        if problems:
            print(f"  {name:<32} MISMATCH"); [print("      " + p) for p in problems]
            failures += 1
        else:
            print(f"  {name:<32} matches (max diff {d:.6f})")

    print()
    if failures:
        print(f"{failures} table(s) do not reproduce."); sys.exit(1)
    print("All deposited classical tables reproduce from the pipeline.")


if __name__ == "__main__":
    main()
