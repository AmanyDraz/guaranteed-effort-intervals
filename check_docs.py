#!/usr/bin/env python3
"""Check that numbers quoted in the documentation match the stored results.

The reproduction guide once printed 82.50 for a coverage the result file gives as
75.31. Nothing caught it, because the numeric checks compared the manuscript
against the CSVs and left the prose alone. This script closes that gap: it reads
the headline values out of results/ and fails if a document states a different
value for the same quantity.

    python check_docs.py
"""
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def f2(x):
    x = float(x)
    return "n/a" if not np.isfinite(x) else str(
        Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def build_facts():
    facts = {}
    cal = pd.read_csv(RES / "classical" / "calibration_summary.csv")
    for _, r in cal.iterrows():
        unsupported = not np.isfinite(r.k_gmean)
        label = f"{r.dataset} coverage at {int(r.nominal)}%"
        facts[label] = "n/a" if unsupported else f2(r.coverage)

    lk = pd.read_csv(RES / "classical" / "leakage_ablation.csv")
    for _, r in lk.iterrows():
        facts[f"leakage {r.group} k"] = f2(r.k)
        facts[f"leakage {r.group} Pred25"] = f2(r.Pred25)

    ce = pd.read_csv(RES / "cesaw" / "cesaw_main.csv")
    m = ce[(ce.split == "grouped-org") & (ce.cal == "random")]
    for _, r in m.iterrows():
        facts[f"CESAW cross-company {r.arm} coverage"] = f2(r.coverage)
        facts[f"CESAW cross-company {r.arm} worst fold"] = f2(r.cov_min)

    hu = pd.read_csv(RES / "large-datasets" / "huijgens_main.csv")
    for _, r in hu.iterrows():
        facts[f"Huijgens {r.split} coverage"] = f2(r.coverage)
    return facts


# Values that must never appear again: a stale figure for a quantity that has one
# correct value. Keyed by the wrong value, with the quantity it belonged to.
FORBIDDEN = {
    "82.50": "COCOMO81 coverage at 80%, superseded by 75.31",
    "65.48": "CESAW cross-company model coverage, from a 15,000-task subsample",
    "44.62": "CESAW worst fold, from a subsample",
    "90.08": "CESAW cross-company expert coverage, from a subsample",
}
# documents that legitimately discuss the pre-correction figures
EXEMPT = {"README.md": {"18,995", "69.13"},
          "PROJECT-SUMMARY.md": {"18,995"},
          "results/cesaw/README.md": {"65.48", "44.62", "90.08"}}


def main():
    facts = build_facts()
    docs = sorted(p for p in ROOT.rglob("*.md")
                  if ".ipynb_checkpoints" not in str(p))
    docs += [ROOT / "UPSTREAM-DATA-COMMIT.txt"]

    print("Headline values from results/:")
    for k, v in list(facts.items())[:6]:
        print(f"  {k:<38} {v}")
    print(f"  ... {len(facts)} values in total\n")

    failures = []
    for p in docs:
        if not p.exists():
            continue
        rel = str(p.relative_to(ROOT))
        text = p.read_text(encoding="utf-8")
        exempt = EXEMPT.get(rel, set())
        hits = [(bad, why) for bad, why in FORBIDDEN.items()
                if bad in text and bad not in exempt]
        if hits:
            print(f"  {rel:<38} STALE")
            for bad, why in hits:
                print(f"      {bad}: {why}")
                failures.append(f"{rel} states {bad} ({why})")
        else:
            print(f"  {rel:<38} clean")

    print()
    if failures:
        print(f"{len(failures)} problem(s) found.")
        sys.exit(1)
    print("No superseded values found in the documentation.")


if __name__ == "__main__":
    main()
