#!/usr/bin/env python3
"""
experiments_seera.py — SEERA under the same protocol as SiP.

SEERA (Mustafa & Osman, PROMISE 2020) holds 120 software projects from 42
organisations, collected outside the PROMISE tradition and spanning 1993-2019.
It is the modern, multi-organisation dataset the classical benchmarks lack.

Three properties make it directly comparable to the SiP analysis:

  Actual effort      the target, in person-hours, populated for all 120 rows
  Estimated effort   an organisational estimate recorded for all 120 rows, so
                     the expert / model / model+expert arms carry over
  Organization id    42 groups, enabling a grouped split
  Year of project    1993-2019, enabling a temporal split

Post-hoc attributes are dropped: actual duration and the realised gain/loss
percentage are not available at estimation time. Estimated duration and
estimated size are kept, being available a priori.

Usage
-----
    python experiments_seera.py --path "SEERA cost estimation dataset.xlsx"
"""
import argparse, os, sys, math, warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal_see import SplitConformal, evaluate_intervals, _q_upper

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

TARGET = "Actual effort"
EXPERT = "Estimated effort"
GROUP = "Organization id"
TIME = "Year of project"
# measured after the project finished, or derived from the target
POST_HOC = ["Actual duration", "% project gain (loss)", "ProjID"]


def load_seera(path):
    d = pd.read_excel(path, header=1)
    d.columns = [c.strip() for c in d.columns]
    d = d.replace("?", np.nan)
    y = pd.to_numeric(d[TARGET], errors="coerce")
    keep = y.notna() & (y > 0)
    d, y = d.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    drop = [TARGET] + [c for c in POST_HOC if c in d.columns]
    X = d.drop(columns=drop)
    for c in X.columns:                     # numeric-looking object columns
        conv = pd.to_numeric(X[c], errors="coerce")
        if not pd.api.types.is_numeric_dtype(X[c]) and conv.notna().mean() > 0.8:
            X[c] = conv
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return d, X, y.values.astype(float), cats


def pipe(cats):
    return Pipeline([
        ("pre", ColumnTransformer(
            [("num", SimpleImputer(strategy="median"),
              lambda f: [c for c in f.columns if c not in cats]),
             ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                               ("o", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), cats)],
            remainder="drop")),
        ("model", RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=2))])


def splits(kind, n, groups, order, repeats, train_frac=0.75):
    if kind == "random":
        for seed in range(repeats):
            idx = np.random.default_rng(seed).permutation(n)
            cut = int(train_frac * n)
            yield idx[:cut], idx[cut:]
    elif kind == "grouped":
        for tr, te in GroupShuffleSplit(n_splits=repeats, train_size=train_frac,
                                        random_state=0).split(np.arange(n),
                                                              groups=groups):
            yield tr, te
    elif kind == "temporal":
        o = np.argsort(order, kind="stable")
        cut = int(train_frac * n)
        for _ in range(repeats):
            yield o[:cut], o[cut:]


def conformalise_expert(y_fit, e_fit, e_te, alpha):
    q = _q_upper(np.abs(np.log(y_fit) - np.log(e_fit)), alpha, "expert")
    p = e_te.astype(float)
    return p, p / math.exp(q), p * math.exp(q)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="results_seera")
    args = ap.parse_args()

    d, X, y, cats = load_seera(args.path)
    groups = d[GROUP].values
    order = pd.to_numeric(d[TIME], errors="coerce").values
    print(f"  SEERA: {len(y)} projects, {X.shape[1]} features ({len(cats)} categorical), "
          f"{d[GROUP].nunique()} organisations, {int(np.nanmin(order))}-{int(np.nanmax(order))}")
    print(f"  effort {y.min():.0f}-{y.max():.0f} person-hours, median {np.median(y):.0f}")

    rows = []
    for split_kind in ("random", "grouped", "temporal"):
        cals = ("random",) if split_kind == "random" else ("random", "recent")
        for cal in cals:
            for arm in ("expert", "model", "model+expert"):
                Xa = X if arm != "model" else X.drop(columns=[EXPERT])
                acc = []
                for fit, te in splits(split_kind, len(y), groups, order, args.repeats):
                    if len(te) < 10 or len(fit) < 30:
                        continue
                    if arm == "expert":
                        p, lo, hi = conformalise_expert(
                            y[fit], d[EXPERT].values[fit].astype(float),
                            d[EXPERT].values[te].astype(float), args.alpha)
                    else:
                        co = order[fit] if cal == "recent" else None
                        m = SplitConformal(pipe(cats), alpha=args.alpha,
                                           random_state=len(acc),
                                           cal_order=co).fit(Xa.iloc[fit], y[fit])
                        p, lo, hi, _ = m.predict_interval(Xa.iloc[te])
                    acc.append(evaluate_intervals(y[te], p, lo, hi, args.alpha))
                if not acc:
                    continue
                a = pd.DataFrame(acc)
                rows.append(dict(split=split_kind, cal=cal, arm=arm,
                                 n_splits=len(acc), n_test=int(len(te)),
                                 coverage=a.coverage.mean() * 100,
                                 coverage_sd=a.coverage.std() * 100,
                                 k_gmean=a.k_gmean.mean(),
                                 interval_score=a.interval_score.mean(),
                                 MAE=a.MAE.mean(), Pred25=a.Pred25.mean() * 100,
                                 unbounded=a.unbounded_frac.mean()))
                r = rows[-1]
                print(f"  {split_kind:<9}cal={cal:<7}{arm:<13} "
                      f"cov {r['coverage']:5.1f} +/- {r['coverage_sd']:4.1f}  "
                      f"k={r['k_gmean']:6.2f}  Pred25={r['Pred25']:5.1f}%", flush=True)

    os.makedirs(args.out, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, "seera_main.csv"), index=False)
    print(f"\n  saved -> {args.out}/seera_main.csv")
    print()
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
