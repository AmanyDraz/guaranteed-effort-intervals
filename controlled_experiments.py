#!/usr/bin/env python3
"""Two controlled experiments carried out as internal methodological checks.

1. Mondrian calibration, with the prediction model held fixed.

   The subgroup experiment in experiments_classical.py builds a fresh
   SplitConformal inside each size band, which refits the regressor on that
   band's rows. Any difference it shows therefore mixes a calibration change
   with a model change and a training-size change. This script fits one model
   on the whole fitting set and then compares two ways of turning its residuals
   into a quantile: pooled, and one quantile per size band.

2. A common calibration sample across the predictor arms.

   In the arm comparison the expert arm needs no training, so its scores are
   computed on the whole fitting set, while the model arms reserve part of that
   set. This script gives every arm the same calibration rows and the same
   calibration size, so the comparison isolates the predictor.

    python controlled_experiments.py --data /path/to/datasets
    python controlled_experiments.py --data /path/to/datasets --exp mondrian

Writes into results/controlled/.
"""
import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results" / "classical"))
sys.path.insert(0, str(ROOT / "results" / "large-datasets"))
sys.path.insert(0, str(ROOT / "results" / "cesaw"))

from conformal_see import min_calibration_size  # noqa: E402

OUT = ROOT / "results" / "controlled"


def conformal_q(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


# ------------------------------------------------------------------ Mondrian
def mondrian(args):
    import experiments_classical as E
    E.DATA = args.data
    sets = E.load_datasets()
    rows = []

    for name, (X, y, cats, size_attr) in sets.items():
        Xc, yv = E.clean_rows(X, y)
        base = E.learners(cats)["RandomForest"]
        need = min_calibration_size(args.alpha)

        acc = {s: {g: [] for g in range(3)} for s in ("pooled", "mondrian")}
        overall = {s: [] for s in ("pooled", "mondrian")}
        width = {s: [] for s in ("pooled", "mondrian")}
        score = {s: [] for s in ("pooled", "mondrian")}
        all_bands = 0          # repeats where all three bands qualified
        any_band = 0           # repeats where at least one band qualified
        band_fits = 0          # total band-level calibrations performed

        for rep in range(args.repeats):
            rng = np.random.default_rng(rep)
            idx = rng.permutation(len(yv))
            n_te = int(0.25 * len(yv))
            te, rest = idx[:n_te], idx[n_te:]
            n_cal = max(need, int(0.33 * len(rest)))
            cal, fit = rest[:n_cal], rest[n_cal:]

            # ONE model, fitted once, shared by both calibration schemes
            # E.learners already returns a pipeline with its own preprocessor
            model = clone(base)
            model.fit(Xc.iloc[fit], np.log(yv[fit]))
            res_cal = np.abs(np.log(yv[cal]) - model.predict(Xc.iloc[cal]))
            pred_te = model.predict(Xc.iloc[te])

            # size bands from the fitting rows only
            s_all = pd.to_numeric(Xc[size_attr], errors="coerce").values
            edges = np.nanquantile(s_all[fit], [1 / 3, 2 / 3])
            band = lambda ix: np.digitize(s_all[ix], edges)

            q_pooled = conformal_q(res_cal, args.alpha)
            b_cal, b_te = band(cal), band(te)
            q_band = {}
            fitted_bands = 0
            for g in range(3):
                sel = b_cal == g
                if sel.sum() >= need:
                    q_band[g] = conformal_q(res_cal[sel], args.alpha)
                    fitted_bands += 1
                else:
                    q_band[g] = q_pooled          # fall back, and say so
            all_bands += fitted_bands == 3
            any_band += fitted_bands > 0
            band_fits += fitted_bands

            for scheme in ("pooled", "mondrian"):
                q = (np.full(len(te), q_pooled) if scheme == "pooled"
                     else np.array([q_band[g] for g in b_te]))
                lo, hi = np.exp(pred_te - q), np.exp(pred_te + q)
                inside = (yv[te] >= lo) & (yv[te] <= hi)
                overall[scheme].append(inside.mean())
                width[scheme].append(float(np.exp(np.mean(q) if np.ndim(q) == 0
                                                  else np.mean(q))))
                a = args.alpha
                w = hi - lo
                pen = (2 / a) * ((lo - yv[te]) * (yv[te] < lo)
                                 + (yv[te] - hi) * (yv[te] > hi))
                score[scheme].append(float(np.mean(w + pen)))
                for g in range(3):
                    sel = b_te == g
                    if sel.sum():
                        acc[scheme][g].append(inside[sel].mean())

        for scheme in ("pooled", "mondrian"):
            rows.append(dict(dataset=name, size_attribute=size_attr, scheme=scheme,
                             model="shared, fitted once per repeat",
                             overall=100 * np.mean(overall[scheme]),
                             **{f"band{g+1}": 100 * np.mean(acc[scheme][g])
                                for g in range(3) if acc[scheme][g]},
                             k_gmean=float(np.mean(width[scheme])),
                             interval_score=float(np.mean(score[scheme])),
                             repeats_all_bands_calibrated=all_bands,
                             repeats_any_band_calibrated=any_band,
                             band_calibrations=band_fits,
                             repeats=args.repeats))
        print(f"  {name:<12} at least one band calibrated separately in "
              f"{any_band}/{args.repeats} repeats; all three in "
              f"{all_bands}/{args.repeats}; {band_fits} band calibrations in total")

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "mondrian_controlled.csv", index=False)
    print()
    print(df.round(2).to_string(index=False))
    return df


# --------------------------------------------------------- common calibration
def common_calibration(args):
    import experiments_sip as S
    S.DATA = args.data
    df, feats, cats = S.load_sip(unit="task")
    y = pd.to_numeric(df["HoursActual"], errors="coerce").values.astype(float)
    expert = pd.to_numeric(df["HoursEstimate"], errors="coerce").values.astype(float)
    ok = np.isfinite(y) & (y > 0) & np.isfinite(expert) & (expert > 0)
    df, y, expert = df[ok].reset_index(drop=True), y[ok], expert[ok]
    X = df[feats]

    base = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=2)
    need = min_calibration_size(args.alpha)
    rows = []

    for rep in range(args.repeats):
        rng = np.random.default_rng(rep)
        idx = rng.permutation(len(y))
        n_te = int(0.25 * len(y))
        te, rest = idx[:n_te], idx[n_te:]
        n_cal = max(need, int(0.33 * len(rest)))
        cal, fit = rest[:n_cal], rest[n_cal:]   # identical rows for every arm

        arms = {}
        # expert: the recorded estimate, calibrated on the SAME rows as the models
        arms["expert"] = (np.log(expert[cal]), np.log(expert[te]))
        m = S.pipe(cats, 200) if hasattr(S, "pipe") else clone(base)
        m.fit(X.iloc[fit], np.log(y[fit]))
        arms["model"] = (m.predict(X.iloc[cal]), m.predict(X.iloc[te]))
        Xe = X.copy(); Xe["_expert"] = expert
        me = S.pipe(cats, 200) if hasattr(S, "pipe") else clone(base)
        me.fit(Xe.iloc[fit], np.log(y[fit]))
        arms["model+expert"] = (me.predict(Xe.iloc[cal]), me.predict(Xe.iloc[te]))

        for arm, (p_cal, p_te) in arms.items():
            q = conformal_q(np.abs(np.log(y[cal]) - p_cal), args.alpha)
            lo, hi = np.exp(p_te - q), np.exp(p_te + q)
            rows.append(dict(repeat=rep, arm=arm, n_cal=len(cal),
                             coverage=100 * np.mean((y[te] >= lo) & (y[te] <= hi)),
                             k=float(np.exp(q)),
                             Pred25=100 * np.mean(
                                 np.abs(y[te] - np.exp(p_te)) / y[te] <= 0.25)))

    df = pd.DataFrame(rows)
    s = (df.groupby("arm")
           .agg(n_cal=("n_cal", "first"), coverage=("coverage", "mean"),
                coverage_sd=("coverage", "std"), k=("k", "mean"),
                Pred25=("Pred25", "mean"))
           .reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "common_calibration_sip.csv", index=False)
    print(s.round(2).to_string(index=False))
    return s


# ------------------------------------------------------- CESAW identifiers
def cesaw_identifiers(args):
    """Does the cross-company drop depend on how person and team ids are coded?

    experiments_cesaw keeps person_key and team_key as numeric columns, which
    imposes an ordering the ids do not carry. Three codings are compared on the
    leave-one-organization-out split: numeric (as released), categorical, and
    dropped.
    """
    import experiments_cesaw as C
    C.DATA = args.data
    d = C.load_cesaw(args.data)
    y = pd.to_numeric(d[C.TARGET], errors="coerce").values.astype(float)
    rows = []
    orgs = [o for o in sorted(d["organization"].dropna().unique())
            if str(o).lower() != "unknown"]
    for coding in ("numeric", "categorical", "dropped"):
        feats = list(C.FEATURES)
        cats = list(C.CATS)
        if coding == "categorical":
            cats += ["person_key", "team_key"]
        elif coding == "dropped":
            feats = [f for f in feats if f not in ("person_key", "team_key")]
        for arm in ("expert", "model"):
            X = d[feats + [C.EXPERT]] if arm == "expert" else d[feats]
            covs = []
            for org in sorted(d["organization"].dropna().unique()):
                if str(org).lower() == "unknown":
                    continue
                te = (d["organization"] == org).values
                fit = ~te
                # every arm is calibrated on the SAME rows of the same size,
                # and the seed varies by fold as in the main experiment
                fi = np.where(fit)[0]
                # hash() is salted per process, so it cannot be used for a
                # reproducible seed; derive one deterministically instead
                seed = int(hashlib.md5(str(org).encode()).hexdigest()[:8], 16)
                idx = np.random.default_rng(seed).permutation(len(fi))
                n_cal = int(0.33 * len(fi))
                cal, tr = fi[idx[:n_cal]], fi[idx[n_cal:]]
                if arm == "expert":
                    e = pd.to_numeric(d[C.EXPERT], errors="coerce").values.astype(float)
                    q = conformal_q(np.abs(np.log(y[cal]) - np.log(e[cal])), args.alpha)
                    p_te = np.log(e[te])
                else:
                    m = C.pipe([c for c in cats if c in X.columns], args.trees)
                    m.fit(X.iloc[tr], np.log(y[tr]))
                    q = conformal_q(np.abs(np.log(y[cal]) - m.predict(X.iloc[cal])), args.alpha)
                    p_te = m.predict(X.iloc[te])
                lo, hi = np.exp(p_te - q), np.exp(p_te + q)
                covs.append(100 * np.mean((y[te] >= lo) & (y[te] <= hi)))
            rows.append(dict(coding=coding, arm=arm, folds=len(covs),
                             trees=args.trees, calibration="common rows, 33% of fold",
                             coverage=float(np.mean(covs)),
                             cov_min=float(np.min(covs)), cov_max=float(np.max(covs)),
                             **{f"fold_{o}": float(c) for o, c in zip(orgs, covs)}))
            print(f"  {coding:<12}{arm:<8} {np.mean(covs):6.2f}  "
                  f"[{np.min(covs):.2f}, {np.max(covs):.2f}]", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cesaw_identifier_sensitivity.csv", index=False)
    return df


# ------------------------------------------------- target-organization calibration
def target_calibration(args):
    """Can a small calibration sample from the target organization recover coverage?

    Leave-one-organization-out trains on the other companies and calibrates on
    them too, so both the model and its calibration are foreign to the test
    company. A deployment would usually be able to collect a few completed tasks
    from the target organization itself. This varies the size of that local
    calibration sample from 0, which is the setting reported in Table 15, up to
    500 tasks, and measures what it buys.

    The local calibration tasks are drawn from the earliest part of the target
    organization's stream and are excluded from its test set, so no task is used
    both to calibrate and to score.
    """
    import experiments_cesaw as C
    C.DATA = args.data
    d = C.load_cesaw(args.data)
    y = pd.to_numeric(d[C.TARGET], errors="coerce").values.astype(float)
    order = pd.to_datetime(d[C.TIME], errors="coerce") if hasattr(C, "TIME") \
        else pd.Series(range(len(d)))
    cats = list(C.CATS) + ["person_key", "team_key"]
    for c in ("person_key", "team_key"):
        d[c] = d[c].astype("string")
    feats = list(C.FEATURES)
    orgs = [o for o in sorted(d["organization"].dropna().unique())
            if str(o).lower() != "unknown"]
    rows = []

    for arm in ("expert", "model"):
        # the model arm is denied the planner estimate, as in Table 15
        X = d[feats]
        for n_local in (0, 50, 200, 1000):
            covs, ks = [], []
            for org in orgs:
                tgt = (d["organization"] == org).values
                src = ~tgt
                tgt_idx = np.where(tgt)[0]
                # earliest tasks of the target organization become local calibration
                tgt_sorted = tgt_idx[np.argsort(order.values[tgt_idx], kind="stable")]
                local = tgt_sorted[:n_local]
                test = tgt_sorted[n_local:]
                if len(test) < 200:
                    continue

                src_idx = np.where(src)[0]
                rng = np.random.default_rng(args.seed)
                perm = rng.permutation(len(src_idx))
                n_cal = int(0.33 * len(src_idx))
                cal_src, tr = src_idx[perm[:n_cal]], src_idx[perm[n_cal:]]

                if arm == "expert":
                    e = pd.to_numeric(d[C.EXPERT], errors="coerce").values.astype(float)
                    pred = lambda ix: np.log(e[ix])
                else:
                    m = C.pipe([c for c in cats if c in X.columns], args.trees)
                    m.fit(X.iloc[tr], np.log(y[tr]))
                    pred = lambda ix: m.predict(X.iloc[ix])

                # calibration scores: source only, or source plus a local sample
                # with no local sample the calibration is entirely foreign, as in
                # Table 15; with one, the local scores replace the source scores,
                # which is what a deployment with target-company history would do
                cal_idx = cal_src if n_local == 0 else local
                scores = np.abs(np.log(y[cal_idx]) - pred(cal_idx))
                q = conformal_q(scores, args.alpha)
                p_te = pred(test)
                lo, hi = np.exp(p_te - q), np.exp(p_te + q)
                covs.append(100 * np.mean((y[test] >= lo) & (y[test] <= hi)))
                ks.append(float(np.exp(q)))

            rows.append(dict(arm=arm, n_local=n_local, folds=len(covs),
                             coverage=float(np.mean(covs)),
                             cov_min=float(np.min(covs)), cov_max=float(np.max(covs)),
                             k_gmean=float(np.mean(ks))))
            print(f"  {arm:<8} local={n_local:>4}  {np.mean(covs):6.2f}  "
                  f"[{np.min(covs):.2f}, {np.max(covs):.2f}]  k={np.mean(ks):.2f}",
                  flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "target_calibration_cesaw.csv", index=False)
    return df


# ------------------------------------------- historical empirical-quantile baseline
def historical_baseline(args):
    """Does conformalizing add anything over a historical error distribution?

    Jorgensen and Sjoberg build intervals from the empirical distribution of an
    organization's previous estimation accuracy. That is the closest predecessor
    to the expert arm here, and the paper should say whether conformalizing adds
    to it. The two differ in one respect: the conformal quantile is taken at
    ceil((m+1)(1-alpha))/m of the scores, while the historical baseline takes the
    plain empirical quantile at 1-alpha. On small calibration sets that finite-
    sample correction is the whole difference.
    """
    import experiments_sip as S
    S.DATA = args.data
    df, feats, cats = S.load_sip(unit="task")
    y = pd.to_numeric(df["HoursActual"], errors="coerce").values.astype(float)
    e = pd.to_numeric(df["HoursEstimate"], errors="coerce").values.astype(float)
    ok = np.isfinite(y) & (y > 0) & np.isfinite(e) & (e > 0)
    y, e = y[ok], e[ok]
    rows = []

    for n_cal in (20, 50, 100, 500, 2000):
        for rep in range(args.repeats):
            rng = np.random.default_rng(args.seed + rep)
            idx = rng.permutation(len(y))
            te = idx[:int(0.25 * len(y))]
            cal = idx[int(0.25 * len(y)):int(0.25 * len(y)) + n_cal]
            s = np.abs(np.log(y[cal]) - np.log(e[cal]))

            for name, q in (("conformal", conformal_q(s, args.alpha)),
                            ("historical quantile", float(np.quantile(s, 1 - args.alpha)))):
                lo, hi = e[te] * np.exp(-q), e[te] * np.exp(q)
                rows.append(dict(method=name, n_cal=n_cal, repeat=rep,
                                 coverage=100 * np.mean((y[te] >= lo) & (y[te] <= hi)),
                                 k=float(np.exp(q))))

    df2 = pd.DataFrame(rows)
    s = (df2.groupby(["n_cal", "method"])
            .agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
                 k=("k", "mean")).reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "historical_baseline_sip.csv", index=False)
    print(s.round(2).to_string(index=False))
    return s


# ------------------------------------------------- target-organization calibration
def target_calibration(args):
    """Can a small calibration sample from the target organization recover coverage?

    Leave-one-organization-out trains on the other companies and calibrates on
    them too, so both the model and its calibration are foreign to the test
    company. A deployment would usually be able to collect a few completed tasks
    from the target organization itself. This varies the size of that local
    calibration sample from 0, which is the setting reported in Table 15, up to
    500 tasks, and measures what it buys.

    The local calibration tasks are drawn from the earliest part of the target
    organization's stream and are excluded from its test set, so no task is used
    both to calibrate and to score.
    """
    import experiments_cesaw as C
    C.DATA = args.data
    d = C.load_cesaw(args.data)
    y = pd.to_numeric(d[C.TARGET], errors="coerce").values.astype(float)
    order = pd.to_datetime(d[C.TIME], errors="coerce") if hasattr(C, "TIME") \
        else pd.Series(range(len(d)))
    cats = list(C.CATS) + ["person_key", "team_key"]
    for c in ("person_key", "team_key"):
        d[c] = d[c].astype("string")
    feats = list(C.FEATURES)
    orgs = [o for o in sorted(d["organization"].dropna().unique())
            if str(o).lower() != "unknown"]
    rows = []

    for arm in ("expert", "model"):
        # the model arm is denied the planner estimate, as in Table 15
        X = d[feats]
        for n_local in (0, 50, 200, 1000):
            covs, ks = [], []
            for org in orgs:
                tgt = (d["organization"] == org).values
                src = ~tgt
                tgt_idx = np.where(tgt)[0]
                # earliest tasks of the target organization become local calibration
                tgt_sorted = tgt_idx[np.argsort(order.values[tgt_idx], kind="stable")]
                local = tgt_sorted[:n_local]
                test = tgt_sorted[n_local:]
                if len(test) < 200:
                    continue

                src_idx = np.where(src)[0]
                rng = np.random.default_rng(args.seed)
                perm = rng.permutation(len(src_idx))
                n_cal = int(0.33 * len(src_idx))
                cal_src, tr = src_idx[perm[:n_cal]], src_idx[perm[n_cal:]]

                if arm == "expert":
                    e = pd.to_numeric(d[C.EXPERT], errors="coerce").values.astype(float)
                    pred = lambda ix: np.log(e[ix])
                else:
                    m = C.pipe([c for c in cats if c in X.columns], args.trees)
                    m.fit(X.iloc[tr], np.log(y[tr]))
                    pred = lambda ix: m.predict(X.iloc[ix])

                # calibration scores: source only, or source plus a local sample
                # with no local sample the calibration is entirely foreign, as in
                # Table 15; with one, the local scores replace the source scores,
                # which is what a deployment with target-company history would do
                cal_idx = cal_src if n_local == 0 else local
                scores = np.abs(np.log(y[cal_idx]) - pred(cal_idx))
                q = conformal_q(scores, args.alpha)
                p_te = pred(test)
                lo, hi = np.exp(p_te - q), np.exp(p_te + q)
                covs.append(100 * np.mean((y[test] >= lo) & (y[test] <= hi)))
                ks.append(float(np.exp(q)))

            rows.append(dict(arm=arm, n_local=n_local, folds=len(covs),
                             coverage=float(np.mean(covs)),
                             cov_min=float(np.min(covs)), cov_max=float(np.max(covs)),
                             k_gmean=float(np.mean(ks))))
            print(f"  {arm:<8} local={n_local:>4}  {np.mean(covs):6.2f}  "
                  f"[{np.min(covs):.2f}, {np.max(covs):.2f}]  k={np.mean(ks):.2f}",
                  flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "target_calibration_cesaw.csv", index=False)
    return df


# ------------------------------------------- historical empirical-quantile baseline
def historical_baseline(args):
    """Does conformalizing add anything over a historical error distribution?

    Jorgensen and Sjoberg build intervals from the empirical distribution of an
    organization's previous estimation accuracy. That is the closest predecessor
    to the expert arm here, and the paper should say whether conformalizing adds
    to it. The two differ in one respect: the conformal quantile is taken at
    ceil((m+1)(1-alpha))/m of the scores, while the historical baseline takes the
    plain empirical quantile at 1-alpha. On small calibration sets that finite-
    sample correction is the whole difference.
    """
    import experiments_sip as S
    S.DATA = args.data
    df, feats, cats = S.load_sip(unit="task")
    y = pd.to_numeric(df["HoursActual"], errors="coerce").values.astype(float)
    e = pd.to_numeric(df["HoursEstimate"], errors="coerce").values.astype(float)
    ok = np.isfinite(y) & (y > 0) & np.isfinite(e) & (e > 0)
    y, e = y[ok], e[ok]
    rows = []

    for n_cal in (20, 50, 100, 500, 2000):
        for rep in range(args.repeats):
            rng = np.random.default_rng(args.seed + rep)
            idx = rng.permutation(len(y))
            te = idx[:int(0.25 * len(y))]
            cal = idx[int(0.25 * len(y)):int(0.25 * len(y)) + n_cal]
            s = np.abs(np.log(y[cal]) - np.log(e[cal]))

            for name, q in (("conformal", conformal_q(s, args.alpha)),
                            ("historical quantile", float(np.quantile(s, 1 - args.alpha)))):
                lo, hi = e[te] * np.exp(-q), e[te] * np.exp(q)
                rows.append(dict(method=name, n_cal=n_cal, repeat=rep,
                                 coverage=100 * np.mean((y[te] >= lo) & (y[te] <= hi)),
                                 k=float(np.exp(q))))

    df2 = pd.DataFrame(rows)
    s = (df2.groupby(["n_cal", "method"])
            .agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
                 k=("k", "mean")).reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "historical_baseline_sip.csv", index=False)
    print(s.round(2).to_string(index=False))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trees", type=int, default=200,
                    help="match the main CESAW experiment (200)")
    ap.add_argument("--exp", choices=["mondrian", "common-calibration", "cesaw-ids",
                                      "target-calibration", "historical-baseline",
                                      "both"], default="both")
    a = ap.parse_args()
    if a.exp in ("mondrian", "both"):
        print("=== Mondrian with the model held fixed ===")
        mondrian(a)
    if a.exp in ("common-calibration", "both"):
        print("\n=== SiP arms on a common calibration sample ===")
        common_calibration(a)
    if a.exp == "target-calibration":
        print("=== CESAW: calibrating on a sample from the target organization ===")
        target_calibration(a)
    if a.exp == "historical-baseline":
        print("=== SiP: conformal against a historical empirical quantile ===")
        historical_baseline(a)
    if a.exp in ("cesaw-ids", "both"):
        print("\n=== CESAW: coding of person and team identifiers ===")
        cesaw_identifiers(a)

