#!/usr/bin/env python3
"""
experiments_sip.py — the large-dataset experiments.

Two datasets that ship with the Derek-Jones distribution and are far larger than
the classical benchmarks:

  SiP        12,299 tasks from a UK commercial software house, 20 projects,
             22 developers. Carries HoursEstimate (a human estimate recorded when
             the task was raised) alongside HoursActual, plus per-task dates.
  Huijgens   492 industrial projects, 2008-2016, four organisations. Note that
             Actual_effort_hours is populated for only 22 rows, so the usable
             target is Actual_cost_EUR.

Three split protocols, because how the data is split is itself the question:

  random     i.i.d. shuffle. Reported as a reference point only. On SiP it is
             optimistic: tasks from one project land on both sides of the split.
  grouped    whole projects (SiP) or whole organisations (Huijgens) held out.
             This is the honest in-domain number.
  temporal   oldest 75% by date for fitting and calibration, newest 25% for test.
             Directly probes the exchangeability assumption that random splits
             assume and deployment violates.

Three predictor arms on SiP:

  expert     the human estimate, conformalised. Answers "how wide must an
             interval around a project manager's own estimate be to carry a 90%
             guarantee?"
  model      features only, expert estimate withheld.
  model+expert  the expert estimate supplied to the model as a feature.

Usage
-----
    python experiments_sip.py --all
    python experiments_sip.py --exp sip --repeats 10
"""
import argparse, os, sys, time, math, io, zipfile, warnings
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
from conformal_see import (SplitConformal, CrossConformal, evaluate_intervals,
                              min_calibration_size, _q_upper)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

DATA = os.environ.get("SEE_DATA", "/content/ds")
OUT_T = "results_sip/tables"


def save_table(df, name, index=False):
    os.makedirs(OUT_T, exist_ok=True)
    df.to_csv(os.path.join(OUT_T, name + ".csv"), index=index)
    print(f"  saved -> {OUT_T}/{name}.csv")
    return df


def pipe(cats, n_estimators=200):
    """Every transformer inside the estimator, fitted per split."""
    return Pipeline([
        ("pre", ColumnTransformer(
            [("num", SimpleImputer(strategy="median"),
              lambda d: [c for c in d.columns if c not in cats]),
             ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                               ("o", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), cats)],
            remainder="drop")),
        ("model", RandomForestRegressor(n_estimators=n_estimators,
                                        random_state=0, n_jobs=2))])


# ------------------------------------------------------------------- loaders
def load_sip(unit="task"):
    """SiP task data.

    Two duplication issues have to be handled before any modelling, or the
    row count inflates from 12,299 to 18,995 and the same task appears on both
    sides of a split.

    1. est-act-dates.csv contains 2,033 exactly duplicated rows. They carry no
       information and are dropped.
    2. Sip-task-info.csv has 1,384 TaskNumbers appearing on more than one row.
       These are not duplicates: they are per-developer records of one task,
       differing only in DeveloperID, DeveloperHoursActual and Summary, while
       HoursEstimate and HoursActual are repeated on every row. Treating them as
       separate observations over-weights multi-developer tasks and leaks the
       same target across the split. The surviving row is selected by
       TaskNumber order, which uses no information unavailable at estimation
       time. Selecting on realised developer hours, as an earlier version did,
       would condition the feature set on the outcome.

    unit='task'      one row per TaskNumber, keeping the developer who logged the
                     most hours. This is the correct unit for estimating task
                     effort and is the default.
    unit='developer' the raw per-developer rows, for comparison only.
    """
    t = pd.read_csv(os.path.join(DATA, "SiP", "Sip-task-info.csv"),
                    encoding="latin-1")
    d = pd.read_csv(os.path.join(DATA, "SiP", "est-act-dates.csv"),
                    encoding="latin-1").drop_duplicates()
    if unit == "task":
        # Collapse to one row per task. The row is chosen by TaskNumber order
        # alone: an earlier version picked the developer with the most logged
        # hours, which uses an outcome that is not known when the estimate is
        # made and therefore leaks post-hoc information into DeveloperID.
        t = t.sort_values("TaskNumber", kind="stable").drop_duplicates(
            "TaskNumber", keep="first").sort_index()
    df = t.merge(d, on="TaskNumber", how="left", validate="m:1")
    df["EstimateOn"] = pd.to_datetime(df["EstimateOn"], format="%d-%b-%y",
                                      errors="coerce")
    df = df[(df.HoursActual > 0) & (df.HoursEstimate > 0)].reset_index(drop=True)
    # Features must be knowable when the estimate is made.
    #   StatusCode records the terminal state of the task (COMPLETED, CANCELLED,
    #     RELEASED and so on), which is not known at estimation time.
    #   DeveloperID differs between the per-developer rows of the same task, so
    #     after collapsing to one row per task any value it takes is an artefact
    #     of which row survived rather than a fact about the task as estimated.
    # Both are excluded. AuthorisedByID and RaisedByID are set when the task is
    # raised and authorised, which precedes the estimate.
    cats = ["ProjectCode", "ProjectBreakdownCode", "Category", "SubCategory"]
    feats = cats + ["Priority", "RaisedByID", "AssignedToID", "AuthorisedByID"]
    return df, feats, cats


def load_huijgens():
    z = zipfile.ZipFile(os.path.join(DATA, "Huijgens492.zip"))
    h = pd.read_csv(io.BytesIO(z.read("EBSPM_Research_Repository_v07072017.csv")),
                    sep=";", encoding="latin-1")
    # European number format: '110.643' means 110643
    cost = (h.Actual_cost_EUR.astype(str)
            .str.replace(r"[^0-9,.\-]", "", regex=True)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False))
    h["cost"] = pd.to_numeric(cost, errors="coerce")
    h = h[(h.cost > 0) & h.Year_technical_go_live.notna()].reset_index(drop=True)
    # anything measured after the project finished would leak
    POST = ["Actual_cost_EUR", "Actual_duration_months", "Actual_effort_hours",
            "Defects_process", "Defects_first_month",
            "Stakeholder_satisfaction_process",
            "Stakeholder Satisfaction - Product", "Perceived_value_overall",
            "Project_ID", "Short_project_description", "cost"]
    X = h.drop(columns=[c for c in POST if c in h.columns])
    for c in X.columns:
        conv = pd.to_numeric(X[c], errors="coerce")
        if not pd.api.types.is_numeric_dtype(X[c]) and conv.notna().mean() > 0.9:
            X[c] = conv
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return h, X, cats


# ------------------------------------------------------------------- splits
def splits(kind, n, groups=None, order=None, repeats=10, train_frac=0.75):
    """Yields (fit_idx, test_idx) pairs."""
    if kind == "random":
        for seed in range(repeats):
            idx = np.random.default_rng(seed).permutation(n)
            cut = int(train_frac * n)
            yield idx[:cut], idx[cut:]
    elif kind == "grouped":
        gss = GroupShuffleSplit(n_splits=repeats, train_size=train_frac,
                                random_state=0)
        for tr, te in gss.split(np.arange(n), groups=groups):
            yield tr, te
    elif kind == "temporal":
        o = np.argsort(order, kind="stable")
        cut = int(train_frac * n)
        # one deterministic split; repeats vary only the calibration draw
        for _ in range(repeats):
            yield o[:cut], o[cut:]
    else:
        raise ValueError(kind)


# --------------------------------------------------------------------- arms
def conformalise_expert(y_fit, e_fit, y_te, e_te, alpha):
    """Split conformal around a human estimate: no model, the estimate itself is
    the predictor. The nonconformity score is |log y - log estimate|."""
    r = np.abs(np.log(y_fit) - np.log(e_fit))
    q = _q_upper(r, alpha, "expert")
    p = e_te.astype(float)
    return p, p / math.exp(q), p * math.exp(q)


def eval_arm(df, feats, cats, arm, split_kind, alpha, repeats, groups, order,
             n_estimators=200, cal="random"):
    y = df.HoursActual.values.astype(float)
    est = df.HoursEstimate.values.astype(float)
    if arm == "model+expert":
        X = df[feats + ["HoursEstimate"]]
    else:
        X = df[feats]
    acc = []
    for fit, te in splits(split_kind, len(y), groups, order, repeats):
        if arm == "expert":
            p, lo, hi = conformalise_expert(y[fit], est[fit], y[te], est[te], alpha)
        else:
            seed = len(acc)
            co = order[fit] if (cal == "recent" and order is not None) else None
            m = SplitConformal(pipe(cats, n_estimators), alpha=alpha,
                               random_state=seed,
                               cal_order=co).fit(X.iloc[fit], y[fit])
            p, lo, hi, _ = m.predict_interval(X.iloc[te])
        acc.append(evaluate_intervals(y[te], p, lo, hi, alpha))
    a = pd.DataFrame(acc)
    return dict(split=split_kind, arm=arm, cal=cal, n_test=int(len(te)),
                coverage=a.coverage.mean() * 100, coverage_sd=a.coverage.std() * 100,
                k_gmean=a.k_gmean.mean(), k_median=a.k_median.mean(),
                k_iqr=a.k_iqr.mean(), interval_score=a.interval_score.mean(),
                MAE=a.MAE.mean(), Pred25=a.Pred25.mean() * 100,
                unbounded=a.unbounded_frac.mean())


# -------------------------------------------------------------- experiments
def exp_sip(args):
    df, feats, cats = load_sip()
    print(f"  SiP: {len(df)} tasks, {df.ProjectCode.nunique()} projects, "
          f"{df.DeveloperID.nunique()} developers, "
          f"{df.EstimateOn.min():%Y-%m} to {df.EstimateOn.max():%Y-%m}")
    print(f"  median task: {np.median(df.HoursActual):.1f} h  "
          f"(estimate {np.median(df.HoursEstimate):.1f} h)")
    groups = df.ProjectCode.values
    order = df.EstimateOn.values.astype("datetime64[ns]").astype(np.int64)

    rows = []
    for split_kind in ("random", "grouped", "temporal"):
        for cal in (("random", "recent") if split_kind != "random" else ("random",)):
            for arm in ("expert", "model", "model+expert"):
                r = eval_arm(df, feats, cats, arm, split_kind, args.alpha,
                             args.repeats, groups, order, cal=cal)
                rows.append(r)
                print(f"  {split_kind:<9}cal={cal:<7}{arm:<14} "
                      f"cov {r['coverage']:5.1f}%  k={r['k_gmean']:6.2f}  "
                      f"Pred25={r['Pred25']:5.1f}%", flush=True)
    out = save_table(pd.DataFrame(rows), "sip_main")
    print()
    print(out.round(2).to_string(index=False))

    print("\n  Reading the table: 'random' is optimistic because tasks from one")
    print("  project appear on both sides. 'grouped' is the honest in-domain")
    print("  figure. A drop from grouped to temporal is evidence that the")
    print("  exchangeability assumption does not survive deployment.")


def exp_sip_levels(args):
    """Calibration across nominal levels on a dataset large enough that the
    degenerate-quantile problem of the small benchmarks cannot arise."""
    df, feats, cats = load_sip()
    groups = df.ProjectCode.values
    order = df.EstimateOn.values.astype("datetime64[ns]").astype(np.int64)
    rows = []
    for alpha in (0.20, 0.10, 0.05, 0.01):
        need = min_calibration_size(alpha)
        for cal in ("random", "recent"):
            for arm in ("expert", "model+expert"):
                r = eval_arm(df, feats, cats, arm, "grouped", alpha,
                             args.repeats, groups, order, cal=cal)
                r["nominal"] = (1 - alpha) * 100
                r["min_cal_needed"] = need
                rows.append(r)
                print(f"  nominal {(1-alpha)*100:5.1f}%  cal={cal:<7}{arm:<14} "
                      f"cov {r['coverage']:5.1f}% +/- {r['coverage_sd']:4.1f}  "
                      f"k={r['k_gmean']:6.2f}  (needs n_cal >= {need})", flush=True)
    out = save_table(pd.DataFrame(rows), "sip_levels")
    print()
    print(out[["nominal", "cal", "arm", "coverage", "coverage_sd", "k_gmean",
               "min_cal_needed"]].round(2).to_string(index=False))
    print("\n  Read coverage_sd before reading coverage: on grouped splits over")
    print("  20 projects the low nominal levels are too noisy to interpret.")


def exp_huijgens(args):
    h, X, cats = load_huijgens()
    y = h.cost.values.astype(float)
    print(f"  Huijgens: {len(h)} projects, {X.shape[1]} features "
          f"({len(cats)} categorical), {h.Organization.nunique()} organisations, "
          f"{int(h.Year_technical_go_live.min())}-{int(h.Year_technical_go_live.max())}")
    print(f"  target: Actual_cost_EUR (Actual_effort_hours is populated for only "
          f"{int(pd.to_numeric(h.Actual_effort_hours, errors='coerce').notna().sum())} rows)")
    groups = h.Organization.values
    order = h.Year_technical_go_live.values

    rows = []
    for split_kind in ("random", "grouped", "temporal"):
        acc = []
        for fit, te in splits(split_kind, len(y), groups, order, args.repeats):
            if len(te) < 20 or len(fit) < 40:
                continue
            seed = len(acc)
            m = SplitConformal(pipe(cats), alpha=args.alpha,
                               random_state=seed).fit(X.iloc[fit], y[fit])
            p, lo, hi, _ = m.predict_interval(X.iloc[te])
            acc.append(evaluate_intervals(y[te], p, lo, hi, args.alpha))
        if not acc:
            print(f"  {split_kind:<9} skipped (splits too small)")
            continue
        a = pd.DataFrame(acc)
        rows.append(dict(split=split_kind, n_splits=len(acc),
                         coverage=a.coverage.mean() * 100,
                         k_gmean=a.k_gmean.mean(),
                         interval_score=a.interval_score.mean(),
                         Pred25=a.Pred25.mean() * 100, MAE=a.MAE.mean()))
        print(f"  {split_kind:<9} cov {rows[-1]['coverage']:5.1f}%  "
              f"k={rows[-1]['k_gmean']:6.2f}  Pred25={rows[-1]['Pred25']:5.1f}%",
              flush=True)
    out = save_table(pd.DataFrame(rows), "huijgens_main")
    print()
    print(out.round(2).to_string(index=False))


EXPERIMENTS = {"sip": exp_sip, "sip_levels": exp_sip_levels,
               "huijgens": exp_huijgens}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--data", default=None)
    args = ap.parse_args()

    global DATA
    if args.data:
        DATA = args.data
    todo = list(EXPERIMENTS) if args.all else (args.exp or [])
    if not todo:
        ap.print_help(); sys.exit(1)
    for name in todo:
        print(f"\n=== {name} " + "=" * (56 - len(name)))
        t0 = time.time()
        EXPERIMENTS[name](args)
        print(f"  ({time.time() - t0:.0f}s)")
    print("\ndone.")


if __name__ == "__main__":
    main()