#!/usr/bin/env python3
"""
experiments_cesaw.py — CESAW under the same protocol as SiP and SEERA.

CESAW is the largest dataset in this study: 61,125 tasks with both a recorded
actual time and a planner's estimate, drawn from 45 projects, 10 teams, 247
people and 4 organisations, spanning 2008 to 2017.

It supplies the third independent replication of the expert-arm comparison, on
a third unit of analysis:

  SiP     tasks,    one commercial vendor,  human estimate at task creation
  SEERA   projects, 42 organisations,       organisational estimate
  CESAW   tasks,    4 organisations,        planner estimate (PSP/TSP process)

Feature selection. plan_item_key is dropped: with 51,582 distinct values over
61,125 rows it is close to a row identifier. wbs_element_key (7,605 values) is
dropped for the same reason. task_actual_complete_date is dropped as post-hoc.
task_actual_start_date is used only to order the temporal split, never as a
feature.

Split protocols. Grouped is available at two levels here — by project (45
groups) and by organisation (4 groups). The organisation-level split is a
cross-company test and is reported separately.

Usage
-----
    python experiments_cesaw.py --data /content/ds --repeats 10
    python experiments_cesaw.py --data /content/ds --sample 20000   # faster
"""
import argparse, os, sys, math, tarfile, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal_see import SplitConformal, evaluate_intervals, _q_upper

warnings.filterwarnings("ignore")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)

TARGET = "task_actual_time_minutes"
EXPERT = "task_plan_time_minutes"
FEATURES = ["person_key", "team_key", "phase_key", "phase_short_name",
            "process_name", "organization"]
CATS = ["phase_short_name", "process_name", "organization"]


def load_cesaw(data_dir, sample=None, seed=0):
    """Extract the archive on first use, then read the task table and attach the
    organisation from the time table."""
    root = os.path.join(data_dir, "_cesaw")
    tf = os.path.join(data_dir, "CESAW.tgz")
    if not os.path.isdir(root):
        os.makedirs(root, exist_ok=True)
        with tarfile.open(tf) as t:
            t.extractall(root)
    base = os.path.join(root, "data")

    d = pd.read_csv(os.path.join(base, "CESAW_task_fact.csv.xz"), compression="xz")
    t = pd.read_csv(os.path.join(base, "CESAW_time_fact.csv.xz"), compression="xz",
                    usecols=["project_key", "organization"])
    # a few rows carry a missing organisation, which would survive drop_duplicates
    # as a second row per project and break the many-to-one join
    t = t.dropna(subset=["organization"]).drop_duplicates()
    d = d.merge(t, on="project_key", how="left", validate="m:1")
    # the task table covers more projects than the time table; label the rest
    d["organization"] = d["organization"].fillna("unknown")

    # the export uses MySQL's \N for null; one row carries it in the phase
    # columns, which is enough to break a median imputer at full size while
    # passing unnoticed in a subsample
    d = d.replace(r"\N", np.nan)
    # phase_key is numeric in substance but arrives as text because of that row
    d["phase_key"] = pd.to_numeric(d["phase_key"], errors="coerce")

    # Rows whose project is absent from the organisation table cannot be placed
    # in any company. Keeping them in the fitting set of a leave-one-organisation-out
    # fold makes it impossible to show the training data is free of the held-out
    # company, so they are dropped from the experiment entirely.
    n_before = len(d)
    d = d[d["organization"].notna() & (d["organization"] != "unknown")].copy()
    if len(d) < n_before:
        print(f"  dropped {n_before - len(d):,} tasks with no known organisation",
              flush=True)

    d[TARGET] = pd.to_numeric(d[TARGET], errors="coerce")
    d[EXPERT] = pd.to_numeric(d[EXPERT], errors="coerce")
    d["start"] = pd.to_datetime(d["task_actual_start_date"], errors="coerce")
    keep = (d[TARGET] > 0) & (d[EXPERT] > 0) & d["start"].notna()
    d = d.loc[keep].reset_index(drop=True)

    if sample and sample < len(d):
        d = d.sample(sample, random_state=seed).reset_index(drop=True)
    return d


def pipe(cats, n_estimators=200, seed=0):
    return Pipeline([
        ("pre", ColumnTransformer(
            [("num", SimpleImputer(strategy="median"),
              lambda f: [c for c in f.columns if c not in cats]),
             ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                               ("o", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False,
                                                   max_categories=40))]), cats)],
            remainder="drop")),
        ("model", RandomForestRegressor(n_estimators=n_estimators,
                                        random_state=seed, n_jobs=2))])


def splits(kind, n, groups, order, repeats, train_frac=0.75, base_seed=0):
    if kind == "random":
        for rep in range(repeats):
            idx = np.random.default_rng(base_seed + rep).permutation(n)
            yield idx[:int(train_frac * n)], idx[int(train_frac * n):]
    elif kind == "grouped-org":
        # Leave one organisation out. With only a handful of organisations a
        # random group split produces near-identical partitions, which makes the
        # repeats look far more precise than they are: the earlier subsample run
        # reported a coverage standard deviation of 0.20 across four repeats.
        # Leave-one-out gives one fold per organisation, each a genuine
        # cross-company test, and a spread that means something.
        for g in pd.unique(pd.Series(groups)):
            if str(g) == "unknown":
                continue   # not an organisation; the 6 projects absent from the
                           # time table, pooled only so they are not discarded
            te = np.where(groups == g)[0]
            tr = np.where(groups != g)[0]
            if len(te) < 200:
                continue
            yield tr, te
    elif kind.startswith("grouped"):
        for tr, te in GroupShuffleSplit(n_splits=repeats, train_size=train_frac,
                                        random_state=base_seed).split(np.arange(n),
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
    ap.add_argument("--data", default="/content/ds")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed for the splits and the calibration draw")
    ap.add_argument("--id-coding", choices=["numeric", "categorical", "dropped"],
                    default="numeric",
                    help="how person_key and team_key are encoded. numeric is the "
                         "released setting; the identifiers carry no order, so the "
                         "other two are reported as a sensitivity analysis")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--sample", type=int, default=None,
                    help="subsample rows to shorten the run")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--out", default="results_cesaw")
    args = ap.parse_args()

    d = load_cesaw(args.data, args.sample)
    y = d[TARGET].values.astype(float)
    order = d["start"].values.astype("datetime64[ns]").astype(np.int64)
    print(f"  CESAW: {len(d):,} tasks | {d.project_key.nunique()} projects | "
          f"{d.team_key.nunique()} teams | {d.person_key.nunique()} people | "
          f"{d.organization.nunique()} organisations")
    print(f"  {d['start'].min():%Y-%m} to {d['start'].max():%Y-%m} | "
          f"median task {np.median(y):.0f} min, planner estimate "
          f"{np.median(d[EXPERT]):.0f} min")

    feats, cats = list(FEATURES), list(CATS)
    if args.id_coding == "categorical":
        cats += ["person_key", "team_key"]
        for c in ("person_key", "team_key"):
            d[c] = d[c].astype("string")
    elif args.id_coding == "dropped":
        feats = [f for f in feats if f not in ("person_key", "team_key")]
    print(f"  identifier coding: {args.id_coding}", flush=True)

    X_full = d[feats + [EXPERT]]
    X_model = d[feats]

    os.makedirs(args.out, exist_ok=True)
    # the resume file belongs to one configuration; a run with different
    # settings must not be able to inherit its cells
    config = (f"sample={args.sample or 'full'}_repeats={args.repeats}"
              f"_trees={args.trees}_ids={args.id_coding}"
              f"_alpha={args.alpha}_seed={args.seed}")
    part = os.path.join(args.out, f"cesaw_partial__{config}.csv")
    cfg_path = os.path.join(args.out, "run_config.txt")
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(cfg_path):
        previous = open(cfg_path).read().strip()
        if previous != config:
            raise SystemExit(
                f"\n  {args.out} holds results for a different configuration:\n"
                f"    previous: {previous}\n    requested: {config}\n"
                f"  Use a different --out, or delete that directory.\n")
    open(cfg_path, "w").write(config)
    print(f"  configuration: {config}", flush=True)
    done, rows = set(), []
    if os.path.exists(part):
        prev = pd.read_csv(part)
        rows = prev.to_dict("records")
        done = set(zip(prev.split, prev.cal, prev.arm))
        print(f"  resuming: {len(done)} cells already complete", flush=True)
    protocols = [("random", None), ("grouped-project", d.project_key.values),
                 ("grouped-org", d.organization.values), ("temporal", None)]
    for split_kind, grp in protocols:
        cals = ("random",) if split_kind == "random" else ("random", "recent")
        for cal in cals:
            for arm in ("expert", "model", "model+expert"):
                if (split_kind, cal, arm) in done:
                    continue
                X = X_full if arm == "model+expert" else X_model
                acc, held, n_te = [], [], []
                for fit, te in splits(split_kind, len(y), grp, order, args.repeats,
                                  base_seed=args.seed):
                    if len(te) < 50 or len(fit) < 200:
                        continue
                    n_te.append(len(te))
                    if split_kind == "grouped-org":
                        held.append(f"{grp[te][0]}:{len(te)}")
                    if arm == "expert":
                        p, lo, hi = conformalise_expert(
                            y[fit], d[EXPERT].values[fit], d[EXPERT].values[te],
                            args.alpha)
                    else:
                        co = order[fit] if cal == "recent" else None
                        m = SplitConformal(pipe(cats, args.trees, args.seed), alpha=args.alpha,
                                           random_state=args.seed + len(acc),
                                           cal_order=co).fit(X.iloc[fit], y[fit])
                        p, lo, hi, _ = m.predict_interval(X.iloc[te])
                    acc.append(evaluate_intervals(y[te], p, lo, hi, args.alpha))
                if not acc:
                    continue
                a = pd.DataFrame(acc)
                rows.append(dict(split=split_kind, cal=cal, arm=arm,
                                 n_splits=len(acc),
                                 n_test=int(np.mean(n_te)) if n_te else int(len(te)),
                                 held_out=";".join(held) if held else "",
                                 coverage=a.coverage.mean() * 100,
                                 coverage_sd=a.coverage.std() * 100,
                                 k_gmean=a.k_gmean.mean(),
                                 interval_score=a.interval_score.mean(),
                                 MAE=a.MAE.mean(), Pred25=a.Pred25.mean() * 100,
                                 unbounded=a.unbounded_frac.mean()))
                rows[-1]["cov_min"] = a.coverage.min() * 100
                rows[-1]["cov_max"] = a.coverage.max() * 100
                rows[-1]["id_coding"] = args.id_coding
                pd.DataFrame([rows[-1]]).to_csv(
                    part, mode="a", header=not os.path.exists(part), index=False)
                r = rows[-1]
                rng = (f"[{r['cov_min']:.1f}, {r['cov_max']:.1f}]"
                       if split_kind == "grouped-org" else
                       f"+/- {r['coverage_sd']:4.1f}")
                print(f"  {split_kind:<16}cal={cal:<7}{arm:<13} "
                      f"cov {r['coverage']:5.1f} {rng:<16} "
                      f"k={r['k_gmean']:6.2f}  Pred25={r['Pred25']:5.1f}%", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, "cesaw_main.csv"), index=False)
    print(f"\n  saved -> {args.out}/cesaw_main.csv\n")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
