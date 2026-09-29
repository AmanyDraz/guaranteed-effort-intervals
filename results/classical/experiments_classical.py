#!/usr/bin/env python3
"""
experiments_classical.py — corrected pipeline.

Fixes, in order of severity:

  P8  preprocessing leakage. v1 computed column medians on the whole dataset
      before splitting. Every transformer now lives inside a sklearn Pipeline,
      so it is fitted on the training portion of each split and each CV fold
      only, and applied unchanged to calibration and test rows.

  P1  the method formerly called "CV+" was cross-conformal. Both are now
      implemented separately and reported side by side, with split conformal
      and CQR, so the guarantee attached to each is stated correctly.

  P2  log1p replaced by log(y). All targets are strictly positive after
      filtering, so the multiplicative form yhat*[1/k, k] is now exact.

  P6  interval width reported as mean, median, geometric mean and IQR.
  P9  dataset-level paired bootstrap as the primary test; Wilcoxon on
      per-repeat pairs kept as a supplementary analysis.
  P21 interval (Winkler) score added.
  P22 calibration curve figure.
  P23 95% confidence interval on coverage across repeats.
  P15 leakage ablation over four feature groups.
  P10 "conditional coverage" renamed group-conditional / subgroup coverage.

Usage
-----
    python experiments_classical.py --all
    python experiments_classical.py --exp methods leakage --repeats 10
    python experiments_classical.py --all --seera path/to/SEERA.csv
"""
import argparse, os, sys, time, math, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from conformal_see import (SplitConformal, CrossConformal, CVPlus, CQR,
                              evaluate_intervals, min_calibration_size)

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

DATA = os.environ.get("SEE_DATA", "/content/ds")
OUT_T = "results_out/tables"
OUT_F = "results_out/figures"
CHINA_LEAK = ["N_effort", "PDR_AFP", "PDR_UFP", "NPDR_AFP", "NPDU_UFP"]


# --------------------------------------------------------------- io helpers
def read_arff(path):
    names, rows, indata = [], [], False
    for line in open(path, errors="ignore"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@attribute"):
            names.append(re.split(r"\s+", s)[1]); continue
        if s.lower().startswith("@data"):
            indata = True; continue
        if indata:
            rows.append(s.split(","))
    return pd.DataFrame(rows, columns=names).apply(pd.to_numeric, errors="coerce")


def save_table(df, name, index=False):
    os.makedirs(OUT_T, exist_ok=True)
    df.to_csv(os.path.join(OUT_T, name + ".csv"), index=index)
    print(f"  saved -> {OUT_T}/{name}.csv")
    return df


def save_fig(name):
    os.makedirs(OUT_F, exist_ok=True)
    plt.savefig(os.path.join(OUT_F, name + ".png"), dpi=160, bbox_inches="tight")
    print(f"  saved -> {OUT_F}/{name}.png")


# ------------------------------------------------------------------- data
def load_datasets(drop_china_leak=True, seera_path=None):
    """Returns {name: (X_raw DataFrame with NaNs intact, y Series, cat_cols, size_col)}.

    P8: NOTHING is imputed or encoded here. Raw frames are handed to the
    pipeline so every transformer is fitted per fold.
    """
    S = {}
    ch = read_arff(os.path.join(DATA, "china.arff"))
    drop = ["ID", "Effort"] + (CHINA_LEAK if drop_china_leak else [])
    S["China"] = (ch.drop(columns=[c for c in drop if c in ch]),
                  ch["Effort"], [], "AFP")

    de = pd.read_csv(os.path.join(DATA, "Desharnais.csv")).apply(
        pd.to_numeric, errors="coerce")
    de = de[de["Effort"].notna()]
    S["Desharnais"] = (de.drop(columns=["id", "Project", "Effort"]),
                       de["Effort"], [], "PointsAjust")

    co = pd.read_csv(os.path.join(DATA, "COCOMO-81.csv")).drop(columns=["num"])
    S["COCOMO81"] = (co.drop(columns=["actual"]), co["actual"],
                     ["dev_mode"], "loc")

    mx = read_arff(os.path.join(DATA, "maxwell.arff"))
    S["Maxwell"] = (mx.drop(columns=["Effort"]), mx["Effort"], [], "Size")

    if seera_path and os.path.exists(seera_path):
        S["SEERA"] = load_seera(seera_path)
    return S


def load_seera(path):
    """SEERA (Mustafa & Osman, PROMISE 2020; Zenodo 10.5281/zenodo.4066438).

    120 projects, 76 attributes. Column names vary between the released
    versions, so the effort column is located by pattern rather than assumed.
    Edit SEERA_TARGET below if the auto-detection picks the wrong column.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    cand = [c for c in df.columns
            if re.search(r"actual.*effort|effort.*actual|^actual_effort$", c, re.I)]
    if not cand:
        cand = [c for c in df.columns if re.fullmatch(r"(?i)\s*effort\s*", c)]
    if not cand:
        raise SystemExit(f"could not find the effort column in {path}; "
                         f"columns are: {list(df.columns)[:25]} ...")
    target = cand[0]
    print(f"  [SEERA] target column detected: '{target}'")

    # drop obvious identifiers, free-text metadata and any other effort/duration
    # column, which would otherwise leak
    drop = [c for c in df.columns
            if c == target
            or re.search(r"\bid\b|project.?no|organi[sz]ation.?name|comment|note",
                         c, re.I)
            or (re.search(r"effort|duration|cost|productivity", c, re.I)
                and c != target)]
    X = df.drop(columns=drop)
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    size_col = next((c for c in X.columns
                     if re.search(r"object.?points|size|kloc", c, re.I)), None)
    print(f"  [SEERA] {X.shape[0]} rows, {X.shape[1]} features "
          f"({len(cats)} categorical), dropped {len(drop)} columns")
    return X, df[target], cats, size_col


def make_preprocessor(dataset_cats, scale=False):
    """The transformer half of the pipeline, so CQR can reuse it (P8)."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    if dataset_cats:
        return ColumnTransformer(
            [("num", Pipeline(num_steps), lambda d: [c for c in d.columns
                                                     if c not in dataset_cats]),
             ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("oh", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]),
              dataset_cats)], remainder="drop")
    return Pipeline(num_steps)


def make_pipeline_for(dataset_cats, model, scale=False):
    """P8: imputation, encoding and scaling all inside the estimator."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    if dataset_cats:
        pre = ColumnTransformer(
            [("num", Pipeline(num_steps), lambda d: [c for c in d.columns
                                                     if c not in dataset_cats]),
             ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("oh", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]),
              dataset_cats)],
            remainder="drop")
    else:
        pre = Pipeline(num_steps)
    return Pipeline([("pre", pre), ("model", model)])


def clean_rows(X, y):
    """Drop rows with a missing or non-positive target. Features keep their
    NaNs — the pipeline handles them per fold."""
    y = pd.to_numeric(y, errors="coerce")
    ok = y.notna().values & (y.values > 0)
    return X.loc[ok].reset_index(drop=True), y[ok].reset_index(drop=True)


# ---------------------------------------------------------------- learners
def learners(cats):
    L = {
        "RandomForest": make_pipeline_for(
            cats, RandomForestRegressor(n_estimators=400, random_state=0, n_jobs=2)),
        "GradBoost": make_pipeline_for(
            cats, GradientBoostingRegressor(random_state=0)),
        "SVR-RBF": make_pipeline_for(
            cats, SVR(C=10, gamma="scale", epsilon=0.1), scale=True),
    }
    try:
        from xgboost import XGBRegressor
        L["XGBoost"] = make_pipeline_for(
            cats, XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.06,
                               subsample=0.9, verbosity=0, n_jobs=2))
    except ImportError:
        print("  [warn] xgboost unavailable — skipping")
    return L


def make_method(kind, base, alpha, seed, pre=None):
    if kind == "Split conformal":
        return SplitConformal(base, alpha=alpha, random_state=seed)
    if kind == "Cross-conformal":
        return CrossConformal(base, alpha=alpha, random_state=seed)
    if kind == "CV+":
        # CV+ guarantees 1 - 2*alpha, so halve alpha to target the same level
        return CVPlus(base, alpha=alpha / 2, random_state=seed)
    if kind == "CQR":
        return CQR(alpha=alpha, random_state=seed, preprocessor=pre)
    raise ValueError(kind)


# ---------------------------------------------------------------- protocol
def repeated_eval(X, y, cats, method_kind, model_name, base, alpha, repeats,
                  pre=None):
    """Repeated 75/25 splits. Returns one row per repeat."""
    Xv = X.reset_index(drop=True)
    yv = y.values.astype(float)
    out = []
    for seed in range(repeats):
        idx = np.random.default_rng(seed).permutation(len(yv))
        cut = int(.75 * len(yv))
        fit, te = idx[:cut], idx[cut:]
        m = make_method(method_kind, clone(base) if base is not None else None,
                        alpha, seed, pre=pre)
        m.fit(Xv.iloc[fit], yv[fit])
        p, lo, hi, k = m.predict_interval(Xv.iloc[te])
        r = evaluate_intervals(yv[te], p, lo, hi, alpha)
        out.append(dict(method=method_kind, learner=model_name, repeat=seed,
                        n_test=len(te), **r))
    return pd.DataFrame(out)


def summarise(detail, by):
    """Mean, sd and a 95% CI on coverage across repeats (P23)."""
    g = detail.groupby(by)
    s = g.agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
              k_gmean=("k_gmean", "mean"), k_median=("k_median", "mean"),
              k_sd=("k_gmean", "std"), k_iqr=("k_iqr", "mean"),
              interval_score=("interval_score", "mean"),
              MAE=("MAE", "mean"), Pred25=("Pred25", "mean"),
              n_rep=("coverage", "size")).reset_index()
    half = 1.96 * s.coverage_sd / np.sqrt(s.n_rep)
    s["cov_lo95"] = (s.coverage - half) * 100
    s["cov_hi95"] = (s.coverage + half) * 100
    s["coverage"] *= 100
    s["coverage_sd"] *= 100
    s["Pred25"] *= 100
    return s


def paired_dataset_stats(a, b, n_boot=10000, seed=0):
    """Paired dataset-level comparison.

    Within each dataset the per-repeat values are averaged for each method and
    the two averages differenced; the mean of those differences is the reported
    statistic. Datasets are resampled with replacement to give a descriptive
    interval.

    No bootstrap p-value is returned. Resamples are centred on the observed
    effect rather than drawn under the null, so a proportion computed from them
    is not a tail probability. An exact paired sign test is reported instead;
    with four datasets its two-sided floor is 2/2**4 = 0.125, which is recorded
    alongside so the resolution of the test is visible.

    a, b are DataFrames with columns [dataset, repeat, value].
    """
    rng = np.random.default_rng(seed)
    ds = sorted(set(a.dataset) & set(b.dataset))
    am = a.groupby("dataset").value.mean()
    bm = b.groupby("dataset").value.mean()
    diffs = np.array([am[x] - bm[x] for x in ds])
    obs = float(diffs.mean())

    boot = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(ds, size=len(ds), replace=True)
        boot[i] = float((am[pick].values - bm[pick].values).mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])

    n = len(diffs)
    k = int((diffs < 0).sum())
    k = min(k, n - k)
    sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

    return dict(mean_diff_k=obs, boot_lo95=float(lo), boot_hi95=float(hi),
                n_datasets=n,
                datasets_favouring_reference=int((diffs < 0).sum()),
                sign_test_p_exact=round(sign_p, 4),
                min_attainable_p=round(2 / 2 ** n, 4))


# ------------------------------------------------------------- experiments
def exp_methods(S, args):
    """Interval-construction comparison (the comparison the earlier drafts lacked)."""
    kinds = ["Split conformal", "Cross-conformal", "CV+", "CQR"]
    frames = []
    for name, (X, y, cats, sz) in S.items():
        X, y = clean_rows(X, y)
        L = learners(cats)
        for kind in kinds:
            base = L["RandomForest"] if kind != "CQR" else None
            d = repeated_eval(X, y, cats, kind, "RandomForest", base,
                              args.alpha, args.repeats,
                              pre=make_preprocessor(cats))
            d["dataset"] = name
            frames.append(d)
            print(f"  {name:<11}{kind:<18} cov {d.coverage.mean()*100:5.1f}%  "
                  f"k={d.k_gmean.mean():6.2f}  IS={d.interval_score.mean():10.0f}",
                  flush=True)
    detail = pd.concat(frames, ignore_index=True)
    save_table(detail, "methods_detail")
    s = summarise(detail, ["dataset", "method"])
    save_table(s, "methods_summary")
    print("\nCoverage (%) with 95% CI across repeats")
    print(s.pivot_table(index="method", columns="dataset", values="coverage").round(1))
    print("\nGeometric interval factor k")
    print(s.pivot_table(index="method", columns="dataset", values="k_gmean").round(2))

    # P9: dataset-level bootstrap, split conformal as reference
    rows = []
    for kind in kinds[1:]:
        a = detail[detail.method == "Split conformal"][["dataset", "repeat", "k_gmean"]] \
            .rename(columns={"k_gmean": "value"})
        b = detail[detail.method == kind][["dataset", "repeat", "k_gmean"]] \
            .rename(columns={"k_gmean": "value"})
        rows.append(dict(comparison=f"Split conformal vs {kind}",
                         **paired_dataset_stats(a, b)))
    st = save_table(pd.DataFrame(rows), "methods_statistics")
    print("\nPaired dataset-level differences with descriptive bootstrap intervals")
    print(st.round(4).to_string(index=False))


def exp_calibration(S, args):
    """Calibration across nominal levels + curve (P22, P23, P24)."""
    frames = []
    for name, (X, y, cats, sz) in S.items():
        X, y = clean_rows(X, y)
        base = learners(cats)["RandomForest"]
        for alpha in (0.20, 0.10, 0.05):
            d = repeated_eval(X, y, cats, "Split conformal", "RandomForest",
                              base, alpha, args.repeats)
            d["dataset"] = name; d["nominal"] = (1 - alpha) * 100
            frames.append(d)
    detail = pd.concat(frames, ignore_index=True)
    save_table(detail, "calibration_detail")
    s = summarise(detail, ["dataset", "nominal"])
    s["deviation"] = s.coverage - s.nominal
    save_table(s, "calibration_summary")
    print(s[["dataset", "nominal", "coverage", "cov_lo95", "cov_hi95",
             "deviation", "k_gmean"]].round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 5.6))
    for ds, g in s.groupby("dataset"):
        g = g.sort_values("nominal")
        ax.errorbar(g.nominal, g.coverage,
                    yerr=[g.coverage - g.cov_lo95, g.cov_hi95 - g.coverage],
                    marker="o", capsize=3, label=ds)
    ax.plot([78, 97], [78, 97], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("nominal coverage (%)")
    ax.set_ylabel("empirical coverage (%)")
    ax.set_title("Calibration curve with 95% CI across repeats")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    plt.tight_layout(); save_fig("fig_calibration_curve"); plt.close()


def exp_learners(S, args):
    frames = []
    for name, (X, y, cats, sz) in S.items():
        X, y = clean_rows(X, y)
        for lname, base in learners(cats).items():
            d = repeated_eval(X, y, cats, "Split conformal", lname, base,
                              args.alpha, args.repeats)
            d["dataset"] = name
            frames.append(d)
            print(f"  {name:<11}{lname:<14} cov {d.coverage.mean()*100:5.1f}%  "
                  f"k={d.k_gmean.mean():6.2f}", flush=True)
    detail = pd.concat(frames, ignore_index=True)
    save_table(detail, "learners_detail")
    s = save_table(summarise(detail, ["dataset", "learner"]), "learners_summary")
    print("\nCoverage (%)")
    print(s.pivot_table(index="learner", columns="dataset", values="coverage").round(1))
    print("\nGeometric k")
    print(s.pivot_table(index="learner", columns="dataset", values="k_gmean").round(2))

    rows = []
    for other in [l for l in detail.learner.unique() if l != "RandomForest"]:
        a = detail[detail.learner == "RandomForest"][["dataset", "repeat", "k_gmean"]] \
            .rename(columns={"k_gmean": "value"})
        b = detail[detail.learner == other][["dataset", "repeat", "k_gmean"]] \
            .rename(columns={"k_gmean": "value"})
        rows.append(dict(comparison=f"RandomForest vs {other}",
                         **paired_dataset_stats(a, b)))
    print()
    print(save_table(pd.DataFrame(rows), "learners_statistics")
          .round(4).to_string(index=False))


def exp_leakage(S, args):
    """P15: which leakage columns cause the collapse."""
    ch = read_arff(os.path.join(DATA, "china.arff"))
    y = ch["Effort"]
    base_df = ch.drop(columns=["ID", "Effort"])
    PDR = ["PDR_AFP", "PDR_UFP", "NPDR_AFP", "NPDU_UFP"]
    groups = {
        "A: clean": [c for c in base_df.columns if c not in PDR + ["N_effort"]],
        "B: +N_effort only": [c for c in base_df.columns if c not in PDR],
        "C: +productivity ratios only": [c for c in base_df.columns if c != "N_effort"],
        "D: all leakage columns": list(base_df.columns),
    }
    rows = []
    for tag, cols in groups.items():
        X, yy = clean_rows(base_df[cols], y)
        base = make_pipeline_for([], RandomForestRegressor(
            n_estimators=400, random_state=0, n_jobs=2))
        d = repeated_eval(X, yy, [], "Split conformal", "RandomForest",
                          base, args.alpha, args.repeats)
        rows.append(dict(group=tag, n_features=len(cols),
                         coverage=d.coverage.mean() * 100, k=d.k_gmean.mean(),
                         MAE=d.MAE.mean(), Pred25=d.Pred25.mean() * 100,
                         interval_score=d.interval_score.mean()))
        print(f"  {tag:<30} k={rows[-1]['k']:5.2f}  Pred25={rows[-1]['Pred25']:5.1f}%")
    ab = save_table(pd.DataFrame(rows), "leakage_ablation")
    print()
    print(ab.round(2).to_string(index=False))


def exp_subgroup(S, args):
    """P10/P11: group-conditional (subgroup) coverage by project-size tercile,
    marginal against Mondrian. Not 'conditional coverage' in the strict sense."""
    rows = []
    for name, (X, y, cats, sz) in S.items():
        if sz is None or sz not in X.columns:
            continue
        Xc, yc = clean_rows(X, y)
        base = learners(cats)["RandomForest"]
        yv = yc.values.astype(float)
        szv = pd.to_numeric(Xc[sz], errors="coerce").values
        for scheme in ("marginal", "mondrian"):
            bands = {g: [] for g in range(3)}
            overall, kk = [], []
            for seed in range(args.repeats):
                idx = np.random.default_rng(seed).permutation(len(yv))
                cut = int(.75 * len(yv)); fit, te = idx[:cut], idx[cut:]
                edges = np.nanpercentile(szv[fit], [33.3, 66.7])
                bf = np.digitize(szv[fit], edges)
                bt = np.digitize(szv[te], edges)
                lo = np.empty(len(te)); hi = np.empty(len(te)); p = np.empty(len(te))
                if scheme == "marginal":
                    m = SplitConformal(clone(base), alpha=args.alpha,
                                       random_state=seed).fit(Xc.iloc[fit], yv[fit])
                    p, lo, hi, _ = m.predict_interval(Xc.iloc[te])
                else:
                    # one calibration per band; bands too thin fall back to pooled
                    pooled = SplitConformal(clone(base), alpha=args.alpha,
                                            random_state=seed).fit(Xc.iloc[fit], yv[fit])
                    p, lo, hi, _ = pooled.predict_interval(Xc.iloc[te])
                    need = min_calibration_size(args.alpha)
                    for g in range(3):
                        selF = np.where(bf == g)[0]
                        selT = np.where(bt == g)[0]
                        if len(selT) == 0:
                            continue
                        n_cal_g = max(10, int(.33 * len(selF)))
                        if len(selF) < 25 or n_cal_g < need:
                            continue        # keep the pooled interval
                        mg = SplitConformal(clone(base), alpha=args.alpha,
                                            random_state=seed).fit(
                            Xc.iloc[fit[selF]], yv[fit[selF]])
                        pg, log, hig, _ = mg.predict_interval(Xc.iloc[te[selT]])
                        p[selT], lo[selT], hi[selT] = pg, log, hig
                overall.append(np.mean((yv[te] >= lo) & (yv[te] <= hi)))
                kk.append(np.mean(np.sqrt(np.maximum(hi, 1e-12)
                                          / np.maximum(lo, 1e-12))))
                for g in range(3):
                    sel = (bt == g) & np.isfinite(szv[te])
                    if sel.sum():
                        bands[g].append(np.mean((yv[te][sel] >= lo[sel])
                                                & (yv[te][sel] <= hi[sel])))
            rows.append(dict(dataset=name, size_attribute=sz, scheme=scheme,
                             overall=100 * np.mean(overall), k=np.mean(kk),
                             **{f"band{g+1}": 100 * np.mean(v)
                                for g, v in bands.items() if v}))
            print(f"  {name:<11}{scheme:<10} overall {rows[-1]['overall']:5.1f}%  "
                  f"bands "
                  + " ".join(f"{rows[-1].get(f'band{g+1}', float('nan')):5.1f}"
                             for g in range(3)), flush=True)
    sg = save_table(pd.DataFrame(rows), "subgroup_coverage")
    print()
    print(sg.round(1).to_string(index=False))


EXPERIMENTS = {"methods": exp_methods, "calibration": exp_calibration,
               "learners": exp_learners, "leakage": exp_leakage,
               "subgroup": exp_subgroup}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--seera", default=None, help="path to the SEERA csv")
    ap.add_argument("--data", default=None, help="directory holding the datasets")
    args = ap.parse_args()

    global DATA
    if args.data:
        DATA = args.data

    todo = list(EXPERIMENTS) if args.all else (args.exp or [])
    if not todo:
        ap.print_help(); sys.exit(1)

    S = load_datasets(seera_path=args.seera)
    print(f"datasets: {', '.join(f'{k} (n={len(clean_rows(*v[:2])[1])})' for k, v in S.items())}")
    for name in todo:
        print(f"\n=== {name} " + "=" * (58 - len(name)))
        t0 = time.time()
        EXPERIMENTS[name](S, args)
        print(f"  ({time.time() - t0:.0f}s)")
    print("\ndone.")


if __name__ == "__main__":
    main()