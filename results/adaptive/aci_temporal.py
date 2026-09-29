#!/usr/bin/env python3
"""
aci_temporal.py — does adaptive conformal inference repair the temporal collapse?

The temporal experiments showed coverage falling roughly twenty points below
nominal once the test period follows the training period. That is what violating
exchangeability looks like. Adaptive conformal inference (Gibbs & Candes, 2021)
is the standard response: alpha is updated online from observed miscoverage,

    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)

where err_t is 1 if the realised value fell outside the interval. Coverage is
then guaranteed in the long run without any exchangeability assumption, at the
cost of intervals whose width moves over time.

Three methods are compared on the same temporal stream:

  static      the split-conformal quantile, frozen. The failing baseline.
  aci         alpha adapts online; the calibration residuals stay fixed.
  aci+window  alpha adapts and the calibration set is a rolling window that
              absorbs each newly observed residual.

Feedback timing. The stream is ordered by the date the estimate was made, and
each realised value is used to update alpha before the next item is scored.
That is immediate feedback. Real deployment is not immediate: several tasks may
be estimated before any of them completes, so an outcome would become available
only at its completion date. This implementation therefore simulates immediate
feedback, and results from it bound what a delayed-feedback deployment could
achieve rather than describing one. Ordering by completion date and releasing
each outcome only when known would give the realistic variant; it is not done
here.

Usage
-----
    python aci_temporal.py --dataset sip --gamma 0.01
    python aci_temporal.py --dataset both
"""
import argparse, math, os, sys, io, zipfile, warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments_sip import load_sip, load_huijgens, pipe, save_table, OUT_T as OUT_DIR

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)


def conformal_q(residuals, alpha):
    """Finite-sample conformal quantile; inf when the level is unsupported."""
    if alpha <= 0:
        return np.inf
    if alpha >= 1:
        return 0.0
    v = np.sort(np.asarray(residuals))
    n = len(v)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(v[k - 1])


def alpha_floor(m):
    """Smallest alpha a calibration set of m points can support with a finite
    quantile: ceil((m+1)(1-alpha)) <= m requires alpha >= 1/(m+1). Without this
    floor, adaptive updates drive alpha down until the interval becomes
    unbounded, which reads as perfect coverage while carrying no information."""
    return 1.0 / (m + 1)


def run_stream(cal_res, preds_log, y_log, alpha, gamma, mode, window=None,
               clamp=True):
    """Walk the test stream in time order.

    cal_res    calibration residuals in log space
    preds_log  model predictions on the test stream, in log space
    y_log      realised values, log space
    mode       'static' | 'aci' | 'aci_window'
    """
    R = list(cal_res)
    a_t = alpha
    cov, widths, alphas, at_floor = [], [], [], []
    q_static = conformal_q(R, alpha)
    for t in range(len(y_log)):
        if mode == "static":
            q = q_static
        else:
            lo_a = alpha_floor(len(R)) if clamp else 1e-4
            q = conformal_q(R, min(max(a_t, lo_a), .999))
        lo, hi = preds_log[t] - q, preds_log[t] + q
        covered = (y_log[t] >= lo) and (y_log[t] <= hi)
        cov.append(covered)
        widths.append(math.exp(q) if np.isfinite(q) else np.inf)
        alphas.append(a_t)
        at_floor.append(a_t <= alpha_floor(len(R)) + 1e-12)
        if mode != "static":
            a_t = a_t + gamma * (alpha - (0.0 if covered else 1.0))
            # clamp the state itself, not only its use. Gibbs & Candes let
            # alpha_t leave [0, 1] and rely on it drifting back, but an alpha
            # reported as negative reads as a defect, and below the floor the
            # quantile is infinite anyway, so nothing is lost by holding it there.
            if clamp:
                a_t = min(max(a_t, alpha_floor(len(R))), 0.999)
        if mode == "aci_window":
            R.append(abs(y_log[t] - preds_log[t]))
            if window and len(R) > window:
                R = R[-window:]
    cov = np.array(cov, float)
    w = np.array(widths, float)
    finite = np.isfinite(w)
    return dict(coverage=100 * cov.mean(),
                alpha_floor=alpha_floor(len(R)),
                k_gmean=float(np.exp(np.mean(np.log(w[finite])))) if finite.any() else np.inf,
                k_median=float(np.median(w[finite])) if finite.any() else np.inf,
                unbounded=float(np.mean(~finite)),
                alpha_final=float(alphas[-1]),
                alpha_min=float(np.min(alphas)),
                frac_at_floor=float(np.mean(at_floor)),
                cov_first_half=100 * cov[:len(cov) // 2].mean(),
                cov_second_half=100 * cov[len(cov) // 2:].mean(),
                n=len(cov)), cov, w, np.array(alphas)


def prepare_temporal(X, y, order, cal_frac=0.25, train_frac=0.75, cats=None,
                     n_estimators=200, seed=0):
    """Oldest train_frac for fitting; within it, the most recent cal_frac becomes
    the calibration set, which is the honest choice when the test set is the
    future."""
    o = np.argsort(order, kind="stable")
    cut = int(train_frac * len(y))
    fit_idx, test_idx = o[:cut], o[cut:]
    ncal = max(20, int(cal_frac * len(fit_idx)))
    tr_idx, cal_idx = fit_idx[:-ncal], fit_idx[-ncal:]

    model = pipe(cats or [], n_estimators)
    ly = np.log(y)
    model.fit(X.iloc[tr_idx], ly[tr_idx])
    cal_res = np.abs(ly[cal_idx] - model.predict(X.iloc[cal_idx]))
    preds = model.predict(X.iloc[test_idx])
    return cal_res, preds, ly[test_idx], len(tr_idx), len(cal_idx)


def experiment(name, X, y, order, cats, alpha, gammas, window, clamp=True):
    print(f"\n=== {name} ===")
    cal_res, preds, y_log, n_tr, n_cal = prepare_temporal(
        X, y, order, cats=cats)
    print(f"  train {n_tr}  calibration {n_cal}  test {len(y_log)}  "
          f"(oldest-first ordering)")
    rows, curves = [], {}
    r, cov, w, al = run_stream(cal_res, preds, y_log, alpha, 0.0, "static",
                               clamp=clamp)
    rows.append(dict(method="static", gamma=np.nan, **r))
    curves["static"] = (cov, w, al)
    for g in gammas:
        for mode, label in (("aci", f"aci g={g}"), ("aci_window", f"aci+window g={g}")):
            r, cov, w, al = run_stream(cal_res, preds, y_log, alpha, g, mode,
                                       window=window, clamp=clamp)
            rows.append(dict(method=label, gamma=g, **r))
            curves[label] = (cov, w, al)
    df = pd.DataFrame(rows)
    print(df[["method", "coverage", "cov_first_half", "cov_second_half",
              "k_gmean", "alpha_final", "alpha_min", "alpha_floor",
              "frac_at_floor", "unbounded"]].round(4).to_string(index=False))
    return df, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="both", choices=["sip", "huijgens", "both"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.005, 0.01, 0.05])
    ap.add_argument("--window", type=int, default=2000)
    ap.add_argument("--no-clamp", action="store_true",
                    help="disable the alpha floor, to reproduce the unbounded "
                         "intervals it prevents")
    ap.add_argument("--data", default=None)
    ap.add_argument("--tag", default=None,
                    help="output filename suffix; defaults to the dataset name")
    args = ap.parse_args()
    if args.data:
        import experiments_sip
        experiments_sip.DATA = args.data

    out = []
    if args.dataset in ("sip", "both"):
        df, feats, cats = load_sip()
        order = df.EstimateOn.values.astype("datetime64[ns]").astype(np.int64)
        d, _ = experiment("SiP  (model + expert estimate)",
                          df[feats + ["HoursEstimate"]],
                          df.HoursActual.values.astype(float), order, cats,
                          args.alpha, args.gammas, args.window,
                          clamp=not args.no_clamp)
        out.append(d.assign(dataset="SiP", arm="model+expert"))

        d, _ = experiment("SiP  (model only, expert estimate withheld)",
                          df[feats], df.HoursActual.values.astype(float),
                          order, cats, args.alpha, args.gammas, args.window,
                          clamp=not args.no_clamp)
        out.append(d.assign(dataset="SiP", arm="model"))

    if args.dataset in ("huijgens", "both"):
        h, X, cats = load_huijgens()
        d, _ = experiment("Huijgens  (cost)", X, h.cost.values.astype(float),
                          h.Year_technical_go_live.values, cats,
                          args.alpha, args.gammas, min(args.window, 200),
                          clamp=not args.no_clamp)
        out.append(d.assign(dataset="Huijgens", arm="model"))

    allout = pd.concat(out, ignore_index=True)
    allout["clamped"] = not args.no_clamp
    allout["gammas"] = ",".join(str(g) for g in args.gammas)

    # one file per run, so successive invocations never overwrite each other
    tag = args.tag or (args.dataset + ("_noclamp" if args.no_clamp else ""))
    save_table(allout, f"aci_{tag}")

    # and a cumulative log, appended
    master = os.path.join(OUT_DIR, "aci_all_runs.csv")
    header = not os.path.exists(master)
    allout.assign(run_tag=tag).to_csv(master, mode="a", header=header, index=False)
    print(f"  appended -> {master}")
    print("\nTarget coverage: %.0f%%" % ((1 - args.alpha) * 100))
    print("Read cov_first_half against cov_second_half: adaptation should show up")
    print("as the second half recovering toward nominal while static does not.")


if __name__ == "__main__":
    main()