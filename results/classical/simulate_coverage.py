#!/usr/bin/env python3
"""Coverage simulation behind Section 4.2 of the manuscript.

The question: does the conservative bias of split conformal track the bound
1/(m+1), as the small-benchmark results appeared to suggest?

Twenty-eight conditions: four error distributions crossed with seven sample
sizes, 200 replications each. The generator produces a strictly positive,
right-skewed target so that the log-space interval of Section 3.4 applies.

    python simulate_coverage.py            # writes simulation_coverage.csv

Answer, for the record: it does not. The mean deviation from nominal is 0.69
points against a bound admitting 9.09 at n = 20, so the bound is a ceiling that
is respected rather than a prediction of the observed bias.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ALPHA = 0.10
N_REPS = 200
SIZES = [20, 40, 60, 100, 250, 500, 1000]
DISTS = ["gaussian", "lognormal", "heavy-tailed", "heteroscedastic"]


def conformal_q(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def generate(dist, n, rng, d=5):
    """Strictly positive, right-skewed target, as effort data are."""
    X = rng.normal(size=(n, d))
    mu = X @ np.array([1.0, 0.7, -0.5, 0.3, 0.1])
    if dist == "gaussian":
        e = rng.normal(0, 1, n)
    elif dist == "lognormal":
        e = rng.lognormal(0, 0.7, n) - np.exp(0.245)
    elif dist == "heavy-tailed":
        e = rng.standard_t(3, n)
    else:                                   # heteroscedastic
        e = rng.normal(0, 1, n) * (0.3 + np.abs(X[:, 0]))
    return X, np.exp(1.5 + 0.4 * mu + 0.4 * e)


def main():
    rows = []
    for dist in DISTS:
        for n in SIZES:
            covs = []
            for r in range(N_REPS):
                rng = np.random.default_rng(1000 * r + n)
                X, y = generate(dist, n + 200, rng)
                Xtr, ytr, Xte, yte = X[:n], y[:n], X[n:], y[n:]
                ncal = max(10, int(0.33 * n))
                idx = np.random.default_rng(r).permutation(n)
                cal, tr = idx[:ncal], idx[ncal:]
                m = Ridge(alpha=1.0).fit(Xtr[tr], np.log(ytr[tr]))
                q = conformal_q(np.abs(np.log(ytr[cal]) - m.predict(Xtr[cal])), ALPHA)
                lp = m.predict(Xte)
                lo, hi = np.exp(lp - q), np.exp(lp + q)
                covs.append(np.mean((yte >= lo) & (yte <= hi)))
            ncal = max(10, int(0.33 * n))
            rows.append(dict(dist=dist, n=n, n_cal=ncal,
                             coverage=100 * np.mean(covs),
                             dev=100 * np.mean(covs) - 100 * (1 - ALPHA),
                             theory=100 / (ncal + 1)))
    df = pd.DataFrame(rows)
    out = Path(__file__).resolve().parent / "simulation_coverage.csv"
    df.to_csv(out, index=False)
    print(f"written to {out}")
    print(df.pivot_table(index="n", columns="dist", values="dev").round(2))
    print(f"\nmean deviation {df.dev.mean():.2f} pp, max {df.dev.max():.2f} pp")
    print(f"bound at n=20: {100/(max(10,int(0.33*20))+1):.2f} pp")
    print(f"correlation(n_cal, deviation): {np.corrcoef(df.n_cal, df.dev)[0,1]:.3f}")


if __name__ == "__main__":
    main()
