"""
conformal_see.py — corrected implementations.

Two defects in v1 are fixed here.

1. What v1 called "CV+" was cross-conformal: out-of-fold residuals pooled into a
   single quantile, applied to a model refitted on all the data. That is NOT the
   CV+ construction of Barber et al. (2021), and the finite-sample validity of
   cross-conformal at level 1-alpha is not guaranteed. True CV+ builds the
   interval from the fold models' predictions at the test point, and its
   guarantee is 1-2*alpha, not 1-alpha.

2. v1 used log1p. Exponentiating a symmetric log1p interval gives
   (yhat+1)/k - 1, not yhat/k, so the "exactly multiplicative" claim was wrong.
   Since all targets are strictly positive after filtering, log(y) is used here
   and the multiplicative form is exact.

Methods provided: split conformal, cross-conformal (v1 behaviour, kept for
comparison), CV+ (correct), and CQR.
"""
import math
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.ensemble import GradientBoostingRegressor


# ---------------------------------------------------------------- utilities
def min_calibration_size(alpha):
    """Smallest calibration set for which the conformal quantile is finite:
    ceil((n+1)(1-alpha)) <= n requires n >= ceil(1/alpha) - 1.
    At alpha = 0.05 that is 19 points; at 0.10, nine."""
    return math.ceil(1 / alpha) - 1


def _q_upper(v, alpha, warn_label=None):
    """ceil((n+1)(1-alpha))-th smallest — the conformal upper quantile.

    Returns np.inf when the calibration set is too small to support the
    requested level. That is the correct conformal answer, not a bug: with
    fewer than ceil(1/alpha)-1 points the only interval with the required
    guarantee is the whole line. It is reported loudly rather than hidden,
    because a silent infinite interval reads as 100% coverage."""
    v = np.sort(np.asarray(v)); n = len(v)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        need = min_calibration_size(alpha)
        warnings.warn(
            f"{warn_label or 'conformal'}: calibration set has {n} points but "
            f"{need} are needed at alpha={alpha}; the interval is unbounded. "
            f"Use cross-conformal or CV+, which calibrate on all m points, or "
            f"raise cal_frac.", RuntimeWarning, stacklevel=2)
        return np.inf
    return float(v[k - 1])


def _q_lower(v, alpha):
    """floor(alpha(n+1))-th smallest — the conformal lower quantile."""
    v = np.sort(np.asarray(v)); n = len(v)
    k = math.floor(alpha * (n + 1))
    return -np.inf if k < 1 else float(v[k - 1])



def _take(X, idx):
    """Row selection that works for both DataFrames and arrays."""
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _asX(X):
    """Pass DataFrames through untouched so pipelines can see column names and
    dtypes; only coerce plain sequences."""
    return X if hasattr(X, "iloc") else np.asarray(X, float)


class _Base:
    """Common log-space handling. Targets must be strictly positive."""
    def _check(self, y):
        y = np.asarray(y, float)
        if np.any(y <= 0):
            raise ValueError("targets must be strictly positive for log scaling")
        return np.log(y)

    @staticmethod
    def _back(a):
        return np.exp(a)


# ---------------------------------------------------------- split conformal
class SplitConformal(_Base):
    """Classic split conformal. Guarantee: coverage >= 1 - alpha.

    Interval is exactly multiplicative: yhat * [1/k, k] with k = exp(q).
    """
    def __init__(self, base_estimator, alpha=0.10, cal_frac=0.33, random_state=0,
                 cal_order=None):
        """cal_order: optional array giving a temporal ordering of the rows
        handed to fit(). When supplied, the calibration set is the most RECENT
        cal_frac of the data rather than a random sample of it. Under temporal
        deployment this matters far more than the choice of conformal variant."""
        self.base, self.alpha = base_estimator, alpha
        self.cal_frac, self.random_state = cal_frac, random_state
        self.cal_order = cal_order

    def fit(self, X, y):
        X = _asX(X); ly = self._check(y)
        ncal = max(10, int(self.cal_frac * len(ly)))
        if self.cal_order is None:
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(len(ly))
            cal, tr = idx[:ncal], idx[ncal:]
        else:
            o = np.argsort(np.asarray(self.cal_order), kind="stable")
            cal, tr = o[-ncal:], o[:-ncal]
        self.model_ = clone(self.base).fit(_take(X, tr), ly[tr])
        self.q_ = _q_upper(np.abs(ly[cal] - self.model_.predict(_take(X, cal))),
                           self.alpha, "SplitConformal")
        return self

    def predict_interval(self, X):
        lp = self.model_.predict(_asX(X))
        p = self._back(lp)
        return p, self._back(lp - self.q_), self._back(lp + self.q_), \
            np.full(len(lp), math.exp(self.q_))


# ------------------------------------------------------- cross-conformal (v1)
class CrossConformal(_Base):
    """v1 behaviour: pooled out-of-fold residual quantile applied to a model
    refitted on all data. Empirically well behaved, but its finite-sample
    validity at 1-alpha is not established. Retained as a comparison baseline
    and reported as such — not as a guaranteed method."""
    def __init__(self, base_estimator, alpha=0.10, n_folds=5, random_state=0):
        self.base, self.alpha = base_estimator, alpha
        self.n_folds, self.random_state = n_folds, random_state

    def fit(self, X, y):
        X = _asX(X); ly = self._check(y)
        oof = np.empty(len(ly))
        for tr, ca in KFold(self.n_folds, shuffle=True,
                            random_state=self.random_state).split(np.arange(len(ly))):
            oof[ca] = clone(self.base).fit(_take(X, tr), ly[tr]).predict(_take(X, ca))
        self.q_ = _q_upper(np.abs(ly - oof), self.alpha, "CrossConformal")
        self.model_ = clone(self.base).fit(X, ly)
        return self

    def predict_interval(self, X):
        lp = self.model_.predict(_asX(X))
        p = self._back(lp)
        return p, self._back(lp - self.q_), self._back(lp + self.q_), \
            np.full(len(lp), math.exp(self.q_))


# --------------------------------------------------------------- true CV+
class CVPlus(_Base):
    """CV+ of Barber, Candes, Ramdas & Tibshirani (2021).

    For each training point i in fold k(i):
        R_i = |log y_i - f_{-k(i)}(x_i)|
    For a test point x the interval endpoints are order statistics of
        {f_{-k(i)}(x) - R_i}  and  {f_{-k(i)}(x) + R_i}

    Guarantee. The clean 1 - 2*alpha bound belongs to jackknife+. For K-fold
    CV+, Theorem 4 of the same work adds a finite-sample correction, so running
    at alpha/2 does not by itself establish an exact 1 - alpha guarantee. This
    class is used here as an empirical comparison at that setting rather than as
    a method evaluated against a precisely computed theoretical bound.

    The interval is not symmetric in log space, so the multiplicative summary
    reported is the geometric half-factor k(x) = sqrt(U(x)/L(x)).
    """
    def __init__(self, base_estimator, alpha=0.05, n_folds=5, random_state=0):
        self.base, self.alpha = base_estimator, alpha
        self.n_folds, self.random_state = n_folds, random_state

    def fit(self, X, y):
        X = _asX(X); ly = self._check(y)
        m = len(ly)
        self.models_, self.fold_of_ = [], np.empty(m, int)
        self.R_ = np.empty(m)
        for f, (tr, ca) in enumerate(KFold(self.n_folds, shuffle=True,
                                           random_state=self.random_state).split(np.arange(m))):
            mdl = clone(self.base).fit(_take(X, tr), ly[tr])
            self.models_.append(mdl)
            self.fold_of_[ca] = f
            self.R_[ca] = np.abs(ly[ca] - mdl.predict(_take(X, ca)))
        return self

    def predict_interval(self, X):
        X = _asX(X)
        # preds[f, t] = prediction of fold-model f at test point t
        preds = np.stack([mdl.predict(X) for mdl in self.models_])
        # per training point i, the model that did not see it
        per_point = preds[self.fold_of_, :]              # (m, n_test)
        low_c = per_point - self.R_[:, None]
        up_c = per_point + self.R_[:, None]
        m = len(self.R_)
        ki_lo = math.floor(self.alpha * (m + 1))
        ki_up = math.ceil((1 - self.alpha) * (m + 1))
        # a rank outside 1..m is not supported by the sample; clipping it to the
        # sample extremes would silently return a finite interval that carries no
        # guarantee, so the unsupported side is returned as infinite instead
        n_test = preds.shape[1]
        if ki_lo < 1:
            lo = np.full(n_test, -np.inf)
        else:
            lo = np.sort(low_c, axis=0)[ki_lo - 1]
        if ki_up > m:
            warnings.warn(
                f"CVPlus: {m} calibration points cannot support alpha={self.alpha}; "
                f"the upper endpoint is unbounded.", RuntimeWarning, stacklevel=2)
            hi = np.full(n_test, np.inf)
        else:
            hi = np.sort(up_c, axis=0)[ki_up - 1]
        point = np.median(preds, axis=0)
        return (self._back(point), self._back(lo), self._back(hi),
                np.exp((hi - lo) / 2.0))          # geometric half-factor


# ------------------------------------------------------------------- CQR
class CQR(_Base):
    """Conformalized quantile regression (Romano, Patterson & Candes, 2019),
    using gradient boosting quantile regressors in log space.
    Guarantee: coverage >= 1 - alpha. Interval width adapts per point."""
    def __init__(self, alpha=0.10, cal_frac=0.33, random_state=0,
                 preprocessor=None, **gb_kwargs):
        self.alpha, self.cal_frac = alpha, cal_frac
        self.random_state = random_state
        self.preprocessor = preprocessor       # fitted inside each fold (P8)
        self.gb_kwargs = gb_kwargs or dict(n_estimators=200, max_depth=3,
                                           learning_rate=0.08)

    def _qmodel(self, q):
        from sklearn.pipeline import Pipeline as _P
        gb = GradientBoostingRegressor(loss="quantile", alpha=q,
                                       random_state=self.random_state,
                                       **self.gb_kwargs)
        if self.preprocessor is None:
            return gb
        return _P([("pre", clone(self.preprocessor)), ("model", gb)])

    def fit(self, X, y):
        X = _asX(X); ly = self._check(y)
        rng = np.random.default_rng(self.random_state)
        idx = rng.permutation(len(ly))
        ncal = max(10, int(self.cal_frac * len(ly)))
        cal, tr = idx[:ncal], idx[ncal:]
        a = self.alpha / 2
        self.lo_ = self._qmodel(a).fit(_take(X, tr), ly[tr])
        self.hi_ = self._qmodel(1 - a).fit(_take(X, tr), ly[tr])
        self.mid_ = self._qmodel(0.5).fit(_take(X, tr), ly[tr])
        lo_c, hi_c = self.lo_.predict(_take(X, cal)), self.hi_.predict(_take(X, cal))
        scores = np.maximum(lo_c - ly[cal], ly[cal] - hi_c)
        self.q_ = _q_upper(scores, self.alpha, "CQR")
        return self

    def predict_interval(self, X):
        X = _asX(X)
        lo = self.lo_.predict(X) - self.q_
        hi = self.hi_.predict(X) + self.q_
        return (self._back(self.mid_.predict(X)), self._back(lo), self._back(hi),
                np.exp((hi - lo) / 2.0))


# ------------------------------------------------------------------ metrics
def interval_score(y, lo, hi, alpha):
    """Winkler / interval score. Lower is better. Penalises both width and
    misses, so a narrow interval that fails is not rewarded."""
    y = np.asarray(y, float)
    return float(np.mean((hi - lo)
                         + (2 / alpha) * (lo - y) * (y < lo)
                         + (2 / alpha) * (y - hi) * (y > hi)))


def evaluate_intervals(y, point, lo, hi, alpha):
    y = np.asarray(y, float)
    inside = (y >= lo) & (y <= hi)
    unbounded = float(np.mean(~np.isfinite(hi) | (np.asarray(lo) <= 0)))
    kfac = np.sqrt(np.maximum(hi, 1e-12) / np.maximum(lo, 1e-12))
    are = np.abs(y - point) / np.maximum(y, 1e-12)
    return dict(
        coverage=float(inside.mean()),
        k_mean=float(np.mean(kfac)),
        k_median=float(np.median(kfac)),
        k_gmean=float(np.exp(np.mean(np.log(np.maximum(kfac, 1e-12))))),
        k_iqr=float(np.percentile(kfac, 75) - np.percentile(kfac, 25)),
        width=float(np.mean(hi - lo)),
        interval_score=interval_score(y, lo, hi, alpha),
        MAE=float(np.mean(np.abs(y - point))),
        Pred25=float(np.mean(are <= 0.25)),
        unbounded_frac=unbounded,   # 1.0 means the interval carried no information
    )