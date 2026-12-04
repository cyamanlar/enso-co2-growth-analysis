"""Machine-learning toolkit that mirrors the classical statistics in smias.py.

Every function compares an ML method with its statistical counterpart, under
time-aware validation (no shuffling, a gap between train and test so that
autocorrelation cannot leak information across the split).

    statistics (smias.py)            ML counterpart (mlkit.py)
    parametric pdf + K-S / AIC       density estimation scored on held-out log-likelihood
    Pearson r, CCF                   mutual information (captures nonlinear dependence)
    Markov chain transition probs    probabilistic classifiers (logistic, gradient boosting)
    AR(p) forecast                   regression on lagged features (ridge, random forest)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# ---------------------------------------------------------------- validation
def time_splits(n, n_splits=5, test_size=60, gap=12):
    """Rolling-origin splits. `gap` samples between train and test are dropped
    so that the persistence of the series does not leak into the test fold
    (choose gap >= decorrelation time)."""
    return list(TimeSeriesSplit(n_splits=n_splits, test_size=test_size, gap=gap).split(np.arange(n)))


def lag_features(series, lags, prefix):
    """DataFrame with columns prefix_lag0 ... prefix_lagK (an AR design matrix)."""
    return pd.DataFrame({f"{prefix}_lag{k}": series.shift(k) for k in lags})


# ---------------------------------------------------------------- scores
def rmse(y, yhat):
    return float(np.sqrt(mean_squared_error(y, yhat)))


def skill(score, ref):
    """Generic skill score: 1 - score/ref (1 = perfect, 0 = no better than reference)."""
    return 1.0 - score / ref


def prob_scores(y, p, p_clim):
    """Brier score, Brier skill score vs climatology, ROC AUC."""
    bs = brier_score_loss(y, p)
    bs_ref = brier_score_loss(y, np.full_like(p, p_clim, dtype=float))
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return dict(BS=bs, BSS=skill(bs, bs_ref), AUC=auc)


def reliability(y, p, bins=5):
    """Observed frequency per forecast-probability bin (reliability diagram data)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), (idx == b).sum())
            for b in range(bins) if (idx == b).any()]
    return pd.DataFrame(rows, columns=["forecast", "observed", "n"])


# ---------------------------------------------------------------- dependence
def pearson_vs_mi(x, y, lags, n_neighbors=5, seed=0):
    """Pearson r and mutual information (nats) between x(t) and y(t+k)."""
    from sklearn.feature_selection import mutual_info_regression
    rows = []
    for k in lags:
        a, b = x.values[: len(x) - k], y.values[k:]
        ok = ~(np.isnan(a) | np.isnan(b))
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        mi = mutual_info_regression(a[ok, None], b[ok], n_neighbors=n_neighbors,
                                    random_state=seed)[0]
        # MI of a bivariate Gaussian with the same r: -0.5 ln(1 - r^2)
        rows.append(dict(lag=k, pearson_r=r, mi=mi, mi_gaussian=-0.5 * np.log(1 - r * r)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- density
def heldout_loglik(x, split=0.7, components=(1, 2, 3)):
    """Mean held-out log-likelihood: Gaussian fit vs Gaussian mixtures vs KDE.
    The time order is kept: fit on the first part, score on the rest."""
    from scipy import stats
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import KernelDensity
    x = np.asarray(x, float)
    n = int(len(x) * split)
    tr, te = x[:n, None], x[n:, None]
    out = {"Gaussian (parametric, MoM)": stats.norm(tr.mean(), tr.std(ddof=1)).logpdf(te).mean()}
    for c in components[1:]:
        gm = GaussianMixture(c, random_state=0).fit(tr)
        out[f"Gaussian mixture, {c} comp."] = gm.score(te)
    bw = 1.06 * tr.std() * len(tr) ** -0.2           # Silverman's rule
    out["Kernel density (Silverman bw)"] = KernelDensity(bandwidth=bw).fit(tr).score_samples(te).mean()
    return pd.Series(out, name="heldout_loglik")


# ---------------------------------------------------------------- Markov baseline
def markov_prob(states_train, current_state, steps=1):
    """Pr(state = 1 after `steps`) from a first-order two-state chain fitted
    on the training states (the statistical baseline for classifiers)."""
    s = np.asarray(states_train, int)
    n = np.zeros((2, 2))
    for a, b in zip(s[:-1], s[1:]):
        n[a, b] += 1
    P = n / n.sum(1, keepdims=True)
    Pk = np.linalg.matrix_power(P, steps)
    return Pk[np.asarray(current_state, int), 1]
