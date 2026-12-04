"""Part I: the machine-learning counterpart of each classical method.

  I1  distributions   -> density estimation (Gaussian vs mixtures vs KDE), held-out log-likelihood
  I2  correlation/CCF -> mutual information vs Pearson r over lags 0-24
  I3  Markov chain    -> probabilistic classifiers for El Nino 3 months ahead
                         (Markov baseline vs logistic regression vs gradient boosting),
                         Brier skill score, ROC AUC, reliability, permutation importance

All validation is time-aware: rolling origin, 5 folds x 60 months, 12-month gap.

    python scripts/06_ml_counterparts.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import smias as sm  # noqa: E402
import mlkit as mk  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
ps.apply()
d = sm.derived_series()
x, Gp = d["x"], d["Gp"]

# ---------------------------------------------------------------- I1 density
ll = mk.heldout_loglik(Gp.values)
ll.round(4).to_csv(RES / "I1_density_loglik.csv")
print("I1 held-out log-likelihood of monthly G' (higher is better)\n", ll.round(3).to_string(), "\n")

# ---------------------------------------------------------------- I2 dependence
dep = mk.pearson_vs_mi(x, Gp, range(0, 25))
dep.round(4).to_csv(RES / "I2_pearson_vs_mi.csv", index=False)
print("I2 peak |r| at lag", int(dep.lag[dep.pearson_r.abs().idxmax()]),
      "| peak MI at lag", int(dep.lag[dep.mi.idxmax()]), "\n")

fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.plot(dep.lag, dep.mi, "o-", color=ps.BLUE, label="mutual information (k-NN)")
ax.plot(dep.lag, dep.mi_gaussian, "--", color=ps.ORANGE, label=r"Gaussian MI $-\frac{1}{2}\ln(1-r^2)$")
ax.set_xlabel("Lag k (months), RONI leads G′"); ax.set_ylabel("Mutual information (nats)")
ax.set_title("Linear (r-based) vs total dependence"); ax.legend(frameon=False)
plt.savefig(FIG / "fig9_mutual_information.png"); plt.close()

# ---------------------------------------------------------------- I3 classification
H = 3
S = (x >= 0.5).astype(int)
feat = pd.concat([mk.lag_features(x, range(0, 13), "roni"),
                  mk.lag_features(Gp, [0, 6, 12], "gp"),
                  pd.DataFrame({"sin_m": np.sin(2 * np.pi * x.index.month / 12),
                                "cos_m": np.cos(2 * np.pi * x.index.month / 12)}, index=x.index)], axis=1)
df = feat.assign(y=S.shift(-H), s0=S).dropna()
X, y, s0 = df[feat.columns], df.y.astype(int).values, df.s0.astype(int).values

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
    "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        max_iter=200, min_samples_leaf=20, random_state=0),
}
pred = {k: np.full(len(y), np.nan) for k in ["Climatology", "Markov chain", *models]}
for tr, te in mk.time_splits(len(y), gap=12):
    clim = y[tr].mean()
    pred["Climatology"][te] = clim
    pred["Markov chain"][te] = mk.markov_prob(s0[tr], s0[te], steps=H)
    for name, m in models.items():
        m.fit(X.iloc[tr], y[tr])
        pred[name][te] = m.predict_proba(X.iloc[te])[:, 1]

mask = ~np.isnan(pred["Climatology"])
yt, p_clim = y[mask], y[: np.argmax(mask)].mean()
scores = pd.DataFrame({k: mk.prob_scores(yt, v[mask], p_clim) for k, v in pred.items()}).T
scores.round(4).to_csv(RES / "I3_classification_scores.csv")
print(f"I3 Pr(El Nino at t+{H}) on {mask.sum()} test months\n", scores.round(3).to_string(), "\n")

# permutation importance of the boosting model, fitted on all but the last 60 months
gb = models["Gradient boosting"].fit(X.iloc[:-72], y[:-72])
pi = permutation_importance(gb, X.iloc[-60:], y[-60:], scoring="neg_brier_score",
                            n_repeats=30, random_state=0)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
imp.round(4).to_csv(RES / "I3_permutation_importance.csv", header=["brier_increase"])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for name, c in [("Markov chain", ps.MUTED), ("Logistic regression", ps.BLUE), ("Gradient boosting", ps.ORANGE)]:
    rel = mk.reliability(yt, pred[name][mask])
    ax[0].plot(rel.forecast, rel.observed, "o-", color=c, label=f"{name} (BSS {scores.loc[name, 'BSS']:.2f})")
ax[0].plot([0, 1], [0, 1], ":", color=ps.AXIS)
ax[0].set_xlabel("Forecast probability"); ax[0].set_ylabel("Observed frequency")
ax[0].set_title(f"Reliability, El Niño at t+{H} months"); ax[0].legend(frameon=False, fontsize=8)
top = imp.head(8)[::-1]
ax[1].barh(top.index, top.values, color=ps.BLUE)
ax[1].set_xlabel("Increase in Brier score when shuffled"); ax[1].set_title("Permutation importance (boosting)")
plt.savefig(FIG / "fig10_classification.png"); plt.close()
print("Top features:", ", ".join(imp.head(5).index))
