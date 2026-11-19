"""Part H: predict the CO2 growth-rate anomaly 6 months ahead from lagged
RONI. Persistence, climatology and AR baselines vs ridge regression and a
random forest, rolling-origin cross-validation (no shuffling, scaler fitted
on each training fold only).

    python scripts/05_ml_forecast.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import smias as sm  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
ps.apply()
H = 6

d = sm.derived_series()
df = pd.DataFrame({"y": d["Gp"].shift(-H), "g0": d["Gp"]})
for k in range(13):
    df[f"roni_lag{k}"] = d["x"].shift(k)
df = df.dropna()
y, X, g0 = df.y.values, df.drop(columns="y").values, df.g0.values

rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
scores = {m: [] for m in ["Persistence", "Climatology", "AR (G′ only)", "Ridge", "Random forest"]}
coefs = []
for tr, te in TimeSeriesSplit(n_splits=5, test_size=60).split(X):
    scores["Persistence"].append(rmse(y[te], g0[te]))
    scores["Climatology"].append(rmse(y[te], y[tr].mean()))
    b = np.polyfit(g0[tr], y[tr], 1); scores["AR (G′ only)"].append(rmse(y[te], np.polyval(b, g0[te])))
    sc = StandardScaler().fit(X[tr])
    rg = Ridge(alpha=10).fit(sc.transform(X[tr]), y[tr]); coefs.append(rg.coef_)
    scores["Ridge"].append(rmse(y[te], rg.predict(sc.transform(X[te]))))
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=0).fit(X[tr], y[tr])
    scores["Random forest"].append(rmse(y[te], rf.predict(X[te])))

res = pd.DataFrame({"RMSE": {m: np.mean(v) for m, v in scores.items()}})
res["skill_vs_persistence"] = 1 - res.RMSE / res.loc["Persistence", "RMSE"]
res["skill_vs_climatology"] = 1 - res.RMSE / res.loc["Climatology", "RMSE"]
res.round(4).to_csv(RES / "H_ml_scores.csv")
pd.Series(np.mean(coefs, 0), index=df.drop(columns="y").columns).round(3) \
    .to_csv(RES / "H_ridge_coefficients.csv", header=["std_coef"])
print(res.round(3).to_string())

fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.barh(res.index, res.RMSE, color=[ps.MUTED, ps.AXIS, "#9cc0ec", ps.BLUE, ps.ORANGE])
for i, v in enumerate(res.RMSE):
    ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel(f"RMSE of G′ at t+{H} months (ppm/yr)")
ax.set_title("Rolling-origin CV, 5 folds × 60 months")
plt.savefig(FIG / "fig8_ml_skill.png"); plt.close()
