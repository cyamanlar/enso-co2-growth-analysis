"""Part G: AR models for RONI - Yule-Walker, AIC/BIC, AR(2) stationarity
triangle and pseudo-period, simulation and 12-month forecast.

    python scripts/04_ar_models.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import smias as sm  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
ps.apply()

x = sm.derived_series()["x"].values
tab = sm.ar_order_table(x, 6)
tab.round(5).to_csv(RES / "G_ar_order_selection.csv", index=False)
mA, mB = int(tab.AIC.idxmin()), int(tab.BIC.idxmin())
print(tab.round(4).to_string(index=False)); print(f"AIC -> AR({mA}), BIC -> AR({mB})")

(phi1, phi2), s2 = sm.yule_walker(x, 2)
disc = phi1 ** 2 + 4 * phi2
period = 2 * np.pi / np.arccos(phi1 / (2 * np.sqrt(-phi2))) if disc < 0 else np.nan
rho, r = sm.theoretical_acf_ar2(phi1, phi2, 40), sm.acf(x, 40)
pd.Series(dict(phi1=phi1, phi2=phi2, s2e=s2, phi1_plus_phi2=phi1 + phi2,
               phi2_minus_phi1=phi2 - phi1, discriminant=disc, period_months=period)) \
    .round(4).to_csv(RES / "G_ar2.csv", header=["value"])
print(f"AR(2): phi1 = {phi1:.3f}, phi2 = {phi2:.3f}, pseudo-period = {period:.1f} months")

# simulation with the BIC order (120-month warm-up)
phi, s2K = sm.yule_walker(x, mB)
rng = np.random.default_rng(0)
mu, nsim = x.mean(), 1200 + 120
xs, eps = np.zeros(nsim), rng.normal(0, np.sqrt(s2K), nsim)
for t in range(mB, nsim):
    xs[t] = sum(phi[k] * xs[t - k - 1] for k in range(mB)) + eps[t]
xs = xs[120:] + mu
sim = pd.DataFrame({"observed": [x.mean(), x.std(ddof=1), sm.acf(x, 12)[1], sm.acf(x, 12)[12], (x >= .5).mean()],
                    "simulated": [xs.mean(), xs.std(ddof=1), sm.acf(xs, 12)[1], sm.acf(xs, 12)[12], (xs >= .5).mean()]},
                   index=["mean", "sd", "r1", "r12", "fraction El Nino"])
sim.round(3).to_csv(RES / "G_simulation.csv")

# forecast from the latest RONI value (data beyond 2025 are used here)
roni = sm.load_roni()
last = roni.index[-1]
hist = list(roni.loc["1960-01":].values[-mB:] - mu)
psi = [1.0]
for j in range(1, 13):
    psi.append(sum(phi[k] * psi[j - k - 1] for k in range(mB) if j - k - 1 >= 0))
rows = []
for h in range(1, 13):
    f = sum(phi[k] * hist[-k - 1] for k in range(mB)); hist.append(f)
    se = np.sqrt(s2K * np.sum(np.array(psi[:h]) ** 2))
    rows.append(dict(month=str(last + h), forecast=f + mu, lo95=f + mu - 1.96 * se, hi95=f + mu + 1.96 * se))
fc = pd.DataFrame(rows); fc.round(3).to_csv(RES / "G_forecast.csv", index=False)
print(f"Forecast from {last} (RONI = {roni.iloc[-1]:.2f}):"); print(fc.round(2).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(range(41), r, width=0.6, color="#d6e4f5", edgecolor=ps.BLUE, label="sample ACF")
ax[0].plot(range(41), rho, c=ps.ORANGE, label=f"AR(2): φ1 = {phi1:.2f}, φ2 = {phi2:.2f}")
ax[0].set_title("RONI: sample vs AR(2) ACF"); ax[0].set_xlabel("lag (months)"); ax[0].legend(fontsize=8)
hx = [(last + h).to_timestamp() for h in range(1, 13)]
obs = roni.loc[str(last - 35):]
ax[1].plot(obs.index.to_timestamp(), obs, c=ps.BLUE, label="observed")
ax[1].plot(hx, fc.forecast, c=ps.ORANGE, label=f"AR({mB}) forecast")
ax[1].fill_between(hx, fc.lo95, fc.hi95, color=ps.ORANGE, alpha=0.2, label="95% interval")
for lvl in (0.5, -0.5):
    ax[1].axhline(lvl, c=ps.MUTED, ls=":", lw=1)
ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.setp(ax[1].get_xticklabels(), rotation=30, fontsize=8)
ax[1].set_title(f"RONI forecast from {last}"); ax[1].legend(fontsize=8)
plt.savefig(FIG / "fig7_ar_forecast.png"); plt.close()
