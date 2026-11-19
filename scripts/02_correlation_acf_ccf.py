"""Parts D-E: Pearson / Spearman / Kendall correlation with effective sample
size, ACF with large-lag limits, CCF before and after prewhitening.

    python scripts/02_correlation_acf_ccf.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import smias as sm  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
ps.apply()

d = sm.derived_series()
x, Gp = d["x"].values, d["Gp"].values
N = len(x)

# ------------------------------------------------------------ Part E: ACF
rX, rG = sm.acf(x, 36), sm.acf(Gp, 36)
seX, seG = sm.large_lag_se(rX, N), sm.large_lag_se(rG, N)
pd.DataFrame({"lag": range(37), "r_RONI": rX, "r_Gp": rG}).round(4).to_csv(RES / "E_acf.csv", index=False)
print(f"r1: RONI {rX[1]:.3f}, G' {rG[1]:.3f}; N' RONI {sm.effective_n(N, rX[1]):.1f}, "
      f"G' {sm.effective_n(N, rG[1]):.1f}; 2/sqrt(N) = {2/np.sqrt(N):.3f}")

# ------------------------------------------------------------ Part E: CCF
cc = sm.ccf(x, Gp, 24)
kmax = int(cc.idxmax())
KX = int(sm.ar_order_table(x, 12).AIC.idxmin())
KG = int(sm.ar_order_table(Gp, 15).AIC.idxmin())
eX = sm.ar_residuals(x, sm.yule_walker(x, KX)[0])
eG = sm.ar_residuals(Gp, sm.yule_walker(Gp, KG)[0])
Lm = min(len(eX), len(eG)); eX, eG = eX[-Lm:], eG[-Lm:]
ccp = sm.ccf(eX, eG, 24)
pd.DataFrame({"k": cc.index, "r_raw": cc.values, "r_prewhitened": ccp.values}).round(4) \
    .to_csv(RES / "E_ccf.csv", index=False)
print(f"CCF max at k = {kmax} (r = {cc[kmax]:.3f}); prewhitened with AR({KX}), AR({KG}): "
      f"max at k = {int(ccp.idxmax())} (r = {ccp.max():.3f}, limit {2/np.sqrt(Lm):.3f})")

# ------------------------------------------------------------ Part D
r1x, r1y = rX[1], rG[1]
Ne = sm.effective_n(N, r1x, r1y)
rows = []
for lag in (0, kmax):
    a, b = x[:N - lag], Gp[lag:]
    r = np.corrcoef(a, b)[0, 1]
    rows.append(dict(lag=lag, pearson=r, spearman=stats.spearmanr(a, b)[0],
                     kendall=stats.kendalltau(a, b)[0],
                     t_N=r * np.sqrt(N - 2) / np.sqrt(1 - r * r),
                     t_Neff=r * np.sqrt(Ne - 2) / np.sqrt(1 - r * r), r2=r * r))
corr = pd.DataFrame(rows)
corr.round(4).to_csv(RES / "D_correlation.csv", index=False)
print(f"N' = {Ne:.1f}, t crit = {stats.t.ppf(.975, Ne - 2):.3f}")
print(corr.round(3).to_string(index=False))

# ------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a_, r_, se, nm in [(ax[0], rX, seX, "RONI"), (ax[1], rG, seG, "G′")]:
    a_.bar(range(37), r_, width=0.6, color=ps.BLUE)
    a_.axhline(2 / np.sqrt(N), c=ps.ORANGE, ls="--", lw=1, label="±2/√N")
    a_.axhline(-2 / np.sqrt(N), c=ps.ORANGE, ls="--", lw=1)
    a_.plot(range(1, 37), 2 * se, c=ps.MUTED, lw=1, label="±2 large-lag SE")
    a_.plot(range(1, 37), -2 * se, c=ps.MUTED, lw=1)
    a_.set_title(f"ACF of {nm} (N = {N})"); a_.set_xlabel("lag k (months)"); a_.legend(fontsize=8)
plt.savefig(FIG / "fig3_acf.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
ax[0].bar(cc.index, cc.values, color=ps.BLUE)
ax[0].set_title("CCF, x = RONI, y = G′ (raw)"); ax[0].set_xlabel("k (months); k > 0: RONI leads")
ax[1].bar(ccp.index, ccp.values, color=ps.ORANGE)
ax[1].set_title(f"After prewhitening, AR({KX}) and AR({KG})"); ax[1].set_xlabel("k (months)")
for a_, n_ in [(ax[0], N), (ax[1], Lm)]:
    a_.axhline(2 / np.sqrt(n_), c=ps.MUTED, ls="--", lw=1); a_.axhline(-2 / np.sqrt(n_), c=ps.MUTED, ls="--", lw=1)
plt.savefig(FIG / "fig4_ccf.png"); plt.close()
