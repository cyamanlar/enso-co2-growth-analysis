"""Parts A-C: time series and stationarity, conditional probabilities,
El Nino counts, and distribution fitting / goodness of fit.

    python scripts/01_timeseries_probability_distributions.py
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
LAG = 9   # lead of RONI over G' found in script 02 (CCF maximum)

d = sm.derived_series()
C, G, Gp, x = d["C"], d["G"], d["Gp"], d["x"]
N = len(G)

# ------------------------------------------------------------ Part A
summ = pd.DataFrame({k: sm.summary(v) for k, v in
                     {"C (ppm)": C, "G (ppm/yr)": G, "G' (ppm/yr)": Gp, "RONI (degC)": x}.items()}).T
summ.round(3).to_csv(RES / "A_summary.csv")
rC = sm.acf(C, 12)
print(f"N = {N}; trend of G = {d['trend_b_decade']:.3f} ppm/yr per decade; "
      f"r1(C) = {rC[1]:.3f}, r12(C) = {rC[12]:.3f}")

tt = G.index.to_timestamp()
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(C.index.to_timestamp(), C, lw=0.8, c=ps.BLUE)
ax[0].set_ylabel("C (ppm)"); ax[0].set_title("Mauna Loa monthly CO₂ (NOAA GML)")
t = np.arange(N)
ax[1].plot(tt, G, lw=0.8, c=ps.BLUE, label="G = C(t) − C(t−12)")
ax[1].plot(tt, d["trend_a"] + d["trend_b_decade"] / 120 * t, c=ps.INK, ls="--", lw=1, label="linear trend")
ax[1].set_ylabel("G (ppm/yr)"); ax[1].legend(loc="upper left", fontsize=8)
ax[1].set_title("12-month growth rate")
ax[2].plot(tt, Gp, lw=0.8, c=ps.BLUE, label="G′")
a2 = ax[2].twinx(); a2.plot(tt, x, lw=0.8, c=ps.ORANGE, label="RONI"); a2.grid(False)
a2.set_ylabel("RONI (°C)", color=ps.ORANGE); ax[2].set_ylabel("G′ (ppm/yr)")
ax[2].set_title("Detrended growth-rate anomaly G′ (blue) and RONI (orange)")
plt.savefig(FIG / "fig1_series.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
seas = C - C.rolling(12, center=True).mean()
ax[0].boxplot([seas[seas.index.month == k].dropna() for k in range(1, 13)])
ax[0].set_title("CO₂ minus 12-month running mean"); ax[0].set_xlabel("month"); ax[0].set_ylabel("ppm")
ax[1].boxplot([G[G.index.month == k] for k in range(1, 13)])
ax[1].set_title("G by month: seasonal cycle removed"); ax[1].set_xlabel("month"); ax[1].set_ylabel("ppm/yr")
plt.savefig(FIG / "fig2_box_by_month.png"); plt.close()

# ------------------------------------------------------------ Part B
S = (x >= 0.5).astype(int); L = (x <= -0.5).astype(int)
Gk = Gp.shift(-LAG).dropna(); pos = (Gk > 0).astype(int)
Sk, Lk = S.loc[Gk.index], L.loc[Gk.index]
cond = pd.DataFrame({
    "condition": ["El Nino (RONI >= 0.5)", "Neutral", "La Nina (RONI <= -0.5)", "unconditional"],
    "Pr_condition": [S.mean(), 1 - S.mean() - L.mean(), L.mean(), 1.0],
    f"Pr_Gp_t+{LAG}_positive": [pos[Sk == 1].mean(), pos[(Sk == 0) & (Lk == 0)].mean(),
                               pos[Lk == 1].mean(), pos.mean()]})
cond.round(3).to_csv(RES / "B_conditional_probabilities.csv", index=False)
tab = pd.crosstab(Sk, pos)
chi2, p, _, exp = stats.chi2_contingency(tab, correction=False)
print(f"Part B: chi2 = {chi2:.1f} (expected {exp.round(1).tolist()})")

s, ep, i = S.values, [], 0
while i < len(s):
    if s[i]:
        j = i
        while j < len(s) and s[j]:
            j += 1
        if j - i >= 5:
            ep.append(dict(start=str(S.index[i]), months=j - i))
        i = j
    else:
        i += 1
ep = pd.DataFrame(ep); ep.to_csv(RES / "B_el_nino_episodes.csv", index=False)
onset = ep.start.str[:4].astype(int)
counts = [((onset >= b) & (onset < b + 5)).sum() for b in range(1960, 2020, 5)] + \
         [((onset >= 2020) & (onset <= 2025)).sum()]
mu = np.mean(counts)
print(f"Part B: {len(ep)} episodes, mean {ep.months.mean():.1f} months; "
      f"onsets per 5 yr: mean {mu:.2f}, var {np.var(counts, ddof=1):.2f}")

# ------------------------------------------------------------ Part C
g = sm.load_growth_annual().loc[1960:2025].values
n = len(g)
gm_a, gm_b, D = sm.gamma_thom(g)
my, sy = np.log(g).mean(), np.log(g).std(ddof=1)
cands = {"Normal": stats.norm(g.mean(), g.std(ddof=1)),
         "Gamma (Thom)": stats.gamma(gm_a, scale=gm_b),
         "Lognormal": stats.lognorm(sy, scale=np.exp(my))}
gs, idx = np.sort(g), np.arange(1, n + 1)
pp = (idx - 0.4) / (n + 0.2)
rows = []
for name, dist in cands.items():
    F = dist.cdf(gs)
    ks = np.max(np.maximum(abs(F - idx / n), abs(F - (idx - 1) / n)))
    ppcc = np.corrcoef(gs, dist.ppf(pp))[0, 1]
    O = np.histogram(g, bins=dist.ppf(np.linspace(0, 1, 7)))[0]
    ll = dist.logpdf(g).sum()
    rows.append(dict(distribution=name, KS=ks, PPCC=ppcc, chi2=((O - n / 6) ** 2 / (n / 6)).sum(),
                     loglik=ll, AIC=-2 * ll + 4))
rng = np.random.default_rng(0)
ppcc_crit = np.percentile([np.corrcoef(np.sort(rng.normal(size=n)), stats.norm.ppf(pp))[0, 1]
                           for _ in range(5000)], 5)
gof = pd.DataFrame(rows)
gof.round(4).to_csv(RES / "C_goodness_of_fit.csv", index=False)
print(f"Part C: n = {n}, gamma alpha = {gm_a:.2f}, beta = {gm_b:.3f} (D = {D:.4f}); "
      f"crit KS(Lilliefors) = {0.886/np.sqrt(n):.3f}, PPCC = {ppcc_crit:.3f}, chi2 = {stats.chi2.ppf(.95, 3):.2f}")
print(gof.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].hist(g, bins=np.arange(0, 3.8, 0.3), density=True, color="#d6e4f5", edgecolor=ps.BLUE)
xx = np.linspace(0.01, 3.8, 300)
for (nm, dist), c in zip(cands.items(), [ps.INK, ps.ORANGE, ps.MUTED]):
    ax[0].plot(xx, dist.pdf(xx), c=c, lw=1.5, label=nm)
    ax[1].plot(dist.ppf(pp), gs, "o", ms=3, c=c, label=nm)
ax[0].set_title(f"Annual growth rate 1960–2025 (n = {n})"); ax[0].set_xlabel("ppm/yr"); ax[0].legend(fontsize=8)
ax[1].plot([0, 3.6], [0, 3.6], c=ps.AXIS, lw=1)
ax[1].set_title("Q-Q plots"); ax[1].set_xlabel("theoretical quantile"); ax[1].set_ylabel("observed quantile"); ax[1].legend(fontsize=8)
plt.savefig(FIG / "fig5_distributions.png"); plt.close()
