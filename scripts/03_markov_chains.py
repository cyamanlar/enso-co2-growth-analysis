"""Part F: two-state and three-state Markov chains for ENSO states,
chi-square independence test and AIC/BIC order selection.

    python scripts/03_markov_chains.py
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

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
ps.apply()

x = sm.derived_series()["x"]
S = (x >= 0.5).astype(int)

# monthly (overlapping 3-month seasons) and seasonal (DJF, MAM, JJA, SON) chains
Ss = S[S.index.month.isin([1, 4, 7, 10])]
chains = pd.DataFrame({"monthly": sm.two_state_chain(S.values),
                       "seasonal": sm.two_state_chain(Ss.values)})
chains.to_csv(RES / "F_two_state_chain.csv")
print(chains.round(4).to_string())

orders = sm.markov_order_table(S.values).merge(
    sm.markov_order_table(Ss.values), on="m", suffixes=("_monthly", "_seasonal"))
orders.round(2).to_csv(RES / "F_order_selection.csv", index=False)
print(orders.round(2).to_string(index=False))

# three-state chain L / N / E
st = np.where(x >= 0.5, 2, np.where(x <= -0.5, 0, 1))
T = np.zeros((3, 3), int)
for a, b in zip(st[:-1], st[1:]):
    T[a, b] += 1
P = T / T.sum(1, keepdims=True)
w, v = np.linalg.eig(P.T)
pi = np.real(v[:, np.argmin(abs(w - 1))]); pi /= pi.sum()
lab = ["La Nina", "Neutral", "El Nino"]
out = pd.DataFrame(P, index=lab, columns=lab)
out["stationary_pi"] = pi
out["observed_fraction"] = [(st == k).mean() for k in range(3)]
out.round(4).to_csv(RES / "F_three_state_chain.csv")
print(out.round(3).to_string())

# spell lengths vs geometric
spells, c = [], 0
for v_ in S.values:
    if v_:
        c += 1
    elif c:
        spells.append(c); c = 0
spells = np.array(spells)
p11 = chains.loc["p11", "monthly"]
k = np.arange(1, 25)
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.bar(k, [(spells == i).mean() for i in k], color="#d6e4f5", edgecolor=ps.BLUE, label="observed El Niño spells")
ax.plot(k, p11 ** (k - 1) * (1 - p11), "o-", c=ps.ORANGE, ms=3, lw=1.5, label=f"geometric, p11 = {p11:.3f}")
ax.set_title("El Niño (RONI ≥ 0.5) spell lengths, 1960–2025"); ax.set_xlabel("spell length (months)")
ax.set_ylabel("relative frequency"); ax.legend(fontsize=8)
plt.savefig(FIG / "fig6_markov_spells.png"); plt.close()
