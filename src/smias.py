"""Statistics toolkit for the ENSO - CO2 growth-rate analysis.

Notation follows the lecture notes of Statistical Methods in the Atmospheric
Sciences (Wilks): r_k, N', phi, p01, p11, AIC(m), BIC(m).
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
PERIOD = ("1960-01", "2025-12")
SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ",
           "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


# ---------------------------------------------------------------- data
def load_co2_monthly(path=DATA / "co2_mm_mlo.txt"):
    """NOAA GML Mauna Loa monthly mean CO2 (ppm), indexed by month."""
    df = pd.read_csv(path, comment="#", sep=r"\s+", header=None,
                     names=["year", "month", "decdate", "average",
                            "deseason", "ndays", "sdev", "unc"])
    df.index = pd.PeriodIndex.from_fields(year=df.year, month=df.month, freq="M")
    return df["average"].where(df["average"] > 0)


def load_growth_annual(path=DATA / "co2_gr_mlo.txt"):
    """NOAA GML Mauna Loa annual mean growth rate (ppm/yr)."""
    df = pd.read_csv(path, comment="#", sep=r"\s+", header=None,
                     names=["year", "inc", "unc"])
    return df.set_index("year")["inc"]


def load_roni(path=DATA / "RONI.ascii.txt"):
    """NOAA CPC Relative Oceanic Nino Index; each 3-month season is
    assigned to its centre month (DJF -> Jan, JFM -> Feb, ...)."""
    df = pd.read_csv(path, sep=r"\s+")
    month = df.SEAS.map({s: i + 1 for i, s in enumerate(SEASONS)})
    df.index = pd.PeriodIndex.from_fields(year=df.YR, month=month, freq="M")
    return df["ANOM"]


def derived_series():
    """G = C_t - C_{t-12}, G' = detrended G, x = RONI, all on PERIOD."""
    C = load_co2_monthly()
    G = (C - C.shift(12)).loc[PERIOD[0]:PERIOD[1]]
    t = np.arange(len(G))
    b, a = np.polyfit(t, G.values, 1)
    Gp = G - (a + b * t)
    x = load_roni().loc[PERIOD[0]:PERIOD[1]]
    return dict(C=C.loc[PERIOD[0]:PERIOD[1]], G=G, Gp=Gp, x=x,
                trend_a=a, trend_b_decade=b * 120)


# ---------------------------------------------------------------- summaries
def summary(s):
    from scipy import stats
    s = np.asarray(s, float)
    q1, q2, q3 = np.percentile(s, [25, 50, 75])
    return dict(n=len(s), mean=s.mean(), sd=s.std(ddof=1), min=s.min(), q25=q1,
                median=q2, q75=q3, max=s.max(), skewness=stats.skew(s, bias=False))


# ---------------------------------------------------------------- autocorrelation
def acf(x, kmax):
    """r_k, k = 0..kmax (common mean, divisor sum over all N)."""
    x = np.asarray(x, float)
    d = x - x.mean()
    den, n = (d ** 2).sum(), len(x)
    return np.array([1.0] + [(d[:n - k] * d[k:]).sum() / den
                             for k in range(1, kmax + 1)])


def large_lag_se(r, n):
    """sqrt(Var r_k) = sqrt((1 + 2 sum_{i<k} r_i^2) / n) for k = 1..len(r)-1."""
    return np.array([np.sqrt((1 + 2 * np.sum(r[1:k] ** 2)) / n)
                     for k in range(1, len(r))])


def effective_n(n, r1x, r1y=None):
    """N' = N(1 - r1)/(1 + r1), or N(1 - r1x r1y)/(1 + r1x r1y) for two series."""
    p = r1x if r1y is None else r1x * r1y
    return n * (1 - p) / (1 + p)


def ccf(x, y, kmax):
    """r_xy(k) = corr(x_t, y_{t+k}); k > 0 means x leads y."""
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    n = len(x)
    den = np.sqrt((x ** 2).sum() / n * (y ** 2).sum() / n)
    out = {}
    for k in range(-kmax, kmax + 1):
        c = (x[:n - k] * y[k:]).sum() / n if k >= 0 else (y[:n + k] * x[-k:]).sum() / n
        out[k] = c / den
    return pd.Series(out)


# ---------------------------------------------------------------- AR models
def yule_walker(x, K):
    """AR(K) parameters and white-noise variance from the Yule-Walker equations."""
    r = acf(x, K)
    R = np.array([[r[abs(i - j)] for j in range(K)] for i in range(K)])
    phi = np.linalg.solve(R, r[1:K + 1])
    return phi, (1 - phi @ r[1:K + 1]) * np.var(x, ddof=1)


def ar_order_table(x, mmax):
    """AIC(m) = n ln[n s2e/(n-m-1)] + 2(m+1); BIC uses (m+1) ln n."""
    x = np.asarray(x, float)
    n, rows = len(x), []
    for m in range(mmax + 1):
        s2 = np.var(x, ddof=1) if m == 0 else yule_walker(x, m)[1]
        T = n * np.log(n * s2 / (n - m - 1))
        rows.append(dict(m=m, s2e=s2, AIC=T + 2 * (m + 1), BIC=T + (m + 1) * np.log(n)))
    return pd.DataFrame(rows)


def ar_residuals(x, phi):
    x = np.asarray(x, float) - np.mean(x)
    K = len(phi)
    return np.array([x[t] - sum(phi[k] * x[t - k - 1] for k in range(K))
                     for t in range(K, len(x))])


def theoretical_acf_ar2(phi1, phi2, kmax):
    rho = [1.0, phi1 / (1 - phi2)]
    rho.append(phi1 * rho[1] + phi2)
    for _ in range(3, kmax + 1):
        rho.append(phi1 * rho[-1] + phi2 * rho[-2])
    return np.array(rho[:kmax + 1])


# ---------------------------------------------------------------- Markov chains
def transition_counts(states, m):
    s, cnt = list(states), {}
    for t in range(m, len(s)):
        key = tuple(s[t - m:t + 1])
        cnt[key] = cnt.get(key, 0) + 1
    return cnt


def markov_loglik(states, m, start=3):
    """L_m = sum n_{..ij} ln p_{..ij}; all orders use the same n - start points."""
    s = list(states)[start - m:]
    cnt, L = transition_counts(s, m), 0.0
    for key, n in cnt.items():
        tot = sum(v for k2, v in cnt.items() if k2[:-1] == key[:-1])
        L += n * np.log(n / tot)
    return L


def markov_order_table(states, mmax=3, s=2, start=3):
    n = len(states) - start
    rows = []
    for m in range(mmax + 1):
        L = markov_loglik(states, m, start)
        rows.append(dict(m=m, L=L, AIC=-2 * L + 2 * s ** m * (s - 1),
                         BIC=-2 * L + s ** m * np.log(n)))
    return pd.DataFrame(rows)


def two_state_chain(states):
    s = np.asarray(states, int)
    n = np.zeros((2, 2), int)
    for a, b in zip(s[:-1], s[1:]):
        n[a, b] += 1
    p01, p11 = n[0, 1] / n[0].sum(), n[1, 1] / n[1].sum()
    e = np.outer(n.sum(1), n.sum(0)) / n.sum()
    return dict(n00=n[0, 0], n01=n[0, 1], n10=n[1, 0], n11=n[1, 1], p01=p01, p11=p11,
                pi1=p01 / (1 + p01 - p11), r1=p11 - p01, chi2=((n - e) ** 2 / e).sum(),
                mean_spell_1=1 / (1 - p11), mean_spell_0=1 / p01)


# ---------------------------------------------------------------- distributions
def gamma_thom(x):
    x = np.asarray(x, float)
    D = np.log(x.mean()) - np.log(x).mean()
    a = (1 + np.sqrt(1 + 4 * D / 3)) / (4 * D)
    return a, x.mean() / a, D


def gamma_mom(x):
    x = np.asarray(x, float)
    return x.mean() ** 2 / x.var(ddof=1), x.var(ddof=1) / x.mean()
