# ENSO and the Growth Rate of Atmospheric CO₂ at Mauna Loa

Statistical analysis of how the **El Niño–Southern Oscillation (ENSO)** modulates the **growth rate of atmospheric CO₂** measured at Mauna Loa, Hawaii, from **January 1960 to December 2025** (N = 792 months). The methods follow *Statistical Methods in the Atmospheric Sciences* (Wilks): probability, theoretical distributions, goodness of fit, correlation, autocorrelation and cross-correlation, Markov chains and autoregressive models, plus a machine-learning extension.

![CO2, growth rate and RONI](figures/fig1_series.png)

## ❓ Questions
1. What are the statistical properties of the CO₂ growth rate and of the ENSO index? *(Parts A–C)*
2. How strong is the ENSO–CO₂ relationship, and at which lag? *(Parts D–E)*
3. How persistent are ENSO states, and which time-series model describes ENSO best? *(Parts F–G)*
4. Can lagged ENSO information predict the CO₂ growth-rate anomaly better than persistence and an AR model? *(Part H)*
5. What does each classical method look like in machine learning, and does the ML version add skill? *(Part I)*

## 📊 Data
| | |
|---|---|
| CO₂ | Mauna Loa monthly mean CO₂ (ppm), [NOAA GML](https://gml.noaa.gov/ccgg/trends/data.html), Mar 1958 – Sep 2026 |
| Growth rate | Mauna Loa annual mean growth rate (ppm/yr), NOAA GML, 1959–2025 |
| ENSO | Relative Oceanic Niño Index, RONI (°C), [NOAA CPC](https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt), Jan 1950 – Sep 2026 |
| Derived | G = C(t) − C(t−12); G′ = detrended G; El Niño state S = 1 if RONI ≥ 0.5 |

Details and citations are in [data/README.md](data/README.md).

## 📈 Key findings
- **Lagged relationship:** the growth-rate anomaly G′ follows RONI with a **9-month lag** (r = 0.47, r² = 0.22). The lag survives prewhitening, and the correlation stays significant with the effective sample size (N′ = 131, t = 6.03). Because G is a 12-month difference, this means the instantaneous CO₂ increment lags ENSO by about **3–4 months**.
- **No simultaneous link:** the lag-0 correlation (r = −0.08) looks significant with N = 792 but is **not** significant with N′. Persistence has to be accounted for.
- **Conditional probability:** nine months after El Niño, G′ is positive **71%** of the time; after La Niña, **25%** (χ² = 57.8).
- **Trend:** the growth rate itself rose from 0.73 to 2.65 ppm/yr (0.29 ppm/yr per decade).
- **Distributions:** annual growth rates are adequately fitted by normal and gamma distributions (K-S, PPCC, χ²). The lognormal fails the PPCC test.
- **Markov chains:** ENSO states are highly persistent (p₁₁ = 0.87 monthly). A first-order chain reproduces state frequencies but not the spell-length distribution; on seasonal data AIC prefers higher orders while BIC selects order 1.
- **AR models:** RONI is a stationary, pseudo-periodic AR process (AR(2) period ≈ 2.4 yr; BIC selects AR(5)). From the latest value (ASO 2026, 1.97 °C) the model forecasts a strong El Niño peaking around **Nov–Dec 2026**, which implies a high CO₂ growth rate in 2027.
- **ML counterparts (Part I):** for El Niño 3 months ahead, logistic regression reaches a Brier skill score of **0.50** (ROC AUC 0.93) vs **0.31** for the first-order Markov chain; gradient boosting (0.49) adds nothing, so the signal is linear. Mutual information peaks at lag 10, next to the Pearson peak at lag 9: no hidden nonlinear dependence. A kernel density beats the Gaussian fit to G′ only marginally on held-out data.
- **Machine learning:** for 6-month forecasts of G′, ridge regression and a random forest beat persistence by **26%** in RMSE (and climatology by 11%). The random forest adds nothing over ridge, so the relationship is essentially linear.

| Cross-correlation (Part E) | AR model and forecast (Part G) |
|---|---|
| ![ccf](figures/fig4_ccf.png) | ![ar](figures/fig7_ar_forecast.png) |

| Distributions (Part C) | ML skill (Part H) |
|---|---|
| ![distributions](figures/fig5_distributions.png) | ![ml](figures/fig8_ml_skill.png) |

| Pearson vs mutual information (Part I) | El Niño classifiers (Part I) |
|---|---|
| ![mi](figures/fig9_mutual_information.png) | ![clf](figures/fig10_classification.png) |

## 🔧 Methods
- **A. Time series:** summary measures, monthly box plots, stationarity via 12-month differencing and linear detrending.
- **B. Probability:** conditional probabilities Pr{G′ > 0 | ENSO phase}, 2×2 χ² test, El Niño episode counts with a Poisson model.
- **C. Distributions:** normal, gamma (method of moments and Thom's MLE) and lognormal fits to annual growth rates; K-S (Lilliefors), PPCC and χ² goodness-of-fit tests; AIC.
- **D. Correlation:** Pearson, Spearman and Kendall τ; t test with N and with N′ = N(1 − r₁ₓr₁ᵧ)/(1 + r₁ₓr₁ᵧ).
- **E. ACF / CCF:** correlograms with ±2/√N and large-lag limits; CCF for k = −24…24 before and after prewhitening (equal-footing approach).
- **F. Markov chains:** two-state (monthly and seasonal) and three-state (La Niña / Neutral / El Niño) chains, χ² independence test, AIC/BIC for orders 0–3.
- **G. AR models:** Yule–Walker AR(1)–AR(6), AIC/BIC, AR(2) stationarity triangle and pseudo-period, simulation with warm-up, 12-month forecast with 95% intervals.
- **H. ML:** persistence, climatology and AR baselines vs ridge regression and random forest; rolling-origin cross-validation (5 folds × 60 months, scaler fitted on each training fold only).
- **I. ML counterparts:** each statistical method next to its ML analogue (see table below); details in [MODEL_CARD.md](MODEL_CARD.md).

## 🤖 Statistics ↔ machine learning
| Classical method (Parts A–H) | ML counterpart (Part I) | Why this algorithm | Result |
|---|---|---|---|
| Parametric pdf + K-S / AIC | Gaussian mixture, kernel density, scored on held-out log-likelihood | Lets the data choose the shape; held-out likelihood is the ML version of AIC | KDE −0.890 vs Gaussian −0.899: Gaussian is adequate |
| Pearson r, CCF | Mutual information (k-NN estimator) | Detects nonlinear dependence that r misses | MI peak lag 10 ≈ r peak lag 9: dependence is linear |
| Two-state Markov chain | Logistic regression, gradient boosting with lagged RONI | Uses more predictors than "today's state"; outputs calibrated probabilities | BSS 0.50 / 0.49 vs Markov 0.31 |
| AR(p) forecast | Ridge, random forest on lagged features (Part H) | AR = linear regression on lags; ridge controls collinear lags | 26 % lower RMSE than persistence |
| Significance with N′ | Rolling-origin CV with a 12-month gap | Prevents autocorrelation leaking into the test fold | used everywhere |

## 📁 Repository structure
```
├── data/co2_mm_mlo.txt                               Mauna Loa monthly CO₂ (NOAA GML)
├── data/co2_gr_mlo.txt                               Mauna Loa annual growth rate (NOAA GML)
├── data/RONI.ascii.txt                               Relative Oceanic Niño Index (NOAA CPC)
├── src/smias.py                                      reusable statistics functions
├── src/mlkit.py                                      ML counterparts, time-aware CV, probabilistic scores
├── src/plotstyle.py                                  shared figure style
├── scripts/01_timeseries_probability_distributions.py   Parts A–C
├── scripts/02_correlation_acf_ccf.py                    Parts D–E
├── scripts/03_markov_chains.py                          Part F
├── scripts/04_ar_models.py                              Part G
├── scripts/05_ml_forecast.py                            Part H
├── scripts/06_ml_counterparts.py                        Part I
├── MODEL_CARD.md                                     data, models, validation, limits
├── results/                                          output tables (CSV)
└── figures/                                          output figures (PNG)
```

## ▶️ How to run
```bash
pip install -r requirements.txt
python scripts/01_timeseries_probability_distributions.py
python scripts/02_correlation_acf_ccf.py
python scripts/03_markov_chains.py
python scripts/04_ar_models.py
python scripts/05_ml_forecast.py
python scripts/06_ml_counterparts.py
```

## ⚠️ Limitations
Both series are smoothed (12-month difference, 3-month running mean), so tests on monthly data overstate the information content. Volcanic eruptions (e.g., Pinatubo 1991) and emission changes are not modelled. Mauna Loa data from Dec 2022 to Jul 2023 come from the nearby Maunakea site.

## 👩‍💻 Author
**Cansu Yamanlar**, Statistical Methods in the Atmospheric Sciences (Advanced Statistics), Istanbul Technical University (Fall 2026)
[GitHub profile](https://github.com/cyamanlar)
