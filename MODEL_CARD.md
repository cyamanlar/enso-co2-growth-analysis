# Model card: ENSO → CO₂ growth and El Niño probability models

## Purpose
Teaching and research models that put each classical method of the course next to its machine-learning counterpart. They are **not** operational forecasts.

## Tasks
| Task | Target | Predictors | Horizon |
|---|---|---|---|
| H. Regression | Detrended CO₂ growth-rate anomaly G′ | RONI lags 0–12, G′ now | 6 months |
| I3. Classification | El Niño state S = 1 if RONI ≥ 0.5 | RONI lags 0–12, G′ lags 0/6/12, month (sin, cos) | 3 months |

## Data
NOAA GML Mauna Loa CO₂ (monthly) and NOAA CPC RONI, Jan 1960 – Dec 2025. See [data/README.md](data/README.md).

## Models and why they were chosen
- **Baselines:** climatology, persistence, AR / first-order Markov chain. Every ML model must beat them.
- **Ridge / logistic regression:** linear in lagged predictors, so coefficients are interpretable; L2 penalty handles the strongly correlated lags.
- **Random forest / histogram gradient boosting:** capture nonlinearity and interactions. Used as a test: if they do not beat the linear model, the relationship is linear.
- **Gaussian mixture, kernel density, mutual information:** non-parametric checks of the distribution and dependence assumptions.

## Validation
Rolling-origin cross-validation (5 folds × 60 months) with a 12-month gap between training and test data. No shuffling. Scalers are fitted inside each training fold (pipeline). This mirrors the effective-sample-size correction of classical tests.

## Metrics
RMSE and skill vs persistence/climatology (regression); Brier score, Brier skill score vs climatology, ROC AUC and reliability diagrams (classification); held-out log-likelihood (density).

## Results (test folds, 300 months)
| Model | BSS | AUC |
|---|---|---|
| Climatology | 0.02 | 0.54 |
| Markov chain | 0.31 | 0.80 |
| Logistic regression | 0.50 | 0.93 |
| Gradient boosting | 0.49 | 0.93 |

## Limitations
- RONI is a 3-month running mean, so neighbouring months share information; part of the skill at short horizons is smoothing.
- Few independent El Niño events (19 episodes), so results have wide uncertainty.
- Non-stationarity: emission growth and volcanic eruptions are not modelled.
- Permutation importance with correlated lags spreads importance across neighbouring lags.

## Reproduce
```bash
pip install -r requirements.txt
python scripts/05_ml_forecast.py
python scripts/06_ml_counterparts.py
```
