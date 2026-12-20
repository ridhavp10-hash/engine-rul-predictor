# engine-rul-predictor
# Jet Engine Remaining Useful Life (RUL) Predictor

Predicts how many flight cycles a jet engine has left before failure, with an uncertainty range and a service recommendation.

**Live app:** https://engine-rul-ridha.streamlit.app

## Problem
Servicing an engine too early wastes life. Servicing too late means failure. This project predicts remaining useful life (RUL) from sensor data and tests when an engine should be pulled for maintenance.

## Data
NASA C-MAPSS turbofan degradation dataset, subset FD001 (simulated data): 100 training engines run to failure, 100 test engines cut off before failure, 21 sensors and 3 operating settings. Engines last 128 to 362 cycles (average 206).
Source: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

## Method
1. **SQL:** loaded the data into SQLite and queried engine life, life distribution and sensor behaviour near failure.
2. **EDA:** 7 columns never change and were dropped (`setting3, s1, s5, s10, s16, s18, s19`). Sensors such as s11, s4 and s15 rise as the engine wears, and s12, s7, s20 and s21 fall. Sensors stay flat early in life, so RUL is capped at 125.
3. **Features:** rolling mean and standard deviation of 14 informative sensors.
4. **Validation:** 5-fold GroupKFold split by engine, so no engine appears in both training and validation.
5. **Model:** XGBoost regression, plus quantile models for an 80% prediction interval.
6. **Decision analysis:** compared "service when predicted RUL is at or below X" policies using out-of-fold predictions.

## Results
| Check | Result |
|---|---|
| Baseline Random Forest, raw sensors (CV RMSE) | 18.51 |
| XGBoost, 5-cycle rolling mean and std (CV RMSE) | 18.15 |
| Longer windows (10 and 15 cycles) | 18.84 (worse) |
| Final test RMSE | 17.8 cycles |
| Final NASA score | 918 |
| 80% interval coverage on test engines | 79% |
| Average interval width | 40.6 cycles |

- Rolling features gave only a small gain (about 2%). Shorter windows worked better, because long windows react too slowly to wear.
- The model sometimes predicts too much life left, which is the dangerous direction. The intervals show this uncertainty.

## Maintenance cost analysis
Assumed costs: planned service = 1, failure = 10, each unused cycle wasted = 0.01.
- Best rule: service when predicted RUL is 9 or below, with 0 failures in 100 engines.
- Failures rise sharply below that: 1 at thresholds 7 to 8, 7 at 6, 14 at 5, and 81 at 0 (run to failure).
- Run-to-failure costs 10 per engine versus about 1.1 for the best rule, under these assumed costs.
- The app defaults to a threshold of 15, which adds a small cost but gives a safety margin.
- Stress test: if failures cost only 1.5x to 2x a service and wasted life is expensive, run-to-failure becomes the cheapest policy. Predictive maintenance pays off only when failure is much more costly than early service.

## Limitations
- The data is simulated and smooth. Real engines are noisier.
- The cost numbers are assumptions, not real prices.
- Only FD001 (one operating condition, one fault mode) was used. FD002 to FD004 are not covered.
- The test set has only 100 engines, so small RMSE differences are noise.
- Deep-learning methods (LSTM, CNN) were not tried and may reach lower error.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: Streamlit app
- `rul_models.joblib`: trained point and interval models
- `app_data.csv`: test engine data with rolling features
- `requirements.txt`: library versions

## Reference
Saxena, Goebel, Simon and Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08.

**Author:** Fathima Ridha VP, [LinkedIn](https://linkedin.com/in/ridhavp10)
