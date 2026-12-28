# GameIndustry IQ — Revenue Forecasting Methodology

## 1. Objective

Estimate the next quarter's revenue for Electronic Arts (EA) and Take-Two Interactive (TTWO) using historical quarterly revenue. This is an experimental academic forecasting exercise, not a production financial forecasting system.

## 2. Data source and coverage

Financial observations are collected from the SEC EDGAR Company Facts API.

- Electronic Arts (EA), CIK 0000712515
- Take-Two Interactive (TTWO), CIK 0000946581

The included processed quarterly dataset spans March 2018 to June 2026 for EA and March 2018 to September 2026 for TTWO. The SEC source and filing availability can change over time.

### Revenue concept handling

Revenue concepts are extracted independently and reconstructed separately. This is important because cumulative values from different XBRL concepts must never be subtracted from one another.

When overlapping concepts report the same period, the configured tag priority is applied during consolidation. The chosen XBRL tag is retained in `revenue_xbrl_tag`.

If a fiscal Q4 is missing, preprocessing can derive it from a matching annual revenue total only when Q1, Q2 and Q3 are all present and the annual period end matches the Q4 period end:

`Q4 revenue = annual revenue − Q1 revenue − Q2 revenue − Q3 revenue`

The derived row is labelled `derived_from_annual`. It is not a directly reported standalone quarterly observation.

For EA FY2026, the annual total is USD 7.531 billion and the first three quarters sum to USD 5.411 billion, giving a derived Q4 of USD 2.120 billion. The same Q1–Q3 values reconcile to the cumulative filing value available for that period.

## 3. Profitability adjustment

The dashboard compares reported operating margin with an analytical
adjusted operating margin where goodwill impairment data is available:

`Adjusted operating income = reported operating income + goodwill impairment`

`Adjusted operating margin = adjusted operating income / revenue × 100`

The chart labels this series as **Adjusted (excluding goodwill impairment)**.
It is not an official company-reported metric and does not remove other
possible one-off costs. In the currently included processed dataset, usable
goodwill impairment observations are available for TTWO but not EA. This
reflects current data coverage and should not be interpreted as evidence that
EA has never recorded impairment expenses. Missing impairment values remain
missing; they are not treated as zero.

## 4. Features

The forecasting models use:

- Revenue lag 1
- Revenue lag 2
- Revenue lag 4
- Four-quarter rolling mean, shifted to exclude the target quarter
- Fiscal quarter number

Year-over-year revenue growth is calculated for analysis but excluded from model inputs because it includes the current quarter's actual revenue and would leak target information.

The dataset checks that quarterly periods are consecutive before calculating lag features. Missing revenue is not silently imputed in the target series.

## 5. Models

### Seasonal Naive

Uses revenue from the same calendar quarter in the previous year. The forecast implementation matches the forecast date to the exact prior-year comparable period.

### Linear Regression

A scikit-learn pipeline with median imputation for feature columns and a Linear Regression estimator.

### Random Forest

A Random Forest Regressor with 200 trees, maximum depth 3, minimum leaf size 2 and fixed random state 42.

## 6. Evaluation design

Each company is evaluated independently.

- Data is sorted chronologically.
- The first 80% of observations form the training set.
- The final 20% form the test set.
- No random shuffling is used.
- Metrics are MAE, RMSE and MAPE.

The test feature rows use actual previously reported revenue values to construct lag features, including actual earlier observations from the test period. The model itself is fit once on the training partition and is not retrained after each test observation. This is a fixed-model, sequential one-quarter-ahead evaluation with actual lag inputs. It is not recursive multi-quarter forecasting and not rolling-origin retraining.

The current test set contains seven observations for each company. That is a small sample, so performance metrics should be treated as preliminary.

## 7. Latest regenerated holdout results

The following metrics were regenerated after restoring EA FY2026 Q4 revenue and rebuilding the feature datasets.

| Company | Model | Test observations | MAE (USD M) | RMSE (USD M) | MAPE |
|---|---|---:|---:|---:|---:|
| EA | Linear Regression | 7 | 108.92 | 126.11 | 5.70% |
| EA | Random Forest | 7 | 113.39 | 130.35 | 5.93% |
| EA | Seasonal Naive | 7 | 133.29 | 169.95 | 6.80% |
| TTWO | Linear Regression | 7 | 141.27 | 171.70 | 8.79% |
| TTWO | Seasonal Naive | 7 | 216.11 | 250.71 | 13.22% |
| TTWO | Random Forest | 7 | 273.95 | 288.18 | 16.76% |

The forecast script selects the model with the lowest MAPE in the latest evaluation output for each company. Because the same small holdout is used both to compare models and select the lowest-error model, the selected model's reported holdout performance may be optimistic. A separate validation set or nested/rolling-origin evaluation would provide a stronger selection procedure.

## 8. Forecast status

The forecast is one quarter ahead of the latest available actual quarter. If the forecast period is not later than the system date, its status is `historical_gap_requires_data_refresh`. The dashboard warns that such an output is stale and must not be represented as a current forward-looking forecast.

At the time these outputs were regenerated:
- EA latest actual period: 2026-06-30; forecast period: 2026-09-30. This forecast period has elapsed and the result is stale.
- TTWO latest actual period: 2026-09-30; forecast period: 2026-12-31. This forecast period is still ahead of the system date of 2026-12-28.

Forecasts are model estimates, not company guidance.

## 9. Interpretation

Linear Regression coefficients describe the fitted relationship between each feature and the target, conditional on the other included features. Random Forest feature importance describes the contribution of features to tree splits. Neither establishes causality.

## 10. Limitations

- Only two companies are included.
- The quarterly sample is small.
- The holdout has seven observations per company.
- Models use historical revenue and fiscal quarter only.
- Game release schedules, acquisitions, platform economics, market conditions and macroeconomic indicators are not modelled.
- Actual lag values from prior test quarters are used for subsequent test predictions.
- XBRL concepts and filing practices can change; revenue concept priority and derived observations require periodic review.
- Missing operating cash flow and impairment observations remain missing.
- Historical performance does not guarantee future accuracy.

## 11. Future improvements

- Add more gaming companies with consistent reporting history.
- Evaluate rolling-origin retraining and longer holdout periods.
- Add game release calendars and relevant industry indicators.
- Add prediction intervals and forecast uncertainty analysis.
- Validate concept continuity and accounting comparability over time.
