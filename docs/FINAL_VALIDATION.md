# Final Validation Report

Validation run against the included project archive after rebuilding all derived datasets.

## Passed

- SEC raw observation cleaning and validation.
- Quarterly and annual financial preprocessing.
- Annual-derived EA FY2026 Q4 revenue: USD 2.120 billion, labelled `derived_from_annual`.
- Revenue coverage: EA 34/34; TTWO 35/35.
- Quarterly date continuity checks for forecasting inputs.
- Quarterly and annual feature engineering.
- Quarterly and annual financial stability feature generation.
- Model evaluation, interpretation and one-quarter-ahead prediction generation.
- Python bytecode compilation for application, pages, source and tests.
- Automated test suite: **7 passed**.

## Latest generated model results

| Company | Selected model | Holdout MAPE | Test observations |
|---|---|---:|---:|
| EA | Linear Regression | 5.70% | 7 |
| TTWO | Linear Regression | 8.79% | 7 |

## Forecast status at generation

- EA: latest actual 2026-06-30; forecast period 2026-09-30; status `historical_gap_requires_data_refresh`. This is stale and is not a current forward-looking forecast.
- TTWO: latest actual 2026-09-30; forecast period 2026-12-31; status `forward_looking`.

## Not verified in this environment

Streamlit is not installed in the packaging environment. `app.py` and the forecasting page passed Python syntax compilation, but interactive Streamlit rendering was not launched here. Install the listed requirements and run `streamlit run app.py` locally to verify the UI.

The holdout is small (seven test observations per company). Model selection uses the same holdout comparison and may therefore produce optimistic selected-model performance. See `MODEL_METHODOLOGY.md`.
