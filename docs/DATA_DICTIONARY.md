# Data Dictionary

All monetary values are in USD unless a field explicitly states otherwise. Missing values are represented as missing/NaN, not zero.

## Core processed tables

### `quarterly_financials.csv`

One row per company and fiscal quarter.

| Column | Meaning |
|---|---|
| `ticker`, `company` | Company identifier and name |
| `period_start`, `period_end` | Start and end of the reporting period |
| `fiscal_year`, `quarter` | Fiscal year and fiscal quarter |
| `revenue` | Quarterly revenue |
| `operating_income`, `net_income` | Quarterly operating and net income |
| `operating_cash_flow` | Quarterly operating cash flow, where available |
| `goodwill_impairment` | Quarterly goodwill impairment, where available |
| `income_tax_expense_benefit` | Quarterly income tax expense (positive) or benefit (negative) |
| `*_source` | Whether the metric was directly reported or reconstructed |
| `revenue_xbrl_tag` | SEC XBRL concept selected for revenue |

Revenue source labels include `reported_quarter`, `derived_from_ytd` and `derived_from_annual`.

### `annual_financials.csv`

One row per company and fiscal year, containing annual flow metrics and the revenue XBRL tag selected for the annual period.

### `balance_sheet.csv`

One row per company and reporting date. Contains point-in-time cash, current assets/liabilities, total assets/liabilities and long-term debt where available.

### `quarterly_features.csv` and `annual_features.csv`

Financial statement data augmented with growth and profitability indicators:
- `revenue_growth_qoq`
- `revenue_growth_yoy`
- `operating_profit_margin`
- `net_profit_margin`
- `operating_cash_flow_margin`
- `pre_impairment_operating_income` (reported operating income plus goodwill impairment)
- `pre_impairment_operating_margin` (adjusted operating margin excluding goodwill impairment)
- `derived_pretax_income`
- `pretax_profit_margin`

Margin and growth fields are percentages. `pre_impairment_*` fields remain missing when impairment data is unavailable.

### `financial_stability_features.csv` and `annual_stability_features.csv`

Liquidity and leverage indicators:
- `current_ratio`
- `cash_ratio`
- `working_capital` (USD)
- `liabilities_to_assets` (ratio, not percentage)

### Forecasting outputs

| File | Contents |
|---|---|
| `model_test_predictions.csv` | Actual and holdout-predicted revenue by model and quarter |
| `model_comparison_metrics.csv` | MAE, RMSE and MAPE for each company/model |
| `model_interpretation.csv` | Linear coefficients and Random Forest feature importances |
| `revenue_forecasts.csv` | Latest actual period, selected model, one-quarter-ahead estimate and status |

`historical_gap_requires_data_refresh` means the forecast period has already elapsed relative to the system date. It is stale and must not be presented as a current forward-looking forecast.
