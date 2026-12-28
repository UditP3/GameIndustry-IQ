# GameIndustry IQ

**AI-powered financial intelligence for the global gaming industry**

GameIndustry IQ analyses the financial performance, profitability and financial stability of publicly listed gaming companies. Its current implementation focuses on quarterly revenue forecasting for Electronic Arts (EA) and Take-Two Interactive (TTWO).

**Status:** Publicly deployed

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge&logo=streamlit)](https://gameindustry-iq.streamlit.app)

## Dashboard preview

The main dashboard provides a snapshot of the latest reported financial performance of Electronic Arts (EA) and Take-Two Interactive (TTWO), including revenue, operating profit margin and net profit margin.

<p align="center">
  <img src="docs/images/dashboard-overview.webp" alt="GameIndustry IQ financial overview dashboard" width="100%">
</p>

## Screenshots

### Revenue forecasting

Compare Linear Regression, Random Forest and Seasonal Naive models using a chronological holdout, with MAE, RMSE and MAPE metrics.

<p align="center">
  <img src="docs/images/revenue-forecasting.webp" alt="Revenue forecasting model performance dashboard" width="100%">
</p>

### Profitability analysis

Explore reported operating margins alongside the goodwill-impairment-adjusted view available for TTWO. The adjusted metric is an analytical view, not an official company-reported measure.

<p align="center">
  <img src="docs/images/profitability-analysis.webp" alt="Reported and adjusted operating profitability dashboard" width="100%">
</p>

### Financial stability

Review liquidity ratios and liabilities-to-assets trends for EA and TTWO.

<p align="center">
  <img src="docs/images/financial-stability.webp" alt="Financial stability dashboard showing liquidity and liabilities-to-assets ratios" width="100%">
</p>

## Research question

How do changes in the gaming industry's economic and technological environment influence the financial performance and stability of major gaming companies?

The current MVP addresses a focused part of this question through public financial statements and historical quarterly revenue. It does not claim to model the full effect of game launches, platform economics, consumer behaviour or macroeconomic variables.

## Current capabilities

- SEC EDGAR Company Facts data collection for EA and TTWO.
- XBRL-aware preprocessing that preserves revenue concept provenance.
- Standalone-quarter reconstruction from cumulative year-to-date observations.
- Annual-to-quarter Q4 derivation when Q1–Q3 and a matching annual revenue total are available.
- Quarterly and annual profitability indicators.
- Quarterly and annual liquidity and balance-sheet stability indicators.
- Exploratory analysis in Jupyter notebooks.
- Quarterly revenue forecasting with Seasonal Naive, Linear Regression and Random Forest models.
- Chronological holdout evaluation using MAE, RMSE and MAPE.
- Model interpretation using linear coefficients and Random Forest feature importance.
- Streamlit dashboards for financial analysis and revenue forecasting.
- CSV outputs for downstream analysis.

## Companies and data

| Company | Ticker | SEC CIK |
|---|---|---|
| Electronic Arts | EA | 0000712515 |
| Take-Two Interactive | TTWO | 0000946581 |

**Primary source:** SEC EDGAR Company Facts API (`https://data.sec.gov/api/xbrl/companyfacts`).

The included processed data spans quarterly reporting dates from March 2018 through June 2026 for EA and September 2026 for TTWO. Coverage can change when the SEC source is refreshed. Fiscal years are classified from reporting dates; both companies use a March 31 fiscal year-end in this dataset.

Some metrics have incomplete coverage. In particular, operating cash flow is missing for a portion of quarters, and goodwill impairment is not available in many observations. Missing values are preserved rather than replaced with zero.

### Revenue source handling

The preprocessing pipeline:
1. Keeps different XBRL revenue concepts separate during reconstruction.
2. Reconstructs standalone quarters from cumulative filings only within the same XBRL concept.
3. Prioritises the configured revenue concepts when overlapping quarterly observations are consolidated.
4. Derives a missing Q4 as annual revenue less Q1, Q2 and Q3 only when all three quarters and a matching annual period are available.
5. Labels the derived Q4 value `derived_from_annual`; it is not represented as a directly reported quarterly value.

## Technology

- Python
- Pandas and NumPy
- Scikit-learn
- Plotly
- Streamlit
- Requests and python-dotenv
- Jupyter Notebook
- SEC EDGAR Company Facts API

## Project structure

```text
GameIndustry-IQ/
├── app.py
├── pages/
│   └── 2_Revenue_Forecasting.py
├── config/
│   ├── companies.py
│   └── settings.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── docs/
│   └── MODEL_METHODOLOGY.md
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── analysis/
│   ├── data_collection/
│   ├── models/
│   ├── preprocessing/
│   └── visualization/
├── tests/
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 or newer is recommended.

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure SEC contact information

Copy `.env.example` to `.env` and set a valid contact email for the SEC User-Agent:

```text
SEC_EMAIL=your_email@example.com
```

Do not commit `.env` or credentials.

## Rebuild the data and model outputs

Run these commands from the repository root, in this order:

```powershell
python -m src.data_collection.collect_financials
python -m src.preprocessing.cleaning
python -m src.preprocessing.audit_processed_data
python -m src.analysis.feature_engineering
python -m src.analysis.financial_stability
python -m src.analysis.annual_stability
python -m src.models.forecasting_dataset
python -m src.models.evaluate
python -m src.models.interpret
python -m src.models.predict
```

The collector uses cached SEC Company Facts JSON when available. To refresh source data, remove the relevant cached company JSON file before running collection; do this only when you intend to fetch a fresh SEC response.

## Run the dashboards

```powershell
streamlit run app.py
```

The Revenue Forecasting page is available from the Streamlit sidebar.

## Run tests

```powershell
pytest -q
```

## Latest included holdout results

The included model evaluation was regenerated using the corrected revenue dataset. The chronological holdout contains seven observations per company.

| Company | Lowest-MAPE model | Test MAPE |
|---|---|---:|
| EA | Linear Regression | 5.70% |
| TTWO | Linear Regression | 8.79% |

These results describe one fixed chronological holdout, not guaranteed future performance. The training set is the first 80% of each company's series. Test predictions are one-quarter-ahead predictions using actual previously reported quarters to construct lag features; the model is not retrained after every test observation. The small test sample limits confidence in the metrics.

The forecast script selects the lowest-MAPE model from the latest `model_comparison_metrics.csv`. A forecast for a period that has already elapsed is explicitly labelled stale and must not be presented as a current forward-looking estimate.

## Limitations

- Only two companies are included.
- The revenue history is relatively short for machine learning.
- Holdout samples contain only seven quarters per company.
- Models use historical revenue features and fiscal quarter, not game-release calendars, platform sales, macroeconomic indicators or consumer demand.
- The test procedure uses actual prior-quarter values for lag features and is not a recursive multi-quarter simulation.
- XBRL concepts and filing practices can change; concept priority and derived observations require periodic review.
- Some balance-sheet and cash-flow metrics have incomplete coverage.
- Model feature importance and regression coefficients are descriptive, not causal.
- Forecasts are experimental estimates, not company guidance or investment recommendations.

## Intended use

This project is an academic and portfolio project demonstrating data collection, financial data engineering, exploratory analysis, feature engineering, model evaluation, interpretation and dashboard development. It is not a production financial system.
