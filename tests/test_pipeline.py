import pandas as pd
import pytest

from src.preprocessing.cleaning import derive_missing_q4_revenue
from src.analysis.feature_engineering import calculate_quarterly_features
from src.analysis.annual_stability import calculate_annual_stability
from src.models.forecasting_dataset import prepare_company_data
from src.models.predict import create_future_features, load_selected_models


def test_annual_q4_revenue_is_derived_and_labelled():
    quarterly = pd.DataFrame([
        {"ticker": "EA", "fiscal_year": 2026, "quarter": "Q1",
         "period_end": "2025-06-30", "revenue": 1_671_000_000,
         "revenue_source": "reported_quarter", "revenue_xbrl_tag": "new_tag"},
        {"ticker": "EA", "fiscal_year": 2026, "quarter": "Q2",
         "period_end": "2025-09-30", "revenue": 1_839_000_000,
         "revenue_source": "reported_quarter", "revenue_xbrl_tag": "new_tag"},
        {"ticker": "EA", "fiscal_year": 2026, "quarter": "Q3",
         "period_end": "2025-12-31", "revenue": 1_901_000_000,
         "revenue_source": "reported_quarter", "revenue_xbrl_tag": "new_tag"},
        {"ticker": "EA", "fiscal_year": 2026, "quarter": "Q4",
         "period_end": "2026-03-31", "revenue": float("nan"),
         "revenue_source": float("nan"), "revenue_xbrl_tag": float("nan")},
    ])
    annual = pd.DataFrame([{
        "ticker": "EA", "fiscal_year": 2026,
        "period_end": "2026-03-31", "revenue": 7_531_000_000,
        "revenue_xbrl_tag": "Revenues",
    }])

    result = derive_missing_q4_revenue(quarterly, annual)
    q4 = result[result["quarter"] == "Q4"].iloc[0]

    assert q4["revenue"] == 2_120_000_000
    assert q4["revenue_source"] == "derived_from_annual"
    assert q4["revenue_xbrl_tag"] == "Revenues"


def test_annual_q4_derivation_does_not_overwrite_existing_value():
    quarterly = pd.DataFrame([
        {"ticker": "EA", "fiscal_year": 2026, "quarter": q,
         "period_end": d, "revenue": v, "revenue_source": src,
         "revenue_xbrl_tag": "tag"}
        for q, d, v, src in [
            ("Q1", "2025-06-30", 1_671_000_000, "reported_quarter"),
            ("Q2", "2025-09-30", 1_839_000_000, "reported_quarter"),
            ("Q3", "2025-12-31", 1_901_000_000, "reported_quarter"),
            ("Q4", "2026-03-31", 2_100_000_000, "reported_quarter"),
        ]
    ])
    annual = pd.DataFrame([{
        "ticker": "EA", "fiscal_year": 2026,
        "period_end": "2026-03-31", "revenue": 7_531_000_000,
        "revenue_xbrl_tag": "Revenues",
    }])

    result = derive_missing_q4_revenue(quarterly, annual)
    q4 = result[result["quarter"] == "Q4"].iloc[0]
    assert q4["revenue"] == 2_100_000_000
    assert q4["revenue_source"] == "reported_quarter"


def test_quarterly_growth_preserves_missing_values():
    data = pd.DataFrame({
        "ticker": ["EA"] * 5,
        "period_end": pd.to_datetime([
            "2025-03-31", "2025-06-30", "2025-09-30",
            "2025-12-31", "2026-03-31"
        ]),
        "revenue": [100.0, 110.0, None, 120.0, 130.0],
        "operating_income": [10.0] * 5,
        "net_income": [5.0] * 5,
        "operating_cash_flow": [None] * 5,
        "goodwill_impairment": [None] * 5,
        "income_tax_expense_benefit": [0.0] * 5,
    })
    result = calculate_quarterly_features(data)
    assert pd.isna(result.loc[2, "revenue_growth_qoq"])
    assert pd.isna(result.loc[2, "operating_cash_flow_margin"])
    assert pd.isna(result.loc[2, "pre_impairment_operating_income"])


def test_forecasting_dataset_rejects_missing_quarters():
    data = pd.DataFrame({
        "company": ["EA", "EA"],
        "ticker": ["EA", "EA"],
        "period_end": pd.to_datetime(["2025-03-31", "2025-09-30"]),
        "revenue": [100.0, 120.0],
    })
    with pytest.raises(ValueError, match="Missing quarterly periods"):
        prepare_company_data(data, "EA")


def test_forecast_features_use_latest_actuals():
    data = pd.DataFrame({
        "company": ["TTWO"] * 5,
        "ticker": ["TTWO"] * 5,
        "period_end": pd.to_datetime([
            "2025-06-30", "2025-09-30", "2025-12-31",
            "2026-03-31", "2026-06-30"
        ]),
        "revenue": [100.0, 110.0, 120.0, 130.0, 140.0],
    })
    prepared = prepare_company_data(data, "TTWO")
    features, forecast_date = create_future_features(prepared)
    assert forecast_date == pd.Timestamp("2026-09-30")
    assert features.loc[0, "revenue_lag_1"] == 140.0
    assert features.loc[0, "revenue_lag_4"] == 110.0


def test_selected_models_follow_latest_holdout_metrics():
    selected = load_selected_models()
    assert selected == {"EA": "Linear Regression", "TTWO": "Linear Regression"}



def test_included_processed_dataset_has_complete_revenue_and_ea_q4():
    from config.settings import PROCESSED_DATA_DIR

    quarterly = pd.read_csv(PROCESSED_DATA_DIR / "quarterly_financials.csv")
    assert quarterly.groupby("ticker")["revenue"].apply(
        lambda values: values.notna().all()
    ).to_dict() == {"EA": True, "TTWO": True}

    ea_q4 = quarterly[
        (quarterly["ticker"] == "EA")
        & (quarterly["period_end"] == "2026-03-31")
    ].iloc[0]
    assert ea_q4["revenue"] == 2_120_000_000
    assert ea_q4["revenue_source"] == "derived_from_annual"
