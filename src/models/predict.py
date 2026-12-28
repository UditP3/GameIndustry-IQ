
import pandas as pd

from src.models.forecasting_dataset import (
    build_forecasting_datasets,
    TARGET_COLUMN,
)
from src.models.train import (
    get_models,
    prepare_features,
    FEATURE_COLUMNS,
)
from config.settings import PROCESSED_DATA_DIR


def load_selected_models() -> dict[str, str]:
    """Select the lowest-MAPE model for each company from the latest evaluation."""
    metrics_path = PROCESSED_DATA_DIR / "model_comparison_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(
            "Model comparison metrics are missing. Run src.models.evaluate first."
        )

    metrics = pd.read_csv(metrics_path)
    required = {"ticker", "model", "MAPE"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Model metrics are missing columns: {sorted(missing)}")

    selected = {}
    for ticker in ("EA", "TTWO"):
        company_metrics = metrics[
            (metrics["ticker"] == ticker) & metrics["MAPE"].notna()
        ].sort_values("MAPE")
        if company_metrics.empty:
            raise ValueError(f"No valid model evaluation found for {ticker}.")
        selected[ticker] = str(company_metrics.iloc[0]["model"])

    return selected


def get_next_quarter_date(last_date):
    """Return the next calendar quarter-end date."""

    return last_date + pd.offsets.QuarterEnd(1)


def create_future_features(company_df):
    """Build features using only the latest available actual revenue."""

    revenues = company_df[TARGET_COLUMN].reset_index(drop=True)

    if len(revenues) < 4:
        raise ValueError(
            "At least four revenue observations are required."
        )

    last_date = company_df["period_end"].max()
    forecast_date = get_next_quarter_date(last_date)

    next_quarter = (
        (forecast_date.month - 4) % 12
    ) // 3 + 1

    future_features = pd.DataFrame([{
        "revenue_lag_1": revenues.iloc[-1],
        "revenue_lag_2": revenues.iloc[-2],
        "revenue_lag_4": revenues.iloc[-4],
        "revenue_rolling_mean_4": revenues.tail(4).mean(),
        "quarter_number": next_quarter,
    }])

    return future_features, forecast_date


def generate_forecast(ticker, company_df, selected_models=None):
    """Generate a one-quarter-ahead revenue estimate."""

    if selected_models is None:
        selected_models = load_selected_models()
    if ticker not in selected_models:
        raise ValueError(f"No selected model is available for {ticker}.")
    selected_model = selected_models[ticker]

    company_df = company_df.sort_values(
        "period_end"
    ).reset_index(drop=True)

    future_features, forecast_date = create_future_features(
        company_df
    )

    if selected_model == "Seasonal Naive":

        # Match the forecast quarter to the same calendar quarter one year earlier.
        comparable_period = forecast_date - pd.DateOffset(years=1)
        comparable_rows = company_df[
            company_df["period_end"] == comparable_period
        ]

        if comparable_rows.empty:
            raise ValueError(
                f"No prior-year comparable quarter ({comparable_period.date()}) "
                f"available for {ticker}; cannot produce a seasonal-naive forecast."
            )

        predicted_revenue = comparable_rows[TARGET_COLUMN].iloc[-1]

    else:

        models = get_models()

        model = models[selected_model]

        X_train, y_train = prepare_features(company_df)

        model.fit(X_train, y_train)

        predicted_revenue = model.predict(
            future_features[FEATURE_COLUMNS]
        )[0]

    latest_actual_date = company_df["period_end"].max()

    # Do not label an already elapsed forecast period as a current forecast.
    status = (
        "forward_looking"
        if forecast_date > pd.Timestamp.today().normalize()
        else "historical_gap_requires_data_refresh"
    )

    return {
        "ticker": ticker,
        "company": company_df["company"].iloc[-1],
        "selected_model": selected_model,
        "latest_actual_period": latest_actual_date,
        "forecast_period": forecast_date,
        "latest_actual_revenue": company_df[TARGET_COLUMN].iloc[-1],
        "predicted_revenue": float(predicted_revenue),
        "status": status,
        "available_observations": len(company_df),
    }


def main():
    datasets = build_forecasting_datasets()

    forecasts = []
    selected_models = load_selected_models()

    for ticker, company_df in datasets.items():

        forecast = generate_forecast(
            ticker,
            company_df,
            selected_models=selected_models,
        )

        forecasts.append(forecast)

        print("\n" + "=" * 60)
        print(f"{ticker} — REVENUE FORECAST")
        print("=" * 60)

        print(
            f"Selected model: {forecast['selected_model']}"
        )

        print(
            f"Latest actual period: "
            f"{forecast['latest_actual_period'].date()}"
        )

        print(
            f"Forecast period: "
            f"{forecast['forecast_period'].date()}"
        )

        print(
            f"Predicted revenue: "
            f"${forecast['predicted_revenue']:,.2f}"
        )

        print(f"Status: {forecast['status']}")

    forecasts_df = pd.DataFrame(forecasts)

    output_path = (
        PROCESSED_DATA_DIR / "revenue_forecasts.csv"
    )

    forecasts_df.to_csv(
        output_path,
        index=False,
    )

    print("\nForecasts saved:")
    print(output_path)


if __name__ == "__main__":
    main()
