
import numpy as np
import pandas as pd

from src.models.forecasting_dataset import (
    build_forecasting_datasets,
)
from src.models.baseline import seasonal_naive_forecast
from src.models.train import train_company_models
from config.settings import PROCESSED_DATA_DIR


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
):
    """Split data chronologically without shuffling."""

    df = df.sort_values("period_end").reset_index(drop=True)

    split_index = int(len(df) * train_ratio)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    return train_df, test_df


def calculate_metrics(actual, predicted) -> dict:
    """Calculate regression evaluation metrics."""

    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)

    mae = np.mean(
        np.abs(actual_values - predicted_values)
    )

    rmse = np.sqrt(
        np.mean((actual_values - predicted_values) ** 2)
    )

    mape = np.mean(
        np.abs(
            (actual_values - predicted_values) / actual_values
        )
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
    }


def main():
    datasets = build_forecasting_datasets()

    all_predictions = []
    all_metrics = []

    for ticker, company_df in datasets.items():

        train_df, test_df = chronological_split(company_df)

        # Train the two ML models.
        trained_models = train_company_models(
            company_df,
            ticker,
        )

        # Generate Seasonal Naive predictions.
        baseline_results = seasonal_naive_forecast(company_df)

        baseline_test = baseline_results[
            baseline_results["period_end"].isin(
                test_df["period_end"]
            )
        ].dropna(subset=["predicted_revenue"])

        company_predictions = []

        company_predictions.append(
            baseline_test[
                [
                    "period_end",
                    "actual_revenue",
                    "predicted_revenue",
                ]
            ].assign(
                ticker=ticker,
                model="Seasonal Naive",
            )
        )

        # Collect predictions from both ML models.
        for model_name, model_data in trained_models.items():

            results = model_data["results"].copy()

            results["ticker"] = ticker
            results["model"] = model_name

            company_predictions.append(results)

        # Combine all predictions for this company.
        company_results = pd.concat(
            company_predictions,
            ignore_index=True,
        )

        company_results["absolute_error"] = (
            company_results["actual_revenue"]
            - company_results["predicted_revenue"]
        ).abs()

        company_results["absolute_percentage_error"] = (
            company_results["absolute_error"]
            / company_results["actual_revenue"].abs()
        ) * 100

        all_predictions.append(company_results)

        # Calculate metrics separately for each model.
        for model_name, model_results in company_results.groupby("model"):

            metrics = calculate_metrics(
                model_results["actual_revenue"],
                model_results["predicted_revenue"],
            )

            all_metrics.append({
                "ticker": ticker,
                "model": model_name,
                "test_observations": len(model_results),
                **metrics,
            })

    # Combine results across companies.
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics_df = pd.DataFrame(all_metrics)

    # Save results.
    predictions_path = (
        PROCESSED_DATA_DIR / "model_test_predictions.csv"
    )

    metrics_path = (
        PROCESSED_DATA_DIR / "model_comparison_metrics.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    # Display final comparison.
    for ticker in datasets:

        company_metrics = metrics_df[
            metrics_df["ticker"] == ticker
        ].sort_values("MAPE")

        print("\n" + "=" * 65)
        print(f"{ticker} — FINAL MODEL COMPARISON")
        print("=" * 65)

        print(
            company_metrics.to_string(
                index=False,
                formatters={
                    "MAE": lambda x: f"${x:,.2f}",
                    "RMSE": lambda x: f"${x:,.2f}",
                    "MAPE": lambda x: f"{x:.2f}%",
                },
            )
        )

    print("\nResults saved successfully:")
    print(predictions_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
