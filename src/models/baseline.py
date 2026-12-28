import pandas as pd

from src.models.forecasting_dataset import (
    build_forecasting_datasets,
    TARGET_COLUMN,
)


def seasonal_naive_forecast(
    company_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Predict quarterly revenue using revenue from
    the same quarter in the previous year.
    """

    df = company_df.copy()

    df = df.sort_values("period_end").reset_index(drop=True)

    df["actual_revenue"] = df[TARGET_COLUMN]

    df["predicted_revenue"] = df[TARGET_COLUMN].shift(4)

    df["model"] = "Seasonal Naive"

    return df


def main():
    datasets = build_forecasting_datasets()

    for ticker, company_df in datasets.items():

        results = seasonal_naive_forecast(company_df)

        valid_results = results.dropna(
            subset=["predicted_revenue"]
        )

        print("\n" + "=" * 55)
        print(f"{ticker} — Seasonal Naive Baseline")
        print("=" * 55)

        print(f"Actual observations: {len(results)}")
        print(f"Valid predictions: {len(valid_results)}")

        print("\nLatest predictions:")

        print(
            valid_results[
                [
                    "period_end",
                    "actual_revenue",
                    "predicted_revenue",
                ]
            ].tail(8).to_string(index=False)
        )


if __name__ == "__main__":
    main()
