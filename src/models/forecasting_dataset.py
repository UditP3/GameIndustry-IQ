from pathlib import Path

import pandas as pd

from config.settings import PROCESSED_DATA_DIR


TARGET_COLUMN = "revenue"


def load_quarterly_data() -> pd.DataFrame:
    """Load quarterly financial features."""

    file_path = PROCESSED_DATA_DIR / "quarterly_features.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Quarterly dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path, parse_dates=["period_end"])

    required_columns = [
        "company",
        "ticker",
        "period_end",
        TARGET_COLUMN,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


def prepare_company_data(
    df: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """Prepare chronological quarterly revenue data for one company."""

    company_df = df[df["ticker"] == ticker].copy()

    if company_df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    company_df = company_df.sort_values("period_end")

    if company_df["period_end"].duplicated().any():
        raise ValueError(f"Duplicate quarterly dates found for {ticker}.")

    expected_dates = pd.date_range(
        start=company_df["period_end"].min(),
        end=company_df["period_end"].max(),
        freq="QE-MAR",
    )
    actual_dates = pd.DatetimeIndex(company_df["period_end"])
    missing_dates = expected_dates.difference(actual_dates)
    if len(missing_dates):
        missing_text = ", ".join(date.strftime("%Y-%m-%d") for date in missing_dates)
        raise ValueError(
            f"Missing quarterly periods for {ticker}: {missing_text}. "
            "Lag features require consecutive quarters."
        )

    if company_df[TARGET_COLUMN].isna().any():
        missing_periods = company_df.loc[
            company_df[TARGET_COLUMN].isna(), "period_end"
        ].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"Missing revenue values for {ticker}: {missing_periods}. "
            "Resolve the source data before forecasting."
        )

    company_df = company_df[
        ["company", "ticker", "period_end", TARGET_COLUMN]
    ].copy()

    company_df[TARGET_COLUMN] = pd.to_numeric(
        company_df[TARGET_COLUMN],
        errors="coerce",
    )

    company_df = company_df.drop_duplicates(
        subset=["period_end"],
        keep="last",
    )

    company_df = company_df.reset_index(drop=True)

    company_df["quarter_number"] = (
        (company_df["period_end"].dt.month - 4) % 12
    ) // 3 + 1

    company_df["fiscal_year"] = (
        company_df["period_end"].dt.year
        + (company_df["period_end"].dt.month > 3).astype(int)
    )

    company_df["revenue_lag_1"] = (
        company_df[TARGET_COLUMN].shift(1)
    )

    company_df["revenue_lag_2"] = (
        company_df[TARGET_COLUMN].shift(2)
    )

    company_df["revenue_lag_4"] = (
        company_df[TARGET_COLUMN].shift(4)
    )

    company_df["revenue_rolling_mean_4"] = (
        company_df[TARGET_COLUMN]
        .shift(1)
        .rolling(window=4)
        .mean()
    )

    company_df["revenue_growth_yoy"] = (
        company_df[TARGET_COLUMN].pct_change(
            periods=4,
            fill_method=None,
        )
    )

    return company_df


def build_forecasting_datasets() -> dict[str, pd.DataFrame]:
    """Build separate forecasting datasets for EA and TTWO."""

    quarterly_df = load_quarterly_data()

    datasets = {}

    for ticker in ["EA", "TTWO"]:
        company_df = prepare_company_data(
            quarterly_df,
            ticker,
        )

        datasets[ticker] = company_df

    return datasets


if __name__ == "__main__":
    datasets = build_forecasting_datasets()

    for ticker, company_df in datasets.items():
        print(f"\n{'=' * 50}")
        print(f"{ticker} — Revenue Forecasting Dataset")
        print(f"{'=' * 50}")

        print(f"Total observations: {len(company_df)}")
        print(f"Date range: {company_df['period_end'].min().date()} "
              f"to {company_df['period_end'].max().date()}")

        print("\nDataset preview:")
        print(company_df.tail(8).to_string(index=False))

        print("\nMissing values:")
        print(company_df.isnull().sum())


        print("\nQuarterly date gaps:")

        expected_dates = pd.date_range(
            start=company_df["period_end"].min(),
            end=company_df["period_end"].max(),
            freq="QE",
        )

        actual_dates = pd.DatetimeIndex(
            company_df["period_end"]
        )

        missing_dates = expected_dates.difference(actual_dates)

        if len(missing_dates) == 0:
            print("No missing quarters.")
        else:
            for date in missing_dates:
                print(f"Missing: {date.date()}")
