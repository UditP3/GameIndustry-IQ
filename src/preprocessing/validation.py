import pandas as pd


REQUIRED_COLUMNS = {
    "company",
    "ticker",
    "metric",
    "value",
    "unit",
    "start",
    "end",
    "filed",
    "form",
    "fiscal_year",
    "fiscal_period",
}


def validate_raw_observations(df: pd.DataFrame) -> None:
    """Check that the raw financial observations have the expected structure."""

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("The financial observations dataset is empty.")

    if df["ticker"].isna().any():
        raise ValueError("Some observations have no ticker.")

    if df["metric"].isna().any():
        raise ValueError("Some observations have no metric.")

    if df["value"].isna().any():
        raise ValueError("Some observations have no value.")

    if not pd.api.types.is_numeric_dtype(df["value"]):
        raise TypeError("The value column must be numeric.")

    print("Raw observation validation passed.")


def validate_quarterly_data(df: pd.DataFrame) -> None:
    """Check the structure and uniqueness of quarterly financial data."""

    if df.empty:
        raise ValueError("No quarterly financial data was generated.")

    required = {"ticker", "period_end", "fiscal_year", "quarter"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Quarterly dataset is missing columns: {sorted(missing)}"
        )

    if not df["quarter"].isin(["Q1", "Q2", "Q3", "Q4"]).all():
        raise ValueError("Unexpected fiscal quarter value found.")

    duplicate_mask = df.duplicated(
        subset=["ticker", "period_end"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = df.loc[
            duplicate_mask, ["ticker", "period_end"]
        ]
        raise ValueError(
            "Duplicate company-quarter records found:\n"
            f"{duplicates.to_string(index=False)}"
        )

    print("Quarterly data validation passed.")


def validate_annual_data(df: pd.DataFrame) -> None:
    """Check the structure and uniqueness of annual financial data."""

    if df.empty:
        raise ValueError("No annual financial data was generated.")

    duplicate_mask = df.duplicated(
        subset=["ticker", "fiscal_year"],
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = df.loc[
            duplicate_mask, ["ticker", "fiscal_year"]
        ]
        raise ValueError(
            "Duplicate company-year records found:\n"
            f"{duplicates.to_string(index=False)}"
        )

    print("Annual data validation passed.")