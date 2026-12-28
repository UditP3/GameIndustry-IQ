import pandas as pd

from config.settings import (
    PROCESSED_DATA_DIR,
)


def calculate_annual_stability():
    """Generate annual financial stability indicators."""

    input_path = PROCESSED_DATA_DIR / "balance_sheet.csv"

    output_path = (
        PROCESSED_DATA_DIR / "annual_stability_features.csv"
    )

    print("Loading balance-sheet data...")

    balance_sheet = pd.read_csv(
        input_path,
        parse_dates=["period_end"],
    )

    # Select fiscal year-end balance sheets (March 31).
    annual = balance_sheet[
        (balance_sheet["period_end"].dt.month == 3)
        & (balance_sheet["period_end"].dt.day == 31)
    ].copy()

    if annual.empty:
        raise ValueError(
            "No March 31 fiscal year-end observations found."
        )

    # Fiscal year is named after the year in which it ends.
    annual["fiscal_year"] = annual["period_end"].dt.year

    # Calculate financial stability indicators.
    annual["current_ratio"] = (
        annual["current_assets"]
        / annual["current_liabilities"].where(
            annual["current_liabilities"] > 0
        )
    )

    annual["cash_ratio"] = (
        annual["cash_and_equivalents"]
        / annual["current_liabilities"].where(
            annual["current_liabilities"] > 0
        )
    )

    annual["working_capital"] = (
        annual["current_assets"]
        - annual["current_liabilities"]
    )

    annual["liabilities_to_assets"] = (
        annual["total_liabilities"]
        / annual["total_assets"].where(annual["total_assets"] > 0)
    )

    # Replace infinite results caused by zero denominators.
    annual = annual.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    # Keep relevant columns.
    output_columns = [
        "company",
        "ticker",
        "fiscal_year",
        "period_end",
        "current_ratio",
        "cash_ratio",
        "working_capital",
        "liabilities_to_assets",
    ]

    annual = annual[output_columns].sort_values(
        ["ticker", "fiscal_year"]
    )

    # Validate annual company-year uniqueness.
    if annual.duplicated(
        subset=["ticker", "fiscal_year"]
    ).any():
        raise ValueError(
            "Duplicate annual stability records found."
        )

    annual.to_csv(output_path, index=False)

    print("\nANNUAL STABILITY ANALYSIS COMPLETED")
    print("-----------------------------------")
    print(f"Records generated: {len(annual)}")
    print(f"Companies covered: {annual['ticker'].nunique()}")
    print(f"Saved to: {output_path}")

    print("\nRecords by company:")
    print(annual.groupby("ticker").size())

    return annual


if __name__ == "__main__":
    calculate_annual_stability()
