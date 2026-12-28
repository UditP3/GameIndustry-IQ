import pandas as pd
import numpy as np

from config.settings import PROCESSED_DATA_DIR


def load_balance_sheet_data():
    """Load the processed balance-sheet dataset."""

    file_path = PROCESSED_DATA_DIR / "balance_sheet.csv"

    df = pd.read_csv(
        file_path,
        parse_dates=["period_end"]
    )

    return df


def calculate_stability_features(balance_sheet):
    """Calculate liquidity and balance-sheet leverage indicators."""

    df = balance_sheet.copy()

    df = df.sort_values(
        ["ticker", "period_end"]
    ).reset_index(drop=True)

    # Current ratio: ability to cover short-term liabilities.
    df["current_ratio"] = np.where(
        df["current_liabilities"] > 0,
        df["current_assets"] / df["current_liabilities"],
        np.nan
    )

    # Cash ratio: ability to cover short-term liabilities using cash.
    df["cash_ratio"] = np.where(
        df["current_liabilities"] > 0,
        df["cash_and_equivalents"] / df["current_liabilities"],
        np.nan
    )

    # Working capital: current assets minus current liabilities.
    df["working_capital"] = (
        df["current_assets"] - df["current_liabilities"]
    )

    # Liabilities-to-assets ratio.
    df["liabilities_to_assets"] = np.where(
        df["total_assets"] > 0,
        df["total_liabilities"] / df["total_assets"],
        np.nan
    )

    return df


def main():
    print("Loading balance-sheet data...")

    balance_sheet = load_balance_sheet_data()

    print(f"Balance-sheet records loaded: {len(balance_sheet)}")

    print("\nCalculating financial stability indicators...")

    stability_features = calculate_stability_features(
        balance_sheet
    )

    output_path = (
        PROCESSED_DATA_DIR / "financial_stability_features.csv"
    )

    stability_features.to_csv(
        output_path,
        index=False
    )

    print("\n===================================")
    print("FINANCIAL STABILITY ANALYSIS COMPLETED")
    print("===================================")

    print(f"Records generated: {len(stability_features)}")
    print(f"Companies covered: {stability_features['ticker'].nunique()}")
    print(f"Saved to: {output_path}")

    print("\nGenerated features:")
    print([
        "current_ratio",
        "cash_ratio",
        "working_capital",
        "liabilities_to_assets",
    ])


if __name__ == "__main__":
    main()
