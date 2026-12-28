import pandas as pd
import numpy as np

from config.settings import PROCESSED_DATA_DIR


def load_financial_data():
    """Load processed quarterly, annual and balance-sheet datasets."""

    quarterly_path = PROCESSED_DATA_DIR / "quarterly_financials.csv"
    annual_path = PROCESSED_DATA_DIR / "annual_financials.csv"
    balance_sheet_path = PROCESSED_DATA_DIR / "balance_sheet.csv"

    quarterly = pd.read_csv(
        quarterly_path,
        parse_dates=["period_end"]
    )

    annual = pd.read_csv(
        annual_path,
        parse_dates=["period_end"]
    )

    balance_sheet = pd.read_csv(
        balance_sheet_path,
        parse_dates=["period_end"]
    )

    return quarterly, annual, balance_sheet


def calculate_profitability_features(df):
    """Calculate reported and adjusted profitability indicators."""

    df = df.copy()

    # Reported operating profitability.
    df["operating_profit_margin"] = np.where(
        df["revenue"] != 0,
        df["operating_income"] / df["revenue"] * 100,
        np.nan
    )

    # Reported net profitability.
    df["net_profit_margin"] = np.where(
        df["revenue"] != 0,
        df["net_income"] / df["revenue"] * 100,
        np.nan
    )

    # Operating cash flow margin.
    df["operating_cash_flow_margin"] = np.where(
        df["revenue"] != 0,
        df["operating_cash_flow"] / df["revenue"] * 100,
        np.nan
    )

    # Operating income before goodwill impairment.
    # Missing impairment data must remain missing.
    df["pre_impairment_operating_income"] = np.where(
        df["goodwill_impairment"].notna(),
        df["operating_income"] + df["goodwill_impairment"],
        np.nan
    )

    df["pre_impairment_operating_margin"] = np.where(
        df["revenue"].notna() & (df["revenue"] != 0),
        df["pre_impairment_operating_income"] / df["revenue"] * 100,
        np.nan
    )

    # Derived pre-tax income.
    # Positive tax values are expenses; negative values are benefits.
    df["derived_pretax_income"] = (
        df["net_income"] + df["income_tax_expense_benefit"]
    )

    df["pretax_profit_margin"] = np.where(
        df["revenue"].notna() & (df["revenue"] != 0),
        df["derived_pretax_income"] / df["revenue"] * 100,
        np.nan
    )

    return df


def calculate_quarterly_features(quarterly):
    """Calculate quarterly growth and profitability indicators."""

    df = quarterly.copy()

    df = df.sort_values(
        ["ticker", "period_end"]
    ).reset_index(drop=True)

    # Quarter-over-quarter revenue growth.
    df["revenue_growth_qoq"] = (
        df.groupby("ticker")["revenue"]
        .pct_change(fill_method=None) * 100
    )

    # Year-over-year revenue growth.
    df["revenue_growth_yoy"] = (
        df.groupby("ticker")["revenue"]
        .pct_change(periods=4, fill_method=None) * 100
    )

    return calculate_profitability_features(df)


def calculate_annual_features(annual):
    """Calculate annual growth and profitability indicators."""

    df = annual.copy()

    df = df.sort_values(
        ["ticker", "fiscal_year"]
    ).reset_index(drop=True)

    # Annual year-over-year revenue growth.
    df["revenue_growth_yoy"] = (
        df.groupby("ticker")["revenue"]
        .pct_change(fill_method=None) * 100
    )

    return calculate_profitability_features(df)


def main():
    print("Loading processed financial datasets...")

    quarterly, annual, balance_sheet = load_financial_data()

    print(f"Quarterly records loaded: {len(quarterly)}")
    print(f"Annual records loaded: {len(annual)}")
    print(f"Balance-sheet records loaded: {len(balance_sheet)}")

    print("\nCalculating quarterly financial indicators...")
    quarterly_features = calculate_quarterly_features(quarterly)

    print("Calculating annual financial indicators...")
    annual_features = calculate_annual_features(annual)

    quarterly_output = (
        PROCESSED_DATA_DIR / "quarterly_features.csv"
    )

    annual_output = (
        PROCESSED_DATA_DIR / "annual_features.csv"
    )

    quarterly_features.to_csv(quarterly_output, index=False)
    annual_features.to_csv(annual_output, index=False)

    print("\n===================================")
    print("FEATURE ENGINEERING COMPLETED")
    print("===================================")

    print(f"Quarterly features saved: {quarterly_output}")
    print(f"Annual features saved: {annual_output}")

    print("\nQuarterly feature columns:")
    print(quarterly_features.columns.tolist())

    print("\nAnnual feature columns:")
    print(annual_features.columns.tolist())


if __name__ == "__main__":
    main()
