import pandas as pd

from config.settings import PROCESSED_DATA_DIR


def inspect_dataset(name, df):
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    if "ticker" in df.columns:
        print("\nRecords by company:")
        print(df.groupby("ticker").size().to_string())


def main():

    quarterly = pd.read_csv(
        PROCESSED_DATA_DIR / "quarterly_financials.csv"
    )

    annual = pd.read_csv(
        PROCESSED_DATA_DIR / "annual_financials.csv"
    )

    balance_sheet = pd.read_csv(
        PROCESSED_DATA_DIR / "balance_sheet.csv"
    )

    observations = pd.read_csv(
        PROCESSED_DATA_DIR / "financial_observations.csv"
    )

    # 1. General dataset information
    inspect_dataset("CLEAN OBSERVATIONS", observations)
    inspect_dataset("QUARTERLY FINANCIALS", quarterly)
    inspect_dataset("ANNUAL FINANCIALS", annual)
    inspect_dataset("BALANCE SHEET", balance_sheet)

    # 2. Quarterly date coverage
    quarterly["period_end"] = pd.to_datetime(
        quarterly["period_end"]
    )

    print("\nQUARTERLY DATE COVERAGE")
    print("-" * 60)

    for ticker, group in quarterly.groupby("ticker"):
        print(f"\n{ticker}")
        print(f"Earliest quarter: {group['period_end'].min()}")
        print(f"Latest quarter: {group['period_end'].max()}")
        print(f"Total reporting dates: {group['period_end'].nunique()}")

    # 3. Coverage of each financial metric
    print("\nQUARTERLY METRIC COVERAGE")
    print("-" * 60)

    metrics = [
        "revenue",
        "operating_income",
        "net_income",
        "operating_cash_flow",
    ]

    for ticker, group in quarterly.groupby("ticker"):
        print(f"\n{ticker}")

        for metric in metrics:
            if metric in group.columns:
                available = group[metric].notna().sum()
                total = len(group)

                print(
                    f"{metric}: {available}/{total} "
                    f"({available / total * 100:.1f}%)"
                )
            else:
                print(f"{metric}: COLUMN MISSING")

    # 4. Reported vs derived quarterly observations
    print("\nQUARTERLY DATA SOURCES")
    print("-" * 60)

    for metric in metrics:
        source_column = f"{metric}_source"

        if source_column not in quarterly.columns:
            continue

        print(f"\n{metric}")
        print(
            quarterly.groupby(
                ["ticker", source_column],
                dropna=False,
            ).size().to_string()
        )

    # 5. Annual fiscal year coverage
    print("\nANNUAL FISCAL YEAR COVERAGE")
    print("-" * 60)

    for ticker, group in annual.groupby("ticker"):
        years = sorted(
            group["fiscal_year"].dropna().unique()
        )

        print(f"{ticker}: {years}")

    # 6. Missing values in quarterly data
    print("\nQUARTERLY MISSING VALUES")
    print("-" * 60)

    print(quarterly.isna().sum().to_string())

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()