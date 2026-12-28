import pandas as pd

from config.settings import PROCESSED_DATA_DIR


def main():

    df = pd.read_csv(
        PROCESSED_DATA_DIR / "financial_observations.csv"
    )

    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")

    df["duration_days"] = (
        df["end"] - df["start"]
    ).dt.days + 1

    flow_metrics = [
        "revenue",
        "operating_income",
        "net_income",
        "operating_cash_flow",
    ]

    df = df[df["metric"].isin(flow_metrics)].copy()

    # 1. Available reporting periods by company and metric
    print("\n1. OBSERVATIONS BY COMPANY AND METRIC")
    print("=" * 65)

    print(
        df.groupby(["ticker", "metric"])
        .size()
        .to_string()
    )

    # 2. Fiscal years and periods available
    print("\n2. FISCAL YEAR AND PERIOD COVERAGE")
    print("=" * 65)

    print(
        df.groupby(
            ["ticker", "metric", "fiscal_year", "fiscal_period"],
            dropna=False,
        )
        .size()
        .to_string()
    )

    # 3. Duration distribution
    print("\n3. REPORTING PERIOD DURATIONS")
    print("=" * 65)

    for ticker, group in df.groupby("ticker"):

        print(f"\n{ticker}")

        print(
            group.groupby(
                ["metric", "form"]
            )["duration_days"]
            .describe()
            .round(1)
            .to_string()
        )

    # 4. Annual observations available
    print("\n4. ANNUAL FLOW OBSERVATIONS")
    print("=" * 65)

    annual = df[
        (df["fiscal_period"] == "FY")
        & (df["duration_days"].between(300, 400))
    ]

    print(
        annual[
            [
                "ticker",
                "metric",
                "fiscal_year",
                "start",
                "end",
                "duration_days",
                "filed",
                "xbrl_tag",
            ]
        ]
        .sort_values(["ticker", "metric", "end"])
        .to_string(index=False)
    )

    # 5. Earliest available observation for every metric
    print("\n5. EARLIEST OBSERVATION BY COMPANY AND METRIC")
    print("=" * 65)

    earliest = (
        df.sort_values("end")
        .groupby(["ticker", "metric"], as_index=False)
        .first()
    )

    print(
        earliest[
            ["ticker", "metric", "start", "end", "fiscal_year"]
        ].to_string(index=False)
    )

    print("\nREPORTING PERIOD AUDIT COMPLETED")


if __name__ == "__main__":
    main()