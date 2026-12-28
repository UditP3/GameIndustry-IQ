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

    metrics = [
        "revenue",
        "operating_income",
        "net_income",
        "operating_cash_flow",
    ]

    df = df[
        (df["metric"].isin(metrics))
        & (df["observation_type"] == "flow")
    ].copy()

    # 1. Show all approximately quarterly observations.
    quarterly_candidates = df[
        df["duration_days"].between(70, 110)
    ].copy()

    print("\n1. QUARTERLY-DURATION OBSERVATIONS")
    print("=" * 75)

    print(
        quarterly_candidates[
            [
                "ticker",
                "metric",
                "form",
                "fiscal_year",
                "fiscal_period",
                "start",
                "end",
                "duration_days",
                "filed",
            ]
        ]
        .sort_values(["ticker", "metric", "end"])
        .to_string(index=False)
    )

    # 2. Inspect observations labelled FY despite having
    # approximately quarterly durations.
    print("\n2. QUARTERLY-DURATION OBSERVATIONS LABELLED FY")
    print("=" * 75)

    fy_candidates = quarterly_candidates[
        quarterly_candidates["fiscal_period"] == "FY"
    ]

    print(
        fy_candidates[
            [
                "ticker",
                "metric",
                "form",
                "fiscal_year",
                "start",
                "end",
                "duration_days",
                "filed",
            ]
        ]
        .sort_values(["ticker", "metric", "end"])
        .to_string(index=False)
    )

    # 3. Show annual-duration observations, including their labels.
    print("\n3. ANNUAL-DURATION OBSERVATIONS")
    print("=" * 75)

    annual_candidates = df[
        df["duration_days"].between(330, 380)
    ]

    print(
        annual_candidates[
            [
                "ticker",
                "metric",
                "form",
                "fiscal_year",
                "fiscal_period",
                "start",
                "end",
                "duration_days",
            ]
        ]
        .sort_values(["ticker", "metric", "end"])
        .to_string(index=False)
    )

    print("\nQUARTERLY GAP AUDIT COMPLETED")


if __name__ == "__main__":
    main()