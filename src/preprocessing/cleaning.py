
import pandas as pd

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR

from src.preprocessing.validation import (
    validate_raw_observations,
    validate_quarterly_data,
    validate_annual_data,
)


# Metrics measured over a period of time.
FLOW_METRICS = [
    "revenue",
    "operating_income",
    "net_income",
    "operating_cash_flow",
    "goodwill_impairment",
    "income_tax_expense_benefit",
]

# Metrics measured at a particular point in time.
INSTANT_METRICS = [
    "total_assets",
    "current_assets",
    "current_liabilities",
    "total_liabilities",
    "cash_and_equivalents",
    "long_term_debt",
]


# Revenue tag priority: lower number means higher priority.
REVENUE_TAG_PRIORITY = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": 1,
    "Revenues": 2,
    "SalesRevenueNet": 3,
}

UNKNOWN_TAG_PRIORITY = 99


# Approximate duration ranges in days.
QUARTER_MIN_DAYS = 70
QUARTER_MAX_DAYS = 110

HALF_YEAR_MIN_DAYS = 160
HALF_YEAR_MAX_DAYS = 200

NINE_MONTH_MIN_DAYS = 250
NINE_MONTH_MAX_DAYS = 290

ANNUAL_MIN_DAYS = 330
ANNUAL_MAX_DAYS = 380


def get_tag_priority(row) -> int:
    """Return priority for a revenue XBRL tag."""

    if row["metric"] != "revenue":
        return 1

    return REVENUE_TAG_PRIORITY.get(
        row.get("xbrl_tag"),
        UNKNOWN_TAG_PRIORITY
    )


def clean_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate observations for the same company, metric,
    XBRL concept, reporting period and unit.

    Different XBRL concepts remain separate until quarterly
    reconstruction and tag selection are completed.
    """

    validate_raw_observations(df)

    df = df.copy()

    if "xbrl_tag" not in df.columns:
        df["xbrl_tag"] = "UNKNOWN"

    df["xbrl_tag"] = (
        df["xbrl_tag"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df["start"] = pd.to_datetime(
        df["start"],
        errors="coerce"
    )

    df["end"] = pd.to_datetime(
        df["end"],
        errors="coerce"
    )

    df["filed"] = pd.to_datetime(
        df["filed"],
        errors="coerce"
    )

    df["fiscal_year"] = pd.to_numeric(
        df["fiscal_year"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["ticker", "metric", "value", "end", "filed"]
    )

    df["observation_type"] = df["start"].apply(
        lambda value: "flow" if pd.notna(value) else "instant"
    )

    # Include XBRL tag so observations from different concepts
    # cannot overwrite each other.
    duplicate_columns = [
        "ticker",
        "metric",
        "xbrl_tag",
        "start",
        "end",
        "unit",
    ]

    df = df.sort_values("filed")

    df = df.drop_duplicates(
        subset=duplicate_columns,
        keep="last"
    )

    df = df.sort_values(
        ["ticker", "metric", "xbrl_tag", "end", "filed"]
    ).reset_index(drop=True)

    return df


def get_duration_days(row) -> int | None:
    """Calculate the number of days covered by a flow observation."""

    if pd.isna(row["start"]) or pd.isna(row["end"]):
        return None

    return (row["end"] - row["start"]).days + 1


def build_quarterly_metric(df: pd.DataFrame) -> list[dict]:
    """
    Reconstruct standalone quarters independently for each XBRL tag.

    This prevents cumulative values from different concepts from
    being subtracted from one another.
    """

    results = []

    df = df[
        (df["metric"].isin(FLOW_METRICS))
        & (df["observation_type"] == "flow")
    ].copy()

    if df.empty:
        return results

    df["duration_days"] = df.apply(
        get_duration_days,
        axis=1
    )

    # Critical: group by XBRL tag as well as company and metric.
    grouping_columns = [
        "ticker",
        "metric",
        "xbrl_tag",
    ]

    for (ticker, metric, xbrl_tag), company_metric_df in df.groupby(
        grouping_columns,
        dropna=False
    ):

        # -------------------------------------------------
        # 1. Direct quarterly observations
        # -------------------------------------------------

        direct_quarters = company_metric_df[
            company_metric_df["duration_days"].between(
                QUARTER_MIN_DAYS,
                QUARTER_MAX_DAYS
            )
        ]

        direct_end_dates = set()

        for _, row in direct_quarters.iterrows():

            end_date = row["end"]

            quarter_number = (
                ((end_date.month - 4) % 12) // 3 + 1
            )

            quarter = f"Q{quarter_number}"

            fiscal_year = (
                end_date.year + 1
                if end_date.month > 3
                else end_date.year
            )

            direct_end_dates.add(end_date)

            results.append({
                "company": row["company"],
                "ticker": ticker,
                "metric": metric,
                "xbrl_tag": xbrl_tag,
                "value": row["value"],
                "unit": row["unit"],
                "period_start": row["start"],
                "period_end": end_date,
                "fiscal_year": fiscal_year,
                "quarter": quarter,
                "source_type": "reported_quarter",
                "source_filed": row["filed"],
                "source_accession": row["accession_number"],
            })

        # -------------------------------------------------
        # 2. Cumulative observations
        # -------------------------------------------------

        cumulative = company_metric_df[
            company_metric_df["duration_days"].between(
                HALF_YEAR_MIN_DAYS,
                ANNUAL_MAX_DAYS
            )
        ].copy()

        cumulative["fiscal_year_key"] = (
            cumulative["start"].dt.year
        )

        for _, period_group in cumulative.groupby(
            ["fiscal_year_key", "start", "unit"],
            dropna=False
        ):

            period_group = period_group.sort_values(
                ["end", "filed"]
            )

            previous_row = None

            for _, current_row in period_group.iterrows():

                if previous_row is None:
                    previous_row = current_row
                    continue

                duration_difference = (
                    current_row["duration_days"]
                    - previous_row["duration_days"]
                )

                end_date_difference = (
                    current_row["end"] - previous_row["end"]
                ).days

                if not (
                    QUARTER_MIN_DAYS
                    <= duration_difference
                    <= QUARTER_MAX_DAYS
                ):
                    previous_row = current_row
                    continue

                if not (
                    QUARTER_MIN_DAYS
                    <= end_date_difference
                    <= QUARTER_MAX_DAYS
                ):
                    previous_row = current_row
                    continue

                quarter_number = (
                    ((current_row["end"].month - 4) % 12) // 3 + 1
                )

                quarter = f"Q{quarter_number}"

                fiscal_year = (
                    current_row["end"].year + 1
                    if current_row["end"].month > 3
                    else current_row["end"].year
                )

                # A direct quarterly observation from this same
                # XBRL tag takes priority over a derived value.
                if current_row["end"] in direct_end_dates:
                    previous_row = current_row
                    continue

                standalone_value = (
                    current_row["value"] - previous_row["value"]
                )

                results.append({
                    "company": current_row["company"],
                    "ticker": ticker,
                    "metric": metric,
                    "xbrl_tag": xbrl_tag,
                    "value": standalone_value,
                    "unit": current_row["unit"],
                    "period_start": (
                        previous_row["end"]
                        + pd.Timedelta(days=1)
                    ),
                    "period_end": current_row["end"],
                    "fiscal_year": fiscal_year,
                    "quarter": quarter,
                    "source_type": "derived_from_ytd",
                    "source_filed": current_row["filed"],
                    "source_accession": (
                        current_row["accession_number"]
                    ),
                })

                previous_row = current_row

    return results


def build_quarterly_financials(df: pd.DataFrame) -> pd.DataFrame:
    """Build one consolidated row per company and reporting date."""

    records = []

    flow_data = df[
        (df["metric"].isin(FLOW_METRICS))
        & (df["observation_type"] == "flow")
    ]

    for metric in FLOW_METRICS:

        metric_data = flow_data[
            flow_data["metric"] == metric
        ]

        records.extend(
            build_quarterly_metric(metric_data)
        )

    if not records:
        raise RuntimeError(
            "No standalone quarterly financial observations could be generated."
        )

    long_df = pd.DataFrame(records)

    # Revenue concept priority is applied before source priority.
    # This means the preferred concept wins when multiple tags
    # report the same company-quarter.
    long_df["tag_priority"] = long_df.apply(
        get_tag_priority,
        axis=1
    )

    long_df["source_priority"] = long_df["source_type"].map({
        "reported_quarter": 1,
        "derived_from_ytd": 2,
    })

    long_df = long_df.sort_values(
        [
            "ticker",
            "metric",
            "period_end",
            "tag_priority",
            "source_priority",
            "source_filed",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            True,
            False,
        ]
    )

    # One observation per company, metric and reporting date.
    long_df = long_df.drop_duplicates(
        subset=["ticker", "metric", "period_end"],
        keep="first"
    )

    # Financial values: one column per metric.
    values = long_df.pivot(
        index=["ticker", "period_end"],
        columns="metric",
        values="value",
    ).reset_index()

    values.columns.name = None

    # Retain source type for each metric.
    sources = long_df.pivot(
        index=["ticker", "period_end"],
        columns="metric",
        values="source_type",
    ).reset_index()

    sources.columns = [
        column if column in ["ticker", "period_end"]
        else f"{column}_source"
        for column in sources.columns
    ]

    # Retain the XBRL concept used for revenue.
    revenue_tags = (
        long_df[long_df["metric"] == "revenue"]
        [["ticker", "period_end", "xbrl_tag"]]
        .rename(columns={
            "xbrl_tag": "revenue_xbrl_tag"
        })
    )

    def most_common(series):
        modes = series.mode(dropna=True)

        if not modes.empty:
            return modes.iloc[0]

        return pd.NA

    metadata = (
        long_df.groupby(
            ["ticker", "period_end"],
            as_index=False
        )
        .agg(
            company=("company", most_common),
            period_start=("period_start", most_common),
            fiscal_year=("fiscal_year", most_common),
            quarter=("quarter", most_common),
        )
    )

    output = (
        values
        .merge(
            sources,
            on=["ticker", "period_end"],
            how="left"
        )
        .merge(
            metadata,
            on=["ticker", "period_end"],
            how="left"
        )
        .merge(
            revenue_tags,
            on=["ticker", "period_end"],
            how="left"
        )
    )

    output = output.sort_values(
        ["ticker", "period_end"]
    ).reset_index(drop=True)

    return output


def build_annual_financials(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract annual flow metrics using actual reporting dates.

    When multiple revenue tags describe the same annual period,
    use the preferred revenue concept.
    """

    annual = df[
        (df["metric"].isin(FLOW_METRICS))
        & (df["observation_type"] == "flow")
    ].copy()

    annual["duration_days"] = annual.apply(
        get_duration_days,
        axis=1
    )

    annual = annual[
        annual["duration_days"].between(
            ANNUAL_MIN_DAYS,
            ANNUAL_MAX_DAYS
        )
    ].copy()

    if annual.empty:
        raise RuntimeError(
            "No annual financial observations could be generated."
        )

    annual["fiscal_year"] = annual["end"].dt.year

    annual["tag_priority"] = annual.apply(
        get_tag_priority,
        axis=1
    )

    annual = annual.sort_values(
        [
            "ticker",
            "metric",
            "start",
            "end",
            "tag_priority",
            "filed",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            True,
            False,
        ]
    )

    annual = annual.drop_duplicates(
        subset=["ticker", "metric", "start", "end", "unit"],
        keep="first"
    )

    annual_wide = annual.pivot(
        index=["ticker", "fiscal_year", "end"],
        columns="metric",
        values="value",
    ).reset_index()

    annual_wide.columns.name = None

    metadata = (
        annual.groupby(
            ["ticker", "fiscal_year", "end"],
            as_index=False
        )
        .agg(
            company=("company", "first"),
            period_start=("start", "min"),
        )
    )

    annual_wide = annual_wide.merge(
        metadata,
        on=["ticker", "fiscal_year", "end"],
        how="left"
    )

    # Preserve the revenue concept used for each annual period.
    revenue_tags = (
        annual[annual["metric"] == "revenue"]
        [["ticker", "fiscal_year", "end", "xbrl_tag"]]
        .rename(columns={
            "xbrl_tag": "revenue_xbrl_tag"
        })
    )

    annual_wide = annual_wide.merge(
        revenue_tags,
        on=["ticker", "fiscal_year", "end"],
        how="left"
    )

    annual_wide = annual_wide.rename(
        columns={"end": "period_end"}
    )

    annual_wide = annual_wide.sort_values(
        ["ticker", "fiscal_year"]
    ).reset_index(drop=True)

    return annual_wide

def derive_missing_q4_revenue(
    quarterly_df: pd.DataFrame,
    annual_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Derive a missing fiscal Q4 revenue value from a matching annual total.

    The annual total must cover the same fiscal year as the three available
    standalone Q1-Q3 observations. Existing Q4 values are never overwritten.
    """
    quarterly_df = quarterly_df.copy()

    for _, annual_row in annual_df.iterrows():
        ticker = annual_row["ticker"]
        fiscal_year = int(annual_row["fiscal_year"])
        annual_revenue = annual_row.get("revenue")

        if pd.isna(annual_revenue):
            continue

        company_year = quarterly_df[
            (quarterly_df["ticker"] == ticker)
            & (quarterly_df["fiscal_year"] == fiscal_year)
        ]

        q1_q3 = company_year[
            company_year["quarter"].isin(["Q1", "Q2", "Q3"])
        ].copy()

        if (
            len(q1_q3) != 3
            or q1_q3["quarter"].nunique() != 3
            or q1_q3["revenue"].isna().any()
        ):
            continue

        q4 = quarterly_df[
            (quarterly_df["ticker"] == ticker)
            & (quarterly_df["fiscal_year"] == fiscal_year)
            & (quarterly_df["quarter"] == "Q4")
        ]

        if q4.empty or q4["revenue"].notna().any():
            continue

        # The annual figure must correspond to the same fiscal year-end.
        annual_end = pd.to_datetime(annual_row["period_end"])
        q4_end = pd.to_datetime(q4.iloc[0]["period_end"])
        if annual_end != q4_end:
            continue

        q4_revenue = float(annual_revenue - q1_q3["revenue"].sum())

        if not pd.notna(q4_revenue) or q4_revenue < 0:
            continue

        q4_index = q4.index[0]
        quarterly_df.loc[q4_index, "revenue"] = q4_revenue
        quarterly_df.loc[q4_index, "revenue_source"] = "derived_from_annual"

        annual_tag = annual_row.get("revenue_xbrl_tag")
        quarterly_df.loc[q4_index, "revenue_xbrl_tag"] = (
            annual_tag if pd.notna(annual_tag) else "UNKNOWN"
        )

    return quarterly_df


def build_balance_sheet_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract point-in-time balance-sheet metrics.

    These values are not added or subtracted across quarters.
    """

    balance_sheet = df[
        (df["metric"].isin(INSTANT_METRICS))
        & (df["observation_type"] == "instant")
    ].copy()

    if balance_sheet.empty:
        raise RuntimeError(
            "No point-in-time financial observations were found."
        )

    balance_sheet = balance_sheet.sort_values("filed")

    balance_sheet = balance_sheet.drop_duplicates(
        subset=["ticker", "metric", "end"],
        keep="last"
    )

    wide = balance_sheet.pivot_table(
        index=[
            "company",
            "ticker",
            "end",
        ],
        columns="metric",
        values="value",
        aggfunc="first",
    ).reset_index()

    wide.columns.name = None

    wide = wide.rename(
        columns={"end": "period_end"}
    )

    wide = wide.sort_values(
        ["ticker", "period_end"]
    ).reset_index(drop=True)

    return wide


def main():
    """Run the complete preprocessing pipeline."""

    input_path = RAW_DATA_DIR / "financial_facts.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find raw financial data: {input_path}"
        )

    print("Loading raw financial observations...")

    raw_df = pd.read_csv(input_path)

    print(f"Loaded {len(raw_df)} raw observations.")

    print("\nCleaning observations...")

    clean_df = clean_observations(raw_df)

    clean_path = (
        PROCESSED_DATA_DIR / "financial_observations.csv"
    )

    clean_df.to_csv(clean_path, index=False)

    print(f"Clean observations: {len(clean_df)}")
    print(f"Saved: {clean_path}")

    print("\nBuilding annual financial data...")

    annual_df = build_annual_financials(clean_df)

    validate_annual_data(annual_df)

    annual_path = (
        PROCESSED_DATA_DIR / "annual_financials.csv"
    )

    annual_df.to_csv(annual_path, index=False)

    print(f"Annual records: {len(annual_df)}")
    print(f"Saved: {annual_path}")

    print("\nBuilding quarterly financial data...")

    quarterly_df = build_quarterly_financials(clean_df)

    print("\nDeriving missing Q4 revenue where possible...")

    quarterly_df = derive_missing_q4_revenue(
        quarterly_df,
        annual_df,
    )

    validate_quarterly_data(quarterly_df)

    quarterly_path = (
        PROCESSED_DATA_DIR / "quarterly_financials.csv"
    )

    quarterly_df.to_csv(quarterly_path, index=False)

    print(f"Quarterly records: {len(quarterly_df)}")
    print(f"Saved: {quarterly_path}")

    print("\nBuilding balance-sheet data...")

    balance_sheet_df = build_balance_sheet_data(clean_df)

    balance_sheet_path = (
        PROCESSED_DATA_DIR / "balance_sheet.csv"
    )

    balance_sheet_df.to_csv(
        balance_sheet_path,
        index=False
    )

    print(f"Balance-sheet records: {len(balance_sheet_df)}")
    print(f"Saved: {balance_sheet_path}")

    print("\n===================================")
    print("PREPROCESSING COMPLETED")
    print("===================================")

    print("\nQuarterly records by company:")
    print(
        quarterly_df.groupby("ticker").size().to_string()
    )

    print("\nAnnual records by company:")
    print(
        annual_df.groupby("ticker").size().to_string()
    )

    print("\nRevenue XBRL tag selection:")

    if "revenue_xbrl_tag" in quarterly_df.columns:
        print(
            quarterly_df.groupby(
                ["ticker", "revenue_xbrl_tag"],
                dropna=False
            ).size().to_string()
        )


if __name__ == "__main__":
    main()
