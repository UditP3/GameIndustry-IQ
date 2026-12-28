import pandas as pd
import streamlit as st

from config.settings import PROCESSED_DATA_DIR

from src.visualization.financial_charts import (
    create_revenue_trend,
    create_profitability_chart,
    create_revenue_growth_chart,
    create_liquidity_chart,
    create_leverage_chart,
    create_operating_cash_flow_chart,
    create_cash_flow_margin_chart,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="GameIndustry IQ",
    page_icon="🎮",
    layout="wide",
)

st.title("GameIndustry IQ")
st.subheader("Financial Intelligence for the Global Gaming Industry")

st.markdown(
    """
    Analyse the financial performance, profitability and stability
    of major gaming companies using publicly reported financial data.
    """
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    quarterly = pd.read_csv(
        PROCESSED_DATA_DIR / "quarterly_features.csv",
        parse_dates=["period_end"],
    )

    annual = pd.read_csv(
        PROCESSED_DATA_DIR / "annual_features.csv",
        parse_dates=["period_end"],
    )

    stability = pd.read_csv(
        PROCESSED_DATA_DIR / "financial_stability_features.csv",
        parse_dates=["period_end"],
    )

    annual_stability = pd.read_csv(
        PROCESSED_DATA_DIR / "annual_stability_features.csv",
        parse_dates=["period_end"],
    )

    return quarterly, annual, stability, annual_stability


try:
    quarterly, annual, stability, annual_stability = load_data()

except FileNotFoundError as error:
    st.error(f"Required dataset not found: {error}")
    st.info(
        "Run the data collection, preprocessing, feature engineering "
        "and financial stability modules first."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

available_companies = sorted(quarterly["ticker"].unique())

selected_companies = st.sidebar.multiselect(
    "Select Companies",
    available_companies,
    default=available_companies,
)

if not selected_companies:
    st.warning("Please select at least one company.")
    st.stop()


filtered_quarterly = quarterly[
    quarterly["ticker"].isin(selected_companies)
].copy()

filtered_annual = annual[
    annual["ticker"].isin(selected_companies)
].copy()

filtered_stability = stability[
    stability["ticker"].isin(selected_companies)
].copy()


min_date = filtered_quarterly["period_end"].min().date()
max_date = filtered_quarterly["period_end"].max().date()

selected_dates = st.sidebar.date_input(
    "Reporting Period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()

start_date, end_date = selected_dates

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()


filtered_quarterly = filtered_quarterly[
    filtered_quarterly["period_end"].dt.date.between(
        start_date, end_date
    )
]

filtered_stability = filtered_stability[
    filtered_stability["period_end"].dt.date.between(
        start_date, end_date
    )
]

if filtered_quarterly.empty:
    st.warning("No quarterly data is available for this selection.")
    st.stop()



# --------------------------------------------------
# LATEST FINANCIAL SNAPSHOT
# --------------------------------------------------

st.header("Financial Overview")

st.caption(
    "Latest available observations for each financial indicator "
    "within the selected reporting period."
)


def get_latest_metric(data, ticker, metric):
    """Return the latest available value and its reporting date."""

    company_data = data[
        (data["ticker"] == ticker)
        & data[metric].notna()
    ].sort_values("period_end")

    if company_data.empty:
        return None, None

    latest_row = company_data.iloc[-1]

    return latest_row[metric], latest_row["period_end"]


def format_metric_date(date):
    if date is None:
        return "Unavailable"

    return date.strftime("%d %b %Y")


# Display each company's KPIs side by side.
company_columns = st.columns(len(selected_companies))

for column, ticker in zip(company_columns, selected_companies):

    with column:

        revenue, revenue_date = get_latest_metric(
            filtered_quarterly,
            ticker,
            "revenue",
        )

        operating_margin, operating_date = get_latest_metric(
            filtered_quarterly,
            ticker,
            "operating_profit_margin",
        )

        net_margin, net_date = get_latest_metric(
            filtered_quarterly,
            ticker,
            "net_profit_margin",
        )

        with st.container(border=True):

            st.subheader(ticker)

            # Revenue KPI.
            st.metric(
                label="Revenue",
                value=(
                    f"${revenue / 1e9:.2f}B"
                    if revenue is not None
                    else "N/A"
                ),
            )

            st.caption(
                f"Reported: {format_metric_date(revenue_date)}"
            )

            st.divider()

            # Operating margin KPI.
            st.metric(
                label="Operating Profit Margin",
                value=(
                    f"{operating_margin:.2f}%"
                    if operating_margin is not None
                    else "N/A"
                ),
            )

            st.caption(
                f"Reported: {format_metric_date(operating_date)}"
            )

            st.divider()

            # Net profit margin KPI.
            st.metric(
                label="Net Profit Margin",
                value=(
                    f"{net_margin:.2f}%"
                    if net_margin is not None
                    else "N/A"
                ),
            )

            st.caption(
                f"Reported: {format_metric_date(net_date)}"
            )

# --------------------------------------------------
# REVENUE ANALYSIS
# --------------------------------------------------

st.header("Revenue Analysis")

st.plotly_chart(
    create_revenue_trend(filtered_quarterly),
    use_container_width=True,
)

st.plotly_chart(
    create_revenue_growth_chart(filtered_quarterly),
    use_container_width=True,
)


# --------------------------------------------------
# PROFITABILITY ANALYSIS
# --------------------------------------------------

st.header("Profitability Analysis")

st.plotly_chart(
    create_profitability_chart(filtered_quarterly),
    use_container_width=True,
)

st.caption(
    "Adjusted operating margin adds back reported goodwill impairment "
    "charges to operating income before dividing by revenue. It is an "
    "analytical view—not an official company-reported metric—and does not "
    "remove other possible one-off costs."
)

available_adjustment_companies = sorted(
    filtered_quarterly.loc[
        filtered_quarterly["goodwill_impairment"].notna(), "ticker"
    ].unique()
)
missing_adjustment_companies = sorted(
    set(filtered_quarterly["ticker"].unique())
    - set(available_adjustment_companies)
)

if available_adjustment_companies:
    st.info(
        "Goodwill-impairment-adjusted margins are currently available in "
        f"the processed dataset for: {', '.join(available_adjustment_companies)}. "
        + (
            f"No usable impairment observations are currently available for: "
            f"{', '.join(missing_adjustment_companies)}."
            if missing_adjustment_companies else ""
        )
    )
else:
    st.info(
        "No goodwill-impairment observations are currently available for "
        "the selected companies and reporting period, so adjusted margins "
        "cannot be displayed."
    )


# --------------------------------------------------
# FINANCIAL STABILITY ANALYSIS
# --------------------------------------------------

st.header("Financial Stability")

if not filtered_stability.empty:

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            create_liquidity_chart(filtered_stability),
            use_container_width=True,
        )

    with col2:
        st.plotly_chart(
            create_leverage_chart(filtered_stability),
            use_container_width=True,
        )

else:
    st.info("No balance-sheet data is available for this period.")


# --------------------------------------------------
# CASH FLOW ANALYSIS
# --------------------------------------------------

st.header("Cash Flow Analysis")

st.plotly_chart(
    create_operating_cash_flow_chart(filtered_quarterly),
    use_container_width=True,
)

st.plotly_chart(
    create_cash_flow_margin_chart(filtered_quarterly),
    use_container_width=True,
)


# --------------------------------------------------
# ANNUAL FINANCIAL DATA
# --------------------------------------------------

st.header("Annual Financial Performance")

annual_display = filtered_annual[
    filtered_annual["period_end"].dt.date.between(
        start_date, end_date
    )
].copy()

if not annual_display.empty:

    annual_display = annual_display.sort_values(
        ["ticker", "fiscal_year"]
    )

    # Convert financial values from USD to USD billions.
    financial_columns = [
        "revenue",
        "operating_income",
        "net_income",
    ]

    for column in financial_columns:
        annual_display[column] = (
            annual_display[column] / 1e9
        )

    # Select and rename columns for presentation.
    annual_display = annual_display[
        [
            "ticker",
            "fiscal_year",
            "revenue",
            "operating_income",
            "net_income",
            "operating_profit_margin",
            "net_profit_margin",
            "pre_impairment_operating_margin",
            "pretax_profit_margin",
        ]
    ]

    annual_display = annual_display.rename(
        columns={
            "ticker": "Company",
            "fiscal_year": "Fiscal Year",
            "revenue": "Revenue (USD B)",
            "operating_income": "Operating Income (USD B)",
            "net_income": "Net Income (USD B)",
            "operating_profit_margin": "Operating Margin (%)",
            "net_profit_margin": "Net Profit Margin (%)",
            "pre_impairment_operating_margin": "Adjusted Operating Margin (%)",
            "pretax_profit_margin": "Pre-Tax Margin (%)",
        }
    )

    # Format missing values and numerical precision.
    numeric_columns = [
        "Revenue (USD B)",
        "Operating Income (USD B)",
        "Net Income (USD B)",
        "Operating Margin (%)",
        "Net Profit Margin (%)",
        "Adjusted Operating Margin (%)",
        "Pre-Tax Margin (%)",
    ]

    for column in numeric_columns:
        annual_display[column] = annual_display[column].map(
            lambda value: (
                f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )
        )

    st.caption(
        "Annual financial figures in USD billions. "
        "Margins are percentages. N/A indicates unavailable data."
    )

    st.dataframe(
        annual_display,
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info(
        "No annual observations are available "
        "for the selected reporting period."
    )


# --------------------------------------------------
# ANNUAL FINANCIAL STABILITY
# --------------------------------------------------

st.header("Annual Financial Stability")

annual_stability_display = annual_stability[
    annual_stability["ticker"].isin(selected_companies)
    & annual_stability["period_end"].dt.date.between(
        start_date, end_date
    )
].copy()

if not annual_stability_display.empty:

    annual_stability_display = annual_stability_display.sort_values(
        ["ticker", "fiscal_year"]
    )

    # Convert working capital into USD billions.
    annual_stability_display["working_capital"] = (
        annual_stability_display["working_capital"] / 1e9
    )

    annual_stability_display = annual_stability_display[
        [
            "ticker",
            "fiscal_year",
            "current_ratio",
            "cash_ratio",
            "working_capital",
            "liabilities_to_assets",
        ]
    ]

    annual_stability_display = annual_stability_display.rename(
        columns={
            "ticker": "Company",
            "fiscal_year": "Fiscal Year",
            "current_ratio": "Current Ratio",
            "cash_ratio": "Cash Ratio",
            "working_capital": "Working Capital (USD B)",
            "liabilities_to_assets": "Liabilities-to-Assets Ratio",
        }
    )

    st.caption(
        "Annual fiscal year-end stability indicators. "
        "Working capital is shown in USD billions."
    )

    st.dataframe(
        annual_stability_display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Current Ratio": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Cash Ratio": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Working Capital (USD B)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Liabilities-to-Assets Ratio": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

else:
    st.info("No annual stability observations available.")


# --------------------------------------------------
# DATA DOWNLOADS
# --------------------------------------------------

st.header("Download Financial Data")

col1, col2, col3 = st.columns(3)

with col1:
    st.download_button(
        "Download Quarterly Data",
        data=filtered_quarterly.to_csv(index=False).encode("utf-8"),
        file_name="gameindustry_quarterly_data.csv",
        mime="text/csv",
    )

with col2:
    st.download_button(
        "Download Annual Data",
        data=annual_display.to_csv(index=False).encode("utf-8"),
        file_name="gameindustry_annual_data.csv",
        mime="text/csv",
    )

with col3:
    st.download_button(
        "Download Stability Data",
        data=filtered_stability.to_csv(index=False).encode("utf-8"),
        file_name="gameindustry_stability_data.csv",
        mime="text/csv",
    )

with st.container():
    st.download_button(
        "Download Annual Stability Data",
        data=annual_stability_display.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="gameindustry_annual_stability.csv",
        mime="text/csv",
    )


# --------------------------------------------------
# METHODOLOGY AND DATA NOTES
# --------------------------------------------------

st.divider()

st.header("Methodology & Data Notes")

st.caption(
    "Understand the sources, calculations and limitations "
    "behind the financial analysis."
)

with st.expander("Data Sources & Coverage"):

    st.markdown(
        """
        **Primary data source:** SEC EDGAR Company Facts API.

        **Companies analysed:**
        - Electronic Arts (NASDAQ: EA)
        - Take-Two Interactive (NASDAQ: TTWO)

        **Historical coverage:** Fiscal years 2018–2026.

        **Reporting currency:** USD.

        Financial observations are collected from publicly available
        SEC XBRL disclosures, primarily annual (10-K) and quarterly
        (10-Q) filings.

        The companies use March 31 fiscal year-ends. Financial periods
        are classified using their actual reporting dates rather than
        relying exclusively on SEC fiscal-period labels.
        """
    )


with st.expander("Financial Indicator Calculations"):

    st.markdown(
        """
        **Profitability indicators**

        - Operating Profit Margin = Operating Income / Revenue × 100
        - Net Profit Margin = Net Income / Revenue × 100
        - Pre-Tax Profit Margin = Derived Pre-Tax Income / Revenue × 100

        **Growth indicators**

        - Quarter-over-Quarter Growth = (Current Quarter Revenue /
          Previous Quarter Revenue − 1) × 100
        - Year-over-Year Growth = (Current Quarter Revenue /
          Revenue in the Corresponding Previous-Year Quarter − 1) × 100

        **Financial stability indicators**

        - Current Ratio = Current Assets / Current Liabilities
        - Cash Ratio = Cash and Equivalents / Current Liabilities
        - Working Capital = Current Assets − Current Liabilities
        - Liabilities-to-Assets Ratio = Total Liabilities / Total Assets

        **Cash flow indicator**

        - Operating Cash Flow Margin = Operating Cash Flow / Revenue × 100
        """
    )


with st.expander("Quarterly Reconstruction & Adjustments"):

    st.markdown(
        """
        Some SEC filings report cumulative financial figures rather
        than standalone quarterly values.

        Where necessary, standalone quarterly observations are
        reconstructed by subtracting the previous cumulative
        observation from the current cumulative observation.

        The dataset retains source classifications to distinguish
        reported quarterly figures from reconstructed observations.

        When Q4 is missing but the matching annual revenue and all three
        preceding standalone quarters are available, Q4 is derived as
        annual revenue minus Q1, Q2 and Q3. These rows are labelled
        `derived_from_annual` and are not represented as directly reported
        quarterly values. Revenue XBRL concept tags are retained for audit.

        **Goodwill impairment adjustment**

        For observations where goodwill impairment data is available:

        - Adjusted Operating Income =
          Reported Operating Income + Goodwill Impairment

        - Adjusted Operating Margin =
          Adjusted Operating Income / Revenue × 100

        The dashboard labels this as adjusted operating profitability
        (excluding goodwill impairment), rather than "pre-impairment".
        It is an analytical view, not an officially reported company
        metric, and it does not remove other possible one-off costs.
        """
    )


with st.expander("Data Limitations & Interpretation"):

    st.markdown(
        """
        **Data availability**
        - Some financial metrics are unavailable for certain periods.
        - In the currently included processed dataset, usable goodwill
          impairment observations are available for TTWO but not EA.
          This is a data-coverage limitation, not evidence that EA has
          never recorded impairment expenses.
        - Operating cash flow has incomplete quarterly coverage.

        **Company comparability**
        - Different accounting disclosures and business structures
          can affect direct comparisons.
        - The latest available reporting dates may differ between
          companies and financial indicators.

        **Derived observations**
        - Reconstructed quarterly values are estimates derived from
          reported cumulative figures.
        - Goodwill impairment adjustments are analytical estimates,
          not official adjusted financial statements. They are shown
          only where usable impairment observations are present.

        **Analytical limitations**
        - Historical relationships do not establish causation.
        - Financial indicators should be interpreted alongside
          company filings and business context.
        - Forecasts, if generated, are model-based estimates and
          are not guarantees of future performance.
        """
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    """
    **GameIndustry IQ** | Financial Intelligence for the Gaming Industry

    Data source: SEC EDGAR Company Facts API.

    Financial figures are reported in USD. Derived indicators and
    reconstructed observations are identified as analytical estimates.
    This platform is intended for research and educational purposes.
    """
)
