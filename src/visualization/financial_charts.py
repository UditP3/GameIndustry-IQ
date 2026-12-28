import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def create_revenue_trend(quarterly):
    """Compare quarterly revenue trends between companies."""

    fig = go.Figure()

    for ticker in quarterly["ticker"].unique():
        company_data = quarterly[
            quarterly["ticker"] == ticker
        ].sort_values("period_end")

        fig.add_trace(
            go.Scatter(
                x=company_data["period_end"],
                y=company_data["revenue"] / 1e9,
                mode="lines+markers",
                name=ticker,
                connectgaps=False,
            )
        )

    fig.update_layout(
        title="Quarterly Revenue Comparison",
        xaxis_title="Reporting Period",
        yaxis_title="Revenue (USD Billions)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig



def create_profitability_chart(quarterly):
    """Compare reported and goodwill-impairment-adjusted operating margins."""

    fig = go.Figure()

    for ticker in quarterly["ticker"].unique():

        company_data = quarterly[
            quarterly["ticker"] == ticker
        ].sort_values("period_end")

        # Reported operating margin.
        if company_data["operating_profit_margin"].notna().any():

            fig.add_trace(
                go.Scatter(
                    x=company_data["period_end"],
                    y=company_data["operating_profit_margin"],
                    mode="lines+markers",
                    name=f"{ticker} Reported",
                    connectgaps=False,
                )
            )

        # Goodwill-impairment-adjusted operating margin.
        if company_data["pre_impairment_operating_margin"].notna().any():

            fig.add_trace(
                go.Scatter(
                    x=company_data["period_end"],
                    y=company_data["pre_impairment_operating_margin"],
                    mode="lines+markers",
                    name=f"{ticker} Adjusted (excl. goodwill impairment)",
                    connectgaps=False,
                )
            )

    fig.add_hline(y=0, line_dash="dash")

    fig.update_layout(
        title="Reported vs Adjusted Operating Profitability",
        xaxis_title="Reporting Period",
        yaxis_title="Operating Profit Margin (%)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig

def create_revenue_growth_chart(quarterly):
    """Compare year-over-year revenue growth."""

    fig = go.Figure()

    for ticker in quarterly["ticker"].unique():
        company_data = quarterly[
            quarterly["ticker"] == ticker
        ].sort_values("period_end")

        fig.add_trace(
            go.Scatter(
                x=company_data["period_end"],
                y=company_data["revenue_growth_yoy"],
                mode="lines+markers",
                name=ticker,
                connectgaps=False,
            )
        )

    fig.add_hline(
        y=0,
        line_dash="dash",
        annotation_text="Zero growth",
    )

    fig.update_layout(
        title="Year-over-Year Revenue Growth",
        xaxis_title="Reporting Period",
        yaxis_title="Revenue Growth (%)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig


def create_liquidity_chart(stability):
    """Compare current and cash ratios."""

    fig = go.Figure()

    for ticker in stability["ticker"].unique():
        company_data = stability[
            stability["ticker"] == ticker
        ].sort_values("period_end")

        fig.add_trace(
            go.Scatter(
                x=company_data["period_end"],
                y=company_data["current_ratio"],
                mode="lines+markers",
                name=f"{ticker} Current Ratio",
                connectgaps=False,
            )
        )

        fig.add_trace(
            go.Scatter(
                x=company_data["period_end"],
                y=company_data["cash_ratio"],
                mode="lines+markers",
                name=f"{ticker} Cash Ratio",
                connectgaps=False,
            )
        )

    fig.update_layout(
        title="Liquidity Ratio Trends",
        xaxis_title="Reporting Period",
        yaxis_title="Ratio",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig


def create_leverage_chart(stability):
    """Compare liabilities-to-assets ratios."""

    fig = go.Figure()

    for ticker in stability["ticker"].unique():
        company_data = stability[
            stability["ticker"] == ticker
        ].sort_values("period_end")

        fig.add_trace(
            go.Scatter(
                x=company_data["period_end"],
                y=company_data["liabilities_to_assets"] * 100,
                mode="lines+markers",
                name=ticker,
                connectgaps=False,
            )
        )

    fig.update_layout(
        title="Liabilities-to-Assets Ratio",
        xaxis_title="Reporting Period",
        yaxis_title="Liabilities-to-Assets (%)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig



def create_operating_cash_flow_chart(quarterly):
    """Compare quarterly operating cash flow between companies."""

    fig = go.Figure()

    for ticker in quarterly["ticker"].unique():

        company_data = quarterly[
            quarterly["ticker"] == ticker
        ].sort_values("period_end")

        if company_data["operating_cash_flow"].notna().any():

            fig.add_trace(
                go.Scatter(
                    x=company_data["period_end"],
                    y=company_data["operating_cash_flow"] / 1e9,
                    mode="lines+markers",
                    name=ticker,
                    connectgaps=False,
                )
            )

    fig.add_hline(y=0, line_dash="dash")

    fig.update_layout(
        title="Quarterly Operating Cash Flow",
        xaxis_title="Reporting Period",
        yaxis_title="Operating Cash Flow (USD Billions)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig


def create_cash_flow_margin_chart(quarterly):
    """Compare operating cash flow margins between companies."""

    fig = go.Figure()

    for ticker in quarterly["ticker"].unique():

        company_data = quarterly[
            quarterly["ticker"] == ticker
        ].sort_values("period_end")

        if company_data["operating_cash_flow_margin"].notna().any():

            fig.add_trace(
                go.Scatter(
                    x=company_data["period_end"],
                    y=company_data["operating_cash_flow_margin"],
                    mode="lines+markers",
                    name=ticker,
                    connectgaps=False,
                )
            )

    fig.add_hline(y=0, line_dash="dash")

    fig.update_layout(
        title="Operating Cash Flow Margin",
        xaxis_title="Reporting Period",
        yaxis_title="Cash Flow Margin (%)",
        hovermode="x unified",
        template="plotly_white",
    )

    return fig
