
import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import PROCESSED_DATA_DIR


st.set_page_config(
    page_title="Revenue Forecasting | GameIndustry IQ",
    page_icon="🎮",
    layout="wide",
)


st.title("Revenue Forecasting")
st.caption(
    "Quarterly revenue predictions for Electronic Arts "
    "and Take-Two Interactive."
)


metrics_path = (
    PROCESSED_DATA_DIR / "model_comparison_metrics.csv"
)

predictions_path = (
    PROCESSED_DATA_DIR / "model_test_predictions.csv"
)

forecasts_path = (
    PROCESSED_DATA_DIR / "revenue_forecasts.csv"
)

interpretation_path = (
    PROCESSED_DATA_DIR / "model_interpretation.csv"
)


required_files = [
    metrics_path,
    predictions_path,
    forecasts_path,
]

missing_files = [
    path.name for path in required_files
    if not path.exists()
]

if missing_files:
    st.warning(
        "Run the modelling scripts first. Missing files: "
        + ", ".join(missing_files)
    )
    st.stop()


metrics = pd.read_csv(metrics_path)
predictions = pd.read_csv(
    predictions_path,
    parse_dates=["period_end"],
)
forecasts = pd.read_csv(
    forecasts_path,
    parse_dates=["latest_actual_period", "forecast_period"],
)


st.header("Model Performance")

company_options = {
    "Electronic Arts": "EA",
    "Take-Two Interactive": "TTWO",
}

selected_company = st.selectbox(
    "Select company",
    list(company_options.keys()),
)

ticker = company_options[selected_company]

company_metrics = metrics[
    metrics["ticker"] == ticker
].sort_values("MAPE")

company_predictions = predictions[
    predictions["ticker"] == ticker
].copy()

company_forecast = forecasts[
    forecasts["ticker"] == ticker
].iloc[0]


best_model = company_metrics.iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Best model",
    best_model["model"],
)

col2.metric(
    "MAPE",
    f"{best_model['MAPE']:.2f}%",
)

col3.metric(
    "Test observations",
    int(best_model["test_observations"]),
)


st.subheader("Model comparison")

comparison_chart = px.bar(
    company_metrics,
    x="model",
    y="MAPE",
    color="model",
    title="Mean Absolute Percentage Error",
    labels={
        "model": "Model",
        "MAPE": "MAPE (%)",
    },
)

st.plotly_chart(
    comparison_chart,
    use_container_width=True,
)

comparison_display = company_metrics[
    ["model", "test_observations", "MAE", "RMSE", "MAPE"]
].copy()
comparison_display["MAE (USD M)"] = comparison_display.pop("MAE") / 1_000_000
comparison_display["RMSE (USD M)"] = comparison_display.pop("RMSE") / 1_000_000
comparison_display["MAPE (%)"] = comparison_display.pop("MAPE")
comparison_display = comparison_display.rename(
    columns={
        "model": "Model",
        "test_observations": "Test quarters",
    }
)
comparison_display = comparison_display[
    ["Model", "Test quarters", "MAE (USD M)", "RMSE (USD M)", "MAPE (%)"]
].round(2)

st.caption("Error metrics are shown in USD millions; MAPE is a percentage.")
st.dataframe(
    comparison_display,
    use_container_width=True,
    hide_index=True,
)


st.divider()

st.header("Actual vs Predicted Revenue")

selected_model = st.selectbox(
    "Choose model",
    sorted(company_predictions["model"].unique()),
)

plot_data = company_predictions[
    company_predictions["model"] == selected_model
].sort_values("period_end")

plot_data = plot_data.melt(
    id_vars=["period_end"],
    value_vars=["actual_revenue", "predicted_revenue"],
    var_name="series",
    value_name="revenue",
)
plot_data["revenue_usd_billions"] = plot_data["revenue"] / 1_000_000_000

plot_data["series"] = plot_data["series"].replace({
    "actual_revenue": "Actual Revenue",
    "predicted_revenue": "Predicted Revenue",
})

line_chart = px.line(
    plot_data,
    x="period_end",
    y="revenue_usd_billions",
    color="series",
    markers=True,
    title=f"{selected_company}: {selected_model}",
    labels={
        "period_end": "Quarter",
        "revenue_usd_billions": "Revenue (USD billions)",
        "series": "Series",
    },
)

st.plotly_chart(
    line_chart,
    use_container_width=True,
)


st.subheader("Prediction errors")

error_data = company_predictions[
    company_predictions["model"] == selected_model
].copy()

error_data["signed_error_millions"] = (
    error_data["actual_revenue"]
    - error_data["predicted_revenue"]
) / 1_000_000

error_chart = px.bar(
    error_data,
    x="period_end",
    y="signed_error_millions",
    title="Prediction Error by Quarter",
    labels={
        "period_end": "Quarter",
        "signed_error_millions": "Actual - Predicted (USD millions)",
    },
)

st.plotly_chart(
    error_chart,
    use_container_width=True,
)


st.divider()

st.header("Next-Quarter Revenue Estimate")

st.write(
    f"**Selected model:** {company_forecast['selected_model']}"
)

st.write(
    f"**Latest actual revenue period:** "
    f"{company_forecast['latest_actual_period'].date()}"
)

st.write(
    f"**Forecast period:** "
    f"{company_forecast['forecast_period'].date()}"
)

st.metric(
    "Estimated Revenue",
    f"${company_forecast['predicted_revenue'] / 1_000_000_000:.3f}B",
)

st.caption(
    f"Latest actual revenue: "
    f"${company_forecast['latest_actual_revenue'] / 1_000_000_000:.3f}B"
)

if company_forecast["status"] == "forward_looking":

    st.success(
        "The forecast period is ahead of the current date. "
        "This is a one-quarter-ahead model estimate, not a "
        "guaranteed result."
    )

else:

    st.warning(
        "STALE DATA: this forecast period has already elapsed. "
        "Do not interpret this as a current forward-looking estimate. "
        "Refresh SEC data and rerun preprocessing and modelling."
    )


st.caption(
    "The selected model is the lowest-MAPE model in the latest chronological "
    "holdout comparison. Forecasts are experimental estimates based on "
    "historical quarterly revenue, not company guidance."
)


st.divider()

st.header("Model Interpretation")

if interpretation_path.exists():

    interpretation = pd.read_csv(interpretation_path)

    company_interpretation = interpretation[
        interpretation["ticker"] == ticker
    ]

    if not company_interpretation.empty:

        interpretation_model = st.selectbox(
            "Interpretation model",
            sorted(company_interpretation["model"].unique()),
        )

        feature_data = company_interpretation[
            company_interpretation["model"] == interpretation_model
        ].sort_values("importance")

        importance_chart = px.bar(
            feature_data,
            x="importance",
            y="feature",
            orientation="h",
            title=f"{interpretation_model} — Feature Analysis",
            labels={
                "importance": "Coefficient / Importance",
                "feature": "Feature",
            },
        )

        st.plotly_chart(
            importance_chart,
            use_container_width=True,
        )

        if interpretation_model == "Linear Regression":
            st.caption(
                "Coefficients indicate the direction and magnitude "
                "of the fitted linear relationship, conditional on "
                "the other features. Their scales differ."
            )
        else:
            st.caption(
                "Random Forest feature importance measures how much "
                "each feature contributes to the model's tree-based "
                "splits. It does not establish causation."
            )

else:
    st.info(
        "Run the interpretation script to generate feature analysis."
    )


st.divider()

st.header("Download Results")

st.download_button(
    "Download model comparison",
    data=company_metrics.to_csv(index=False),
    file_name=f"{ticker}_model_comparison.csv",
    mime="text/csv",
)

st.download_button(
    "Download test predictions",
    data=company_predictions.to_csv(index=False),
    file_name=f"{ticker}_test_predictions.csv",
    mime="text/csv",
)

st.download_button(
    "Download revenue forecast",
    data=company_forecast.to_frame().to_csv(),
    file_name=f"{ticker}_revenue_forecast.csv",
    mime="text/csv",
)
