
import sys
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PROJECT ROOT PATH
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import load_dataset
from src.evaluation import calculate_metrics

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DataCenterMind AI",
    page_icon="🖥️",
    layout="wide"
)

st.title("🖥️ DataCenterMind AI")
st.subheader("Data Center Workload, Energy & Thermal Forecasting")

st.markdown("""
Monitor historical data center performance and explore
forecasting model results using statistical and deep learning models.
""")

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = str(ROOT_DIR)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "datacenter_cleaned.csv"
)

METRICS_PATH = os.path.join(
    BASE_DIR, "results", "metrics", "final_model_findings.csv"
)

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    return load_dataset(DATA_PATH)


@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH)


try:

    df = load_data()
    metrics = load_metrics()

    df["Time"] = pd.to_datetime(df["Time"])

    # --------------------------------------------------
    # SIDEBAR CONTROLS
    # --------------------------------------------------

    st.sidebar.header("Dashboard Controls")

    selected_segment = st.sidebar.selectbox(
        "Select Data Segment",
        sorted(df["Segment_ID"].unique())
    )

    filtered_df = df[
        df["Segment_ID"] == selected_segment
    ]

    # --------------------------------------------------
    # DATA CENTER OVERVIEW
    # --------------------------------------------------

    st.markdown("### 📊 Data Center Overview")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Records",
            f"{len(filtered_df):,}"
        )

    with col2:
        st.metric(
            "Average CPU Load",
            f"{filtered_df['CPU_Load'].mean():.2f}%"
        )

    with col3:
        st.metric(
            "Average Power",
            f"{filtered_df['Power'].mean():.2f}"
        )

    with col4:
        st.metric(
            "CPU 1 Temperature",
            f"{filtered_df['CPU1_Temperature'].mean():.2f}"
        )

    with col5:
        st.metric(
            "CPU 2 Temperature",
            f"{filtered_df['CPU2_Temperature'].mean():.2f}"
        )

    st.divider()

    # --------------------------------------------------
    # HISTORICAL PERFORMANCE
    # --------------------------------------------------

    st.markdown("### 📈 Historical Performance")

    parameter = st.selectbox(
        "Select Parameter",
        [
            "CPU_Load",
            "Power",
            "Inlet_Temperature",
            "CPU1_Temperature",
            "CPU2_Temperature"
        ]
    )

    fig = px.line(
        filtered_df,
        x="Time",
        y=parameter,
        title=f"{parameter} Over Time"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # MODEL PERFORMANCE COMPARISON
    # --------------------------------------------------

    st.markdown("### 🤖 Model Performance Comparison")

    st.dataframe(
        metrics,
        use_container_width=True
    )

    st.caption(
        "Note: Model metrics use different evaluation strategies. "
        "Compare models within their respective evaluation groups."
    )

    # --------------------------------------------------
    # MODEL ERROR COMPARISON
    # --------------------------------------------------

    st.markdown("### 📉 Model Error Comparison")

    error_parameter = st.selectbox(
        "Select Error Metric",
        ["MAE", "RMSE"]
    )

    error_fig = px.bar(
        metrics,
        x="Model",
        y=error_parameter,
        color="Model",
        title=f"Model Comparison - {error_parameter}"
    )

    st.plotly_chart(
        error_fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # STATISTICAL FORECAST
    # --------------------------------------------------

    st.divider()

    st.markdown("### 🔮 Actual vs Predicted Power Forecast")

    forecast_model = st.selectbox(
        "Select Statistical Forecasting Model",
        ["ARIMA", "SARIMA"]
    )

    if forecast_model == "ARIMA":

        forecast_path = os.path.join(
            BASE_DIR,
            "results",
            "metrics",
            "arima_predictions.csv"
        )

        forecast_type = "Rolling 6-step forecast"

    else:

        forecast_path = os.path.join(
            BASE_DIR,
            "results",
            "metrics",
            "sarima_predictions.csv"
        )

        forecast_type = "Fixed-origin forecast"

    forecast_df = pd.read_csv(forecast_path)

    forecast_df["Time"] = pd.to_datetime(
        forecast_df["Time"]
    )

    forecast_fig = px.line(
        forecast_df,
        x="Time",
        y=["Actual_Power", "Predicted_Power"],
        title=f"{forecast_model} - Actual vs Predicted Power"
    )

    forecast_fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Power",
        hovermode="x unified"
    )

    st.plotly_chart(
        forecast_fig,
        use_container_width=True
    )

    st.download_button(
        label="Download Statistical Forecast CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="datacentermind_statistical_forecast.csv",
        mime="text/csv"
    )

    st.caption(
        f"Forecast method: {forecast_type}"
    )

    # --------------------------------------------------
    # DEEP LEARNING FORECAST
    # --------------------------------------------------

    st.divider()

    st.markdown("### 🧠 Deep Learning Forecast Comparison")

    dl_model = st.selectbox(
        "Select Deep Learning Model",
        ["Baseline LSTM", "LSTM with Attention"],
        key="dl_model"
    )

    if dl_model == "Baseline LSTM":

        dl_path = os.path.join(
            BASE_DIR,
            "results",
            "metrics",
            "lstm_predictions.csv"
        )

    else:

        dl_path = os.path.join(
            BASE_DIR,
            "results",
            "metrics",
            "lstm_attention_predictions.csv"
        )

    dl_df = pd.read_csv(dl_path)

    dl_df["Time"] = pd.to_datetime(
        dl_df["Time"]
    )

    dl_fig = px.line(
        dl_df,
        x="Time",
        y=["Actual_Power", "Predicted_Power"],
        title=f"{dl_model} - Actual vs Predicted Power"
    )

    dl_fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Power",
        hovermode="x unified"
    )

    st.plotly_chart(
        dl_fig,
        use_container_width=True
    )

    st.download_button(
        label="Download Deep Learning Forecast CSV",
        data=dl_df.to_csv(index=False).encode("utf-8"),
        file_name="datacentermind_lstm_forecast.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # SUCCESS MESSAGE
    # --------------------------------------------------

    st.success(
        "DataCenterMind AI Dashboard loaded successfully!"
    )

except Exception as e:

    st.error(
        f"Dashboard Error: {e}"
    )
