# DataCenterMind AI

### A Comparative Study of Statistical and Deep Learning Models for Data Center Workload, Energy and Thermal Forecasting

**Developed by:** Khushi Kishore

---

## Project Overview

DataCenterMind AI is a data-driven forecasting and visualization project designed to analyze data center workload, power consumption, and server temperature patterns.

The project implements and compares statistical forecasting techniques and deep learning architectures to study their predictive performance on historical data center workloads.

It also provides an interactive Streamlit dashboard for exploring historical trends, comparing model performance, and viewing forecasts.

## Problem Statement

Data centers consume significant amounts of electricity and generate heat during computing operations. Understanding workload, power consumption, and temperature patterns can help with monitoring, planning, and energy-efficiency analysis.

This project explores how statistical and deep learning models can be used to forecast these operational indicators using historical data.

## Key Objectives

- Analyze historical data center workload patterns.
- Study relationships between CPU workload, power consumption, and temperature.
- Develop statistical forecasting models.
- Implement LSTM-based deep learning models.
- Compare forecasting performance using evaluation metrics.
- Build an interactive dashboard for visualization and analysis.

## Models Implemented

### Statistical Forecasting

- ARIMA (AutoRegressive Integrated Moving Average)
- SARIMA (Seasonal AutoRegressive Integrated Moving Average)

### Deep Learning

- LSTM (Long Short-Term Memory)
- LSTM with Attention Mechanism

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Plotly |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Statistical Modeling | Statsmodels |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

## Dataset Information

**Dataset:** A Data-driven Analysis of a Cloud Data Center: Statistical Characterization of Workload, Energy and Temperature.

**Source:** Zenodo

**Dataset Link:** https://zenodo.org/records/10069402

The project uses historical server-level data, including CPU workload, power consumption, and temperature measurements.

The selected server time series was cleaned, duplicate timestamps were handled, and discontinuous time periods were separated into continuous segments to avoid inappropriate interpolation across long gaps.

**Note:** The original raw dataset is not included in this GitHub repository because of its large file size. Refer to the original dataset source to obtain it.

## Methodology

1. **Data Collection:** Obtain historical data center measurements from the research dataset.
2. **Data Cleaning:** Handle duplicate timestamps and missing time intervals.
3. **Exploratory Data Analysis:** Examine workload, power, and temperature patterns.
4. **Preprocessing:** Apply chronological data splitting and feature scaling.
5. **Sequence Generation:** Prepare time-series sequences using a 24-step lookback and a 6-step forecasting horizon.
6. **Model Development:** Train ARIMA, SARIMA, LSTM, and LSTM with Attention models.
7. **Evaluation:** Evaluate model predictions using MAE and RMSE.
8. **Visualization:** Present historical trends, forecasts, and model comparisons through Streamlit.

## Model Evaluation

The project uses the following evaluation metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Gives greater weight to larger prediction errors.

### Deep Learning Results

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| Baseline LSTM | 8.9552 | 17.6149 |
| LSTM with Attention | 10.1019 | 17.8147 |

**Observation:** In the current multi-segment evaluation, the baseline LSTM achieved lower MAE and RMSE than the LSTM with Attention.

Statistical model experiments are also included in the project. Their evaluation protocols differ, so their scores should not be directly ranked against the deep learning results without a common evaluation setup.

## Interactive Dashboard

The Streamlit dashboard provides:

- Historical data visualization.
- CPU workload statistics.
- Power consumption statistics.
- Server temperature indicators.
- ARIMA and SARIMA forecast visualization.
- LSTM and Attention forecast visualization.
- Model performance comparison.
- Forecast data downloads in CSV format.

## Project Structure

```text
DataCenterMind_AI/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── lstm_baseline.keras
│   ├── lstm_attention.keras
│   └── statistical model files
│
├── notebooks/
│   └── Jupyter notebooks
│
├── results/
│   ├── graphs/
│   └── metrics/
│
├── src/
│   └── Python source modules
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bhawnakishore9891-eng/DataCenterMind-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd DataCenterMind-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your default browser.

## Future Scope

- Real-time IoT sensor integration.
- Live data collection from data center environments.
- Advanced time-series forecasting architectures.
- Automated anomaly detection.
- Energy-efficiency analysis.
- Improved forecasting through common evaluation protocols.

## Project Limitations

- The current implementation uses historical research data rather than a live IoT sensor network.
- Forecasts are intended for analytical and planning purposes, not direct control of physical data center equipment.
- Model performance may vary across servers and time periods.

## Author

**Khushi Kishore**

AI & Data Science Enthusiast

GitHub: https://github.com/bhawnakishore9891-eng

---

*DataCenterMind AI — Exploring intelligent forecasting for data center workload, energy, and thermal analysis.*

## 📊 Dashboard Preview

![Dashboard](results/dashboard.png)

## 📸 Project Screenshots

![Screenshot 1](<results/Screenshot 2026-12-22 122941.png>)

![Screenshot 2](<results/Screenshot 2026-12-22 122959.png>)

![Screenshot 3](<results/Screenshot 2026-12-22 123030.png>)

![Screenshot 4](<results/Screenshot 2026-12-22 123040.png>)

![Screenshot 5](<results/Screenshot 2026-12-22 123050.png>)
