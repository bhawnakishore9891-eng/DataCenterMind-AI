
# DataCenterMind AI

### A Comparative Study of Statistical and Deep Learning Models for Data Center Workload, Energy and Thermal Forecasting

## Project Overview

DataCenterMind AI is an AI-powered forecasting and monitoring project designed to analyze data center workload, power consumption, and server temperature.

It compares statistical and deep learning forecasting techniques to understand their prediction performance.

## Objectives

- Analyze data center workload patterns.
- Forecast power consumption.
- Monitor server temperature trends.
- Compare statistical and deep learning models.
- Visualize actual vs predicted values through an interactive dashboard.

## Models Used

**Statistical Models**
- ARIMA
- SARIMA

**Deep Learning Models**
- LSTM
- LSTM with Attention Mechanism

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Plotly
- Scikit-learn
- TensorFlow / Keras
- Statsmodels
- Streamlit

## Dataset

Source: Zenodo

Dataset: A Data-driven Analysis of a Cloud Data Center: Statistical Characterization of Workload, Energy and Temperature.

https://zenodo.org/records/10069402

## Project Structure

```text
DataCenterMind_AI/
├── data/
├── notebooks/
├── models/
├── src/
├── dashboard/
├── results/
├── reports/
├── requirements.txt
└── README.md
```

## Model Evaluation

Models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The experiments show that the baseline LSTM performed better than LSTM with Attention in the current evaluation.

## Dashboard Features

- Historical data visualization
- CPU workload and power statistics
- Temperature indicators
- ARIMA and SARIMA forecast visualization
- LSTM and Attention forecast visualization
- Forecast CSV downloads

## How to Run

1. Clone or download the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run dashboard/app.py
```

## Future Scope

- Real-time IoT sensor integration.
- Live data collection.
- Advanced forecasting models.
- Automated anomaly detection.
- Energy efficiency analysis.

## Author

**Khushi Kishore**

AI & Data Science Project
