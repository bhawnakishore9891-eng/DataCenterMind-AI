
from statsmodels.tsa.arima.model import ARIMA
import joblib
import os


def build_arima_model(order=(2, 1, 2)):
    """Create an ARIMA model."""

    return ARIMA


def train_arima_model(train_data, order=(2, 1, 2)):
    """Train ARIMA model."""

    model = ARIMA(train_data, order=order)
    fitted_model = model.fit()

    return fitted_model


def forecast_arima(fitted_model, steps=6):
    """Generate future predictions."""

    predictions = fitted_model.forecast(steps=steps)

    return predictions


def save_arima_model(model, save_path):
    """Save trained ARIMA model."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)


def load_arima_model(model_path):
    """Load saved ARIMA model."""

    return joblib.load(model_path)
