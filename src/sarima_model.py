
from statsmodels.tsa.statespace.sarimax import SARIMAX
import joblib
import os


def train_sarima_model(
    train_data,
    order=(1, 1, 1),
    seasonal_order=(1, 0, 0, 144)
):
    """Train SARIMA model."""

    model = SARIMAX(
        train_data,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    return fitted_model


def forecast_sarima(fitted_model, steps=6):
    """Generate future predictions."""

    predictions = fitted_model.forecast(steps=steps)

    return predictions


def save_sarima_model(model, save_path):
    """Save trained SARIMA model."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)


def load_sarima_model(model_path):
    """Load saved SARIMA model."""

    return joblib.load(model_path)
