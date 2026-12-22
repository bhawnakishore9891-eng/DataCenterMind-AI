
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(actual, predicted):
    """Calculate MAE and RMSE."""

    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse)
    }


def compare_models(results):
    """Create a model comparison table."""

    comparison_df = pd.DataFrame(results)

    return comparison_df


def save_metrics(results, save_path):
    """Save evaluation results to CSV."""

    comparison_df = pd.DataFrame(results)

    comparison_df.to_csv(
        save_path,
        index=False
    )

    return comparison_df
