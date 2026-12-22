
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import MinMaxScaler


def load_dataset(file_path):
    """Load and prepare the cleaned data."""

    df = pd.read_csv(file_path)
    df["Time"] = pd.to_datetime(df["Time"])

    df = df.sort_values(
        ["Segment_ID", "Time"]
    ).reset_index(drop=True)

    return df


def split_data(df, train_ratio=0.70, val_ratio=0.15):
    """Chronologically split each segment."""

    train_parts = []
    val_parts = []
    test_parts = []

    for segment_id in sorted(df["Segment_ID"].unique()):

        segment = df[df["Segment_ID"] == segment_id]

        n = len(segment)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train_parts.append(segment.iloc[:train_end])
        val_parts.append(segment.iloc[train_end:val_end])
        test_parts.append(segment.iloc[val_end:])

    train = pd.concat(train_parts)
    val = pd.concat(val_parts)
    test = pd.concat(test_parts)

    return train, val, test


def scale_data(train, val, test, features, target, save_dir):
    """Scale features and target using training data only."""

    os.makedirs(save_dir, exist_ok=True)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    X_train = feature_scaler.fit_transform(train[features])
    X_val = feature_scaler.transform(val[features])
    X_test = feature_scaler.transform(test[features])

    y_train = target_scaler.fit_transform(train[[target]])
    y_val = target_scaler.transform(val[[target]])
    y_test = target_scaler.transform(test[[target]])

    joblib.dump(
        feature_scaler,
        os.path.join(save_dir, "feature_scaler.pkl")
    )

    joblib.dump(
        target_scaler,
        os.path.join(save_dir, "target_scaler.pkl")
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def create_sequences(data, lookback=24, horizon=6):
    """Create time-series input and output sequences."""

    X, y = [], []

    for i in range(len(data) - lookback - horizon + 1):

        X.append(data[i:i + lookback])

        y.append(
            data[i + lookback:i + lookback + horizon, -1]
        )

    return np.array(X), np.array(y)
