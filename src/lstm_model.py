
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    Reshape
)
from tensorflow.keras.callbacks import EarlyStopping


def build_lstm_model(lookback=24, n_features=5, horizon=6):

    model = Sequential([
        Input(shape=(lookback, n_features)),

        LSTM(64),

        Dropout(0.2),

        Dense(32, activation="relu"),

        Dense(horizon),

        Reshape((horizon, 1))
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    return model


def train_lstm_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=50,
    batch_size=32
):

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )

    return history


def save_lstm_model(model, save_path):

    model.save(save_path)


def load_lstm_model(model_path):

    return tf.keras.models.load_model(model_path)
