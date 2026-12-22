
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    Attention,
    GlobalAveragePooling1D,
    Reshape
)

from tensorflow.keras.callbacks import EarlyStopping


def build_attention_model(lookback=24, n_features=5, horizon=6):

    inputs = Input(shape=(lookback, n_features))

    lstm_output = LSTM(
        64,
        return_sequences=True
    )(inputs)

    attention_output = Attention()(
        [lstm_output, lstm_output]
    )

    pooled = GlobalAveragePooling1D()(attention_output)

    dropout = Dropout(0.2)(pooled)

    dense = Dense(32, activation="relu")(dropout)

    output = Dense(horizon)(dense)

    output = Reshape((horizon, 1))(output)

    model = Model(inputs=inputs, outputs=output)

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    return model


def train_attention_model(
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


def save_attention_model(model, save_path):

    model.save(save_path)


def load_attention_model(model_path):

    return tf.keras.models.load_model(model_path)
