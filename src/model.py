"""
LSTM model definition and loading utilities for RUL prediction.
Architecture matches the Kaggle-trained model exactly.
"""

import os
import logging
from typing import Tuple

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam

logger = logging.getLogger(__name__)


def build_lstm_model(
    seq_len: int,
    n_features: int,
    lstm_units: Tuple[int, int] = (128, 64),
    dropout_rate: float = 0.2,
    learning_rate: float = 0.001
) -> Sequential:
    """
    Build stacked LSTM model with BatchNorm and Dropout.

    Architecture:
        LSTM(128) → BN → Dropout(0.2)
        → LSTM(64) → BN → Dropout(0.2)
        → Dense(32, relu) → Dense(1, linear)
    """
    model = Sequential([
        LSTM(
            lstm_units[0],
            input_shape=(seq_len, n_features),
            return_sequences=True
        ),
        BatchNormalization(),
        Dropout(dropout_rate),

        LSTM(lstm_units[1], return_sequences=False),
        BatchNormalization(),
        Dropout(dropout_rate),

        Dense(32, activation="relu"),
        Dense(1, activation="linear", name="rul_output")
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"]
    )

    logger.info("Model built — %d parameters", model.count_params())
    return model


def load_trained_model(model_path: str) -> tf.keras.Model:
    """
    Load a pre-trained Keras model from disk.

    Uses compile=False to avoid deserialization issues between
    different Keras versions (Kaggle GPU vs local CPU).
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    model.compile(loss="mse", optimizer="adam", metrics=["mae"])
    logger.info("Model loaded from %s", model_path)
    return model