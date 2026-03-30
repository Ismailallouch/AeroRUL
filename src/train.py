"""
Training pipeline for LSTM-based RUL prediction.
Use this on Kaggle (GPU) or locally if GPU is available.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import joblib
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

from config import Config
from src.data_loader import load_cmapss
from src.preprocessing import (
    add_rul, scale_features, build_sequences, build_test_sequences
)
from src.model import build_lstm_model
from src.evaluation import calculate_metrics, print_metrics
from src.visualize import (
    plot_training_history, plot_predictions,
    plot_error_distribution, plot_rul_distribution
)

logger = logging.getLogger(__name__)


def train():
    """Execute the full training pipeline."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S"
    )
    Config.set_seed()
    Config.create_dirs()

    print("\n" + "=" * 60)
    print("   RUL PREDICTION — TRAINING PIPELINE")
    print(f"   Dataset: NASA C-MAPSS {Config.SUBSET}")
    print("=" * 60 + "\n")

    # ── 1. Load Data ──────────────────────────────────────────────────
    logger.info("Step 1/6 — Loading data...")
    train_df, test_df, rul_df = load_cmapss(
        Config.DATA_DIR, Config.SUBSET, Config.COL_NAMES
    )

    # ── 2. Compute RUL ───────────────────────────────────────────────
    logger.info("Step 2/6 — Computing RUL labels...")
    train_df = add_rul(train_df, clip=Config.RUL_CLIP)

    # ── 3. Scaling ───────────────────────────────────────────────────
    logger.info("Step 3/6 — Scaling features...")
    train_df, test_df, scaler = scale_features(
        train_df, test_df, Config.FEATURE_COLS
    )
    joblib.dump(scaler, Config.SCALER_PATH)

    plot_rul_distribution(train_df, Config.PLOT_DIR)

    # ── 4. Generate Sequences ────────────────────────────────────────
    logger.info("Step 4/6 — Generating sequences...")
    X_train, y_train = build_sequences(
        train_df, Config.SEQUENCE_LENGTH, Config.FEATURE_COLS
    )
    X_test = build_test_sequences(
        test_df, Config.SEQUENCE_LENGTH, Config.FEATURE_COLS
    )
    y_test = rul_df["RUL_true"].values.clip(max=Config.RUL_CLIP).astype(np.float32)

    # ── 5. Build & Train Model ───────────────────────────────────────
    logger.info("Step 5/6 — Building and training model...")
    model = build_lstm_model(
        seq_len=Config.SEQUENCE_LENGTH,
        n_features=len(Config.FEATURE_COLS),
        lstm_units=Config.LSTM_UNITS,
        dropout_rate=Config.DROPOUT_RATE,
        learning_rate=Config.LEARNING_RATE
    )
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=Config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=Config.REDUCE_LR_FACTOR,
            patience=Config.REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            Config.BEST_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=0
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=Config.VALIDATION_SPLIT,
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    plot_training_history(history, Config.PLOT_DIR)

    # ── 6. Evaluate ──────────────────────────────────────────────────
    logger.info("Step 6/6 — Evaluating on test set...")
    y_pred = model.predict(X_test, verbose=0).flatten()
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics(metrics)

    plot_predictions(y_test, y_pred, Config.PLOT_DIR)
    plot_error_distribution(y_test, y_pred, Config.PLOT_DIR)

    print(f"\nModel saved to: {Config.BEST_MODEL_PATH}")
    print(f"Plots saved to: {Config.PLOT_DIR}\n")
    return metrics


if __name__ == "__main__":
    train()
