"""
Inference pipeline — predict RUL using the Kaggle-trained model.
No training needed: loads data, preprocesses, predicts, evaluates, visualizes.
"""

import sys
import os
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import Config
from src.data_loader import load_cmapss
from src.preprocessing import scale_features, build_test_sequences
from src.model import load_trained_model
from src.evaluation import calculate_metrics, print_metrics
from src.visualize import plot_predictions, plot_error_distribution

logger = logging.getLogger(__name__)


def predict():
    """Run inference using the pre-trained Kaggle model."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S"
    )
    Config.set_seed()
    Config.create_dirs()

    print("\n" + "=" * 60)
    print("   RUL PREDICTION — INFERENCE")
    print(f"   Dataset: NASA C-MAPSS {Config.SUBSET}")
    print("=" * 60 + "\n")

    # ── Load Data ─────────────────────────────────────────────────────
    train_df, test_df, rul_df = load_cmapss(
        Config.DATA_DIR, Config.SUBSET, Config.COL_NAMES
    )

    # ── Scale features (fit on train, transform test) ─────────────────
    train_df, test_df, scaler = scale_features(
        train_df, test_df, Config.FEATURE_COLS
    )

    # ── Generate test sequences ───────────────────────────────────────
    X_test = build_test_sequences(
        test_df, Config.SEQUENCE_LENGTH, Config.FEATURE_COLS
    )
    y_test = rul_df["RUL_true"].values.clip(max=Config.RUL_CLIP).astype(np.float32)

    # ── Load Model & Predict ──────────────────────────────────────────
    model = load_trained_model(Config.BEST_MODEL_PATH)
    y_pred = model.predict(X_test, verbose=0).flatten()

    # ── Evaluate ──────────────────────────────────────────────────────
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics(metrics)

    # ── Visualize ─────────────────────────────────────────────────────
    plot_predictions(y_test, y_pred, Config.PLOT_DIR)
    plot_error_distribution(y_test, y_pred, Config.PLOT_DIR)

    print(f"Plots saved to: {Config.PLOT_DIR}\n")
    return metrics


if __name__ == "__main__":
    predict()
