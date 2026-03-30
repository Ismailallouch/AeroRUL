"""
Centralized configuration for RUL Prediction project.
All hyperparameters, paths, and feature definitions in one place.
Matches the exact Kaggle notebook configuration.
"""

import os
import numpy as np
import tensorflow as tf


class Config:
    """Configuration class for the RUL prediction pipeline."""

    # ── Reproducibility ──────────────────────────────────────────────
    SEED = 42

    # ── Paths ────────────────────────────────────────────────────────
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data", "CMaps")
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

    # ── Dataset ──────────────────────────────────────────────────────
    SUBSET = "FD001"
    TRAIN_FILE = f"train_{SUBSET}.txt"
    TEST_FILE = f"test_{SUBSET}.txt"
    RUL_FILE = f"RUL_{SUBSET}.txt"

    # ── Column names (C-MAPSS standard) ──────────────────────────────
    COL_NAMES = (
        ["unit_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"s{i}" for i in range(1, 22)]
    )

    # ── Feature engineering ──────────────────────────────────────────
    # Constant sensors in FD001 (zero variance)
    CONSTANT_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
    SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
    DROP_COLS = CONSTANT_SENSORS + SETTING_COLS

    # Final 14 features used by the model
    FEATURE_COLS = [
        "s2", "s3", "s4", "s7", "s8", "s9", "s11",
        "s12", "s13", "s14", "s15", "s17", "s20", "s21"
    ]

    # ── Preprocessing ────────────────────────────────────────────────
    SEQUENCE_LENGTH = 30
    RUL_CLIP = 125

    # ── Model architecture ───────────────────────────────────────────
    LSTM_UNITS = (128, 64)
    DENSE_UNITS = 32
    DROPOUT_RATE = 0.2

    # ── Training ─────────────────────────────────────────────────────
    EPOCHS = 100
    BATCH_SIZE = 256
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2

    # Callbacks
    EARLY_STOPPING_PATIENCE = 15
    REDUCE_LR_PATIENCE = 7
    REDUCE_LR_FACTOR = 0.5

    # ── Model save paths ─────────────────────────────────────────────
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, "lstm_rul_fd001.h5")
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

    @classmethod
    def set_seed(cls):
        """Set random seeds for reproducibility."""
        np.random.seed(cls.SEED)
        tf.random.set_seed(cls.SEED)
        os.environ["PYTHONHASHSEED"] = str(cls.SEED)

    @classmethod
    def create_dirs(cls):
        """Create output directories if they don't exist."""
        os.makedirs(cls.MODEL_DIR, exist_ok=True)
        os.makedirs(cls.PLOT_DIR, exist_ok=True)
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
