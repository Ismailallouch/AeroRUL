"""
Preprocessing pipeline for RUL prediction.
Matches the exact Kaggle notebook preprocessing.
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


def add_rul(df: pd.DataFrame, clip: int = 125) -> pd.DataFrame:
    """
    Compute piece-wise linear RUL for training data.

    RUL = max_cycle - current_cycle, clipped at `clip`.
    """
    max_cyc = df.groupby("unit_id")["cycle"].transform("max")
    df["RUL"] = (max_cyc - df["cycle"]).clip(upper=clip)
    logger.info("RUL computed — clipped at %d", clip)
    return df


def scale_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """
    Normalize features to [0, 1] using MinMaxScaler.
    Fit on training data only (no data leakage).
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    logger.info("Features scaled to [0, 1] — %d columns", len(feature_cols))
    return train_df, test_df, scaler


def build_sequences(
    df: pd.DataFrame,
    seq_len: int,
    feature_cols: List[str],
    label_col: str = "RUL"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sliding-window sequences for training.

    For each engine, creates overlapping windows of `seq_len` cycles.
    Target is the RUL at the last timestep of each window.

    Returns
    -------
    X : np.ndarray, shape (n_samples, seq_len, n_features)
    y : np.ndarray, shape (n_samples,)
    """
    X, y = [], []
    for uid in df["unit_id"].unique():
        unit = df[df["unit_id"] == uid].reset_index(drop=True)
        features = unit[feature_cols].values
        labels = unit[label_col].values

        for i in range(seq_len, len(unit) + 1):
            X.append(features[i - seq_len: i])
            y.append(labels[i - 1])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    logger.info("Training sequences: %s, targets: %s", X.shape, y.shape)
    return X, y


def build_test_sequences(
    df: pd.DataFrame,
    seq_len: int,
    feature_cols: List[str]
) -> np.ndarray:
    """
    Build test sequences — last `seq_len` cycles per engine.

    If an engine has fewer than `seq_len` cycles, zero-pad at the start.

    Returns
    -------
    X : np.ndarray, shape (n_engines, seq_len, n_features)
    """
    X = []
    for uid in df["unit_id"].unique():
        unit = df[df["unit_id"] == uid][feature_cols].values

        if len(unit) < seq_len:
            pad = np.zeros((seq_len - len(unit), len(feature_cols)))
            unit = np.vstack([pad, unit])
            logger.warning(
                "Unit %d: only %d cycles, padded to %d",
                uid, len(unit), seq_len
            )

        X.append(unit[-seq_len:])

    X = np.array(X, dtype=np.float32)
    logger.info("Test sequences: %s", X.shape)
    return X