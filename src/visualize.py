"""
Professional visualization module for RUL prediction.
Generates publication-quality plots for EDA, training, and evaluation.
"""

import os
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

# ── Global Style ──────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 150,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.titleweight": "bold",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})

# Color palette
COLORS = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "success": "#059669",
    "danger": "#DC2626",
    "warning": "#D97706",
    "info": "#0891B2",
}


def plot_sensor_data(df: pd.DataFrame, unit_id: int, save_dir: str) -> None:
    """
    Plot all sensor readings for a specific engine unit.

    Parameters
    ----------
    df : pd.DataFrame
        Data with sensor columns and 'unit_nr', 'time_cycles'.
    unit_id : int
        Engine unit number to plot.
    save_dir : str
        Directory to save the plot.
    """
    unit_data = df[df["unit_nr"] == unit_id]
    sensor_cols = [c for c in df.columns if c.startswith("s_")]

    n_sensors = len(sensor_cols)
    n_cols = 4
    n_rows = (n_sensors + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(sensor_cols):
        axes[i].plot(
            unit_data["time_cycles"], unit_data[col],
            linewidth=0.8, color=COLORS["primary"]
        )
        axes[i].set_title(col, fontsize=10)
        axes[i].tick_params(labelsize=8)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        f"Sensor Readings — Engine Unit {unit_id}",
        fontsize=16, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    path = os.path.join(save_dir, "sensor_data.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_rul_distribution(df: pd.DataFrame, save_dir: str) -> None:
    """Plot the distribution of RUL values in the training set."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(
        df["RUL"], bins=50, color=COLORS["primary"],
        edgecolor="white", alpha=0.85
    )
    axes[0].set_xlabel("RUL (cycles)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("RUL Distribution (Training Set)")
    axes[0].axvline(
        df["RUL"].median(), color=COLORS["danger"],
        linestyle="--", linewidth=2, label=f'Median: {df["RUL"].median():.0f}'
    )
    axes[0].legend()

    # RUL per engine
    rul_per_engine = df.groupby("unit_nr")["RUL"].max().sort_values()
    axes[1].barh(
        range(len(rul_per_engine)), rul_per_engine.values,
        color=COLORS["info"], alpha=0.8
    )
    axes[1].set_xlabel("Max RUL (cycles)")
    axes[1].set_ylabel("Engine Unit (sorted)")
    axes[1].set_title("Max RUL per Engine Unit")

    plt.tight_layout()
    path = os.path.join(save_dir, "rul_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_training_history(history, save_dir: str) -> None:
    """
    Plot training and validation loss curves.

    Parameters
    ----------
    history : tf.keras.callbacks.History
        Training history object.
    save_dir : str
        Directory to save the plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history.history["loss"]) + 1)

    # Loss
    axes[0].plot(
        epochs, history.history["loss"],
        label="Train Loss", color=COLORS["primary"], linewidth=2
    )
    axes[0].plot(
        epochs, history.history["val_loss"],
        label="Val Loss", color=COLORS["danger"], linewidth=2
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    # MAE
    axes[1].plot(
        epochs, history.history["mae"],
        label="Train MAE", color=COLORS["primary"], linewidth=2
    )
    axes[1].plot(
        epochs, history.history["val_mae"],
        label="Val MAE", color=COLORS["danger"], linewidth=2
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Training & Validation MAE")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, save_dir: str
) -> None:
    """
    Plot predicted vs actual RUL values.

    Parameters
    ----------
    y_true : np.ndarray
    y_pred : np.ndarray
    save_dir : str
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter plot
    axes[0].scatter(
        y_true, y_pred, alpha=0.5, s=30,
        color=COLORS["primary"], edgecolor="white", linewidth=0.3
    )
    max_val = max(np.max(y_true), np.max(y_pred)) * 1.1
    axes[0].plot(
        [0, max_val], [0, max_val],
        "--", color=COLORS["danger"], linewidth=2, label="Perfect"
    )
    axes[0].set_xlabel("Actual RUL")
    axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title("Predicted vs Actual RUL")
    axes[0].legend()
    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)

    # Bar comparison
    engine_ids = range(1, len(y_true) + 1)
    width = 0.35
    x = np.arange(len(y_true))
    axes[1].bar(
        x - width / 2, y_true, width,
        label="Actual", color=COLORS["primary"], alpha=0.8
    )
    axes[1].bar(
        x + width / 2, y_pred, width,
        label="Predicted", color=COLORS["danger"], alpha=0.8
    )
    axes[1].set_xlabel("Engine Unit")
    axes[1].set_ylabel("RUL (cycles)")
    axes[1].set_title("RUL: Actual vs Predicted per Engine")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "predictions.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_error_distribution(
    y_true: np.ndarray, y_pred: np.ndarray, save_dir: str
) -> None:
    """Plot the distribution of prediction errors."""
    errors = np.asarray(y_pred).flatten() - np.asarray(y_true).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram of errors
    axes[0].hist(
        errors, bins=30, color=COLORS["secondary"],
        edgecolor="white", alpha=0.85
    )
    axes[0].axvline(0, color=COLORS["danger"], linestyle="--", linewidth=2)
    axes[0].axvline(
        np.mean(errors), color=COLORS["warning"],
        linestyle="-", linewidth=2, label=f"Mean: {np.mean(errors):.2f}"
    )
    axes[0].set_xlabel("Prediction Error (Pred - Actual)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Error Distribution")
    axes[0].legend()

    # Residual plot
    axes[1].scatter(
        y_true, errors, alpha=0.5, s=30,
        color=COLORS["secondary"], edgecolor="white", linewidth=0.3
    )
    axes[1].axhline(0, color=COLORS["danger"], linestyle="--", linewidth=2)
    axes[1].set_xlabel("Actual RUL")
    axes[1].set_ylabel("Residual (Pred - Actual)")
    axes[1].set_title("Residual Plot")

    plt.tight_layout()
    path = os.path.join(save_dir, "error_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved: %s", path)
