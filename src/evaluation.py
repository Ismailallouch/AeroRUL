"""
Evaluation metrics for RUL prediction.
Includes standard regression metrics and the NASA asymmetric scoring function.
"""

import logging
from typing import Dict

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth RUL values.
    y_pred : np.ndarray
        Predicted RUL values.

    Returns
    -------
    dict
        Dictionary with RMSE, MAE, R2, and NASA Score.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    metrics = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA_Score": float(nasa_scoring_function(y_true, y_pred)),
    }
    return metrics


def nasa_scoring_function(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the NASA asymmetric scoring function.

    This metric penalizes late predictions (overestimation) more heavily
    than early predictions (underestimation), reflecting the real-world
    cost asymmetry in predictive maintenance.

    Formula:
        d = y_pred - y_true
        if d < 0 (early):  score += exp(-d/13) - 1
        if d >= 0 (late):  score += exp(d/10) - 1

    Parameters
    ----------
    y_true : np.ndarray
    y_pred : np.ndarray

    Returns
    -------
    float
        Total NASA score (lower is better).
    """
    d = np.asarray(y_pred).flatten() - np.asarray(y_true).flatten()
    score = np.where(
        d < 0,
        np.exp(-d / 13.0) - 1,
        np.exp(d / 10.0) - 1
    )
    return float(np.sum(score))


def print_metrics(metrics: Dict[str, float]) -> None:
    """Print formatted evaluation metrics."""
    print("\n" + "=" * 50)
    print("           EVALUATION RESULTS")
    print("=" * 50)
    print(f"  RMSE        : {metrics['RMSE']:.4f}")
    print(f"  MAE         : {metrics['MAE']:.4f}")
    print(f"  R² Score    : {metrics['R2']:.4f}")
    print(f"  NASA Score  : {metrics['NASA_Score']:.2f}")
    print("=" * 50 + "\n")