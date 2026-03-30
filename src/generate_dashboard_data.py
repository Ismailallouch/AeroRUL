"""
Generate dashboard data — runs predictions and exports enriched JSON for the web dashboard.
"""

import sys
import os
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config import Config
from src.data_loader import load_cmapss
from src.preprocessing import add_rul, scale_features, build_test_sequences
from src.model import load_trained_model
from src.evaluation import calculate_metrics

logger = logging.getLogger(__name__)


def generate_dashboard_data():
    """Generate all data needed for the web dashboard."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S"
    )
    Config.set_seed()

    # ── Load & preprocess ─────────────────────────────────────────────
    train_df, test_df, rul_df = load_cmapss(
        Config.DATA_DIR, Config.SUBSET, Config.COL_NAMES
    )

    raw_train = train_df.copy()
    train_with_rul = add_rul(raw_train.copy(), clip=Config.RUL_CLIP)

    train_df, test_df, scaler = scale_features(
        train_df, test_df, Config.FEATURE_COLS
    )

    X_test = build_test_sequences(
        test_df, Config.SEQUENCE_LENGTH, Config.FEATURE_COLS
    )
    y_test = rul_df["RUL_true"].values.clip(max=Config.RUL_CLIP).astype(np.float32)

    # ── Predict ───────────────────────────────────────────────────────
    model = load_trained_model(Config.BEST_MODEL_PATH)
    y_pred = model.predict(X_test, verbose=0).flatten()

    # ── Metrics ───────────────────────────────────────────────────────
    metrics = calculate_metrics(y_test, y_pred)

    # ── Engine Health Classification ──────────────────────────────────
    engine_health = []
    for i in range(len(y_pred)):
        pred_rul = float(y_pred[i])
        actual_rul = float(y_test[i])
        error = pred_rul - actual_rul

        if pred_rul <= 15:
            status = "critical"
        elif pred_rul <= 40:
            status = "warning"
        elif pred_rul <= 80:
            status = "monitor"
        else:
            status = "healthy"

        engine_health.append({
            "id": i + 1,
            "predicted": round(pred_rul, 1),
            "actual": round(actual_rul, 1),
            "error": round(error, 1),
            "abs_error": round(abs(error), 1),
            "status": status,
        })

    # Count by status
    status_counts = {}
    for eh in engine_health:
        s = eh["status"]
        status_counts[s] = status_counts.get(s, 0) + 1

    # ── Sensor correlations with RUL ──────────────────────────────────
    correlations = {}
    for col in Config.FEATURE_COLS:
        corr = float(train_with_rul[col].corr(train_with_rul["RUL"]))
        correlations[col] = round(corr, 4)

    # ── Sensor degradation for sample engines ─────────────────────────
    sample_engines = [1, 2, 3, 4, 5]
    sensor_data = {}
    for uid in sample_engines:
        engine = raw_train[raw_train["unit_id"] == uid]
        sensor_data[str(uid)] = {
            "cycles": engine["cycle"].tolist(),
            "sensors": {
                col: engine[col].tolist()
                for col in Config.FEATURE_COLS
            }
        }

    # ── Engine lifetime distribution ──────────────────────────────────
    max_cycles = raw_train.groupby("unit_id")["cycle"].max()

    # ── Assemble ──────────────────────────────────────────────────────
    dashboard = {
        "metrics": metrics,
        "predictions": {
            "actual": y_test.tolist(),
            "predicted": [round(float(v), 2) for v in y_pred],
            "errors": [round(float(p - a), 2) for a, p in zip(y_test, y_pred)],
            "n_engines": int(len(y_test)),
        },
        "engine_health": engine_health,
        "status_counts": status_counts,
        "correlations": correlations,
        "sensor_data": sensor_data,
        "rul_distribution": max_cycles.tolist(),
        "config": {
            "subset": Config.SUBSET,
            "sequence_length": Config.SEQUENCE_LENGTH,
            "rul_clip": Config.RUL_CLIP,
            "n_features": len(Config.FEATURE_COLS),
            "features": Config.FEATURE_COLS,
            "lstm_units": list(Config.LSTM_UNITS),
            "dropout_rate": Config.DROPOUT_RATE,
        }
    }

    dashboard_dir = os.path.join(Config.BASE_DIR, "dashboard")
    os.makedirs(dashboard_dir, exist_ok=True)
    output_path = os.path.join(dashboard_dir, "data.json")

    with open(output_path, "w") as f:
        json.dump(dashboard, f, indent=2)

    logger.info("Dashboard data saved to %s", output_path)
    return output_path


if __name__ == "__main__":
    generate_dashboard_data()
