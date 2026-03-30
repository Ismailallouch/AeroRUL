"""
Data loading utilities for NASA C-MAPSS dataset.
"""

import os
import logging
import pandas as pd
from typing import Tuple

logger = logging.getLogger(__name__)


def load_cmapss(
    data_dir: str,
    subset: str,
    col_names: list
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, test, and RUL data for a C-MAPSS subset.

    Parameters
    ----------
    data_dir : str
        Path to the CMaps directory.
    subset : str
        Dataset subset (e.g., 'FD001').
    col_names : list
        Column names for the data files.

    Returns
    -------
    train_df, test_df, rul_df
    """
    train_path = os.path.join(data_dir, f"train_{subset}.txt")
    test_path = os.path.join(data_dir, f"test_{subset}.txt")
    rul_path = os.path.join(data_dir, f"RUL_{subset}.txt")

    for path in [train_path, test_path, rul_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Data file not found: {path}")

    train_df = pd.read_csv(
        train_path, sep=r"\s+", header=None, names=col_names
    )
    test_df = pd.read_csv(
        test_path, sep=r"\s+", header=None, names=col_names
    )
    rul_df = pd.read_csv(
        rul_path, sep=r"\s+", header=None, names=["RUL_true"]
    )

    logger.info(
        "Loaded %s — Train: %s, Test: %s, RUL: %s",
        subset, train_df.shape, test_df.shape, rul_df.shape
    )
    logger.info(
        "Engines — Train: %d, Test: %d",
        train_df["unit_id"].nunique(),
        test_df["unit_id"].nunique()
    )
    return train_df, test_df, rul_df