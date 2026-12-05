"""
utils.py
--------
Shared constants, logging setup, path helpers, and metric computation
utilities used across the divorce-prediction pipeline.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
CV_SPLITS: int = 5
CV_REPEATS: int = 2  # RepeatedStratifiedKFold repeats for the main model set

TARGET_COL: str = "divorced"
ID_COL: str = "marriage_id"

# Columns that leak the outcome and must NEVER be used as predictive features.
# See README / final report, section "Data leakage" for the full justification.
LEAKAGE_COLS = [
    "years_to_divorce",  # only populated (non-NaN) when divorced == 1: a direct
                         # encoding of the target -> perfect separability.
    "years_married",     # for divorced==1 rows this is IDENTICAL to
                         # years_to_divorce (100% match in this dataset) i.e. it
                         # is the post-hoc observed marriage duration, not
                         # information available at prediction time.
]

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

RAW_DATA_FILE = DATA_DIR / "marriage_longevity_master.csv"
DATA_DICT_FILE = DATA_DIR / "data_dictionary.csv"


def ensure_dirs() -> None:
    """Create the standard output directory tree if it does not exist."""
    for d in (DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str = "divorce_prediction") -> logging.Logger:
    """Return a module-level logger with a consistent, informative format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """True-negative rate: TN / (TN + FP)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute the full required metric set for a binary classifier.

    Parameters
    ----------
    y_true : array of true 0/1 labels
    y_pred : array of predicted 0/1 labels (thresholded at 0.5 unless caller
             has already applied a custom threshold)
    y_proba : array of predicted probability of the positive class (1 = divorced),
              required for ROC-AUC, PR-AUC, log loss, and Brier score.

    Returns
    -------
    dict of metric_name -> value (np.nan when the metric cannot be computed,
    e.g. only one class present in y_true).
    """
    metrics: Dict[str, float] = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["specificity"] = specificity_score(y_true, y_pred)
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
    metrics["mcc"] = matthews_corrcoef(y_true, y_pred)

    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = np.nan
        try:
            metrics["pr_auc"] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics["pr_auc"] = np.nan
        try:
            eps = 1e-15
            proba_clipped = np.clip(y_proba, eps, 1 - eps)
            metrics["log_loss"] = log_loss(y_true, proba_clipped, labels=[0, 1])
        except ValueError:
            metrics["log_loss"] = np.nan
        try:
            metrics["brier_score"] = brier_score_loss(y_true, y_proba)
        except ValueError:
            metrics["brier_score"] = np.nan
    else:
        for k in ("roc_auc", "pr_auc", "log_loss", "brier_score"):
            metrics[k] = np.nan

    return metrics


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Save a DataFrame to CSV (always) and to the mirrored .xlsx path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    try:
        df.to_excel(path.with_suffix(".xlsx"), index=index)
    except Exception:  # openpyxl missing or other engine issue -> CSV is enough
        pass


def format_seconds(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{int(h)}h {int(m)}m {s:.1f}s"
    if m:
        return f"{int(m)}m {s:.1f}s"
    return f"{s:.1f}s"
