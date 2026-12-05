"""
tabnet_model.py
----------------
Deep-learning tabular baseline using pytorch-tabnet.

The same leakage-safe feature set and preprocessing philosophy as the
conventional models is used: a sklearn ColumnTransformer (median imputation +
standard scaling for numeric features, most-frequent imputation + one-hot
encoding for categoricals) is fit ONLY on the TabNet training split and then
applied to the validation/test splits.

A small hyperparameter search is run over the most impactful TabNet knobs
(n_d, n_a, n_steps, gamma, learning rate, batch size, sparsity weight) with
early stopping on a validation AUC, and the best checkpoint is kept.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data_preprocessing import build_preprocessor, get_output_feature_names
from .utils import MODELS_DIR, RANDOM_SEED, get_logger

logger = get_logger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    TABNET_AVAILABLE = True
except Exception as e:  # pragma: no cover
    TABNET_AVAILABLE = False
    _IMPORT_ERROR = e


# A small, deliberately modest search space -- each trial trains with early
# stopping so the actual number of epochs run is usually well below max_epochs.
TABNET_SEARCH_SPACE: List[Dict[str, Any]] = [
    dict(n_d=8, n_a=8, n_steps=3, gamma=1.3, lr=2e-2, batch_size=1024, lambda_sparse=1e-3),
    dict(n_d=16, n_a=16, n_steps=3, gamma=1.5, lr=2e-2, batch_size=1024, lambda_sparse=1e-3),
    dict(n_d=16, n_a=16, n_steps=5, gamma=1.5, lr=1e-2, batch_size=2048, lambda_sparse=1e-4),
    dict(n_d=24, n_a=24, n_steps=4, gamma=1.7, lr=1e-2, batch_size=2048, lambda_sparse=1e-3),
    dict(n_d=8, n_a=8, n_steps=5, gamma=1.2, lr=3e-2, batch_size=512, lambda_sparse=1e-2),
    dict(n_d=32, n_a=32, n_steps=3, gamma=1.5, lr=1e-2, batch_size=2048, lambda_sparse=1e-4),
]


def _prepare_arrays(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
):
    """
    Split dev -> (tabnet_train, tabnet_val) and fit the preprocessing
    ColumnTransformer on tabnet_train ONLY, then transform val/test.
    """
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=y_train,
    )

    preprocessor = build_preprocessor(
        numeric_features, categorical_features, numeric_imputer="median", scaler="standard"
    )
    X_tr_t = preprocessor.fit_transform(X_tr)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    # Dense float32 arrays as required by pytorch-tabnet
    X_tr_t = np.asarray(X_tr_t, dtype=np.float32)
    X_val_t = np.asarray(X_val_t, dtype=np.float32)
    X_test_t = np.asarray(X_test_t, dtype=np.float32)

    feature_names = get_output_feature_names(preprocessor)
    return (
        X_tr_t,
        y_tr.values.astype(int),
        X_val_t,
        y_val.values.astype(int),
        X_test_t,
        feature_names,
        preprocessor,
    )


def _device() -> str:
    if not TABNET_AVAILABLE:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    # NOTE: pytorch-tabnet's internal ops are not fully MPS-compatible in all
    # versions; CPU is used for reliability. This dataset is small enough
    # (tens of thousands of rows, ~25 features) that CPU training is fast.
    return "cpu"


def train_tabnet(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
    max_epochs: int = 120,
    patience: int = 20,
) -> Dict[str, Any]:
    """
    Run the TabNet hyperparameter search + final training.

    Returns a dict with: best_params, search_log (list of trial results),
    val_metrics, test_proba, test_pred, feature_importances, feature_names,
    fitted model object, and the preprocessor used.
    """
    if not TABNET_AVAILABLE:
        logger.error(f"pytorch-tabnet / torch not importable: {_IMPORT_ERROR}")
        return {"available": False, "error": str(_IMPORT_ERROR)}

    from sklearn.metrics import roc_auc_score

    (
        X_tr, y_tr, X_val, y_val, X_test_t, feature_names, preprocessor
    ) = _prepare_arrays(X_train, y_train, X_test, numeric_features, categorical_features)

    device = _device()
    logger.info(f"TabNet device: {device}")

    # Class weights: pytorch-tabnet accepts a dict {class: weight} or int 1
    # to auto-balance. Dataset is mildly imbalanced (~46% positive), we let
    # TabNet auto-balance (weights=1) which is a light-touch, well-tested option.
    class_weights = 1

    search_log = []
    best_score = -np.inf
    best_model = None
    best_params = None

    for i, params in enumerate(TABNET_SEARCH_SPACE):
        t0 = time.time()
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        model = TabNetClassifier(
            n_d=params["n_d"],
            n_a=params["n_a"],
            n_steps=params["n_steps"],
            gamma=params["gamma"],
            lambda_sparse=params["lambda_sparse"],
            optimizer_params=dict(lr=params["lr"]),
            seed=RANDOM_SEED,
            verbose=0,
            device_name=device,
        )
        try:
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric=["auc"],
                max_epochs=max_epochs,
                patience=patience,
                batch_size=params["batch_size"],
                virtual_batch_size=min(256, params["batch_size"]),
                weights=class_weights,
                drop_last=False,
            )
            val_proba = model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, val_proba)
        except Exception as e:
            logger.warning(f"TabNet trial {i} failed: {e}")
            val_auc = -np.inf
            model = None

        elapsed = time.time() - t0
        try:
            n_epochs_run = len(model.history.history["loss"]) if model is not None else 0
        except Exception:
            n_epochs_run = -1
        search_log.append({**params, "val_auc": val_auc, "seconds": round(elapsed, 1), "epochs_run": n_epochs_run})
        logger.info(f"  TabNet trial {i+1}/{len(TABNET_SEARCH_SPACE)} params={params} "
                    f"-> val_auc={val_auc:.4f} ({elapsed:.1f}s, {n_epochs_run} epochs)")

        if val_auc > best_score:
            best_score = val_auc
            best_model = model
            best_params = params

    if best_model is None:
        return {"available": False, "error": "All TabNet trials failed."}

    # Final validation predictions/metrics with the best model
    val_proba = best_model.predict_proba(X_val)[:, 1]
    val_pred = (val_proba >= 0.5).astype(int)

    # Test predictions
    test_proba = best_model.predict_proba(X_test_t)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)

    # Feature importance (mask-based, global)
    try:
        importances = best_model.feature_importances_
    except Exception:
        importances = np.zeros(len(feature_names))

    # Save checkpoint
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "tabnet_best"
    try:
        best_model.save_model(str(ckpt_path))
        logger.info(f"Saved TabNet checkpoint to {ckpt_path}.zip")
    except Exception as e:
        logger.warning(f"Could not save TabNet checkpoint: {e}")

    return {
        "available": True,
        "best_params": best_params,
        "search_log": pd.DataFrame(search_log),
        "val_auc": best_score,
        "val_proba": val_proba,
        "val_pred": val_pred,
        "y_val": y_val,
        "test_proba": test_proba,
        "test_pred": test_pred,
        "feature_importances": importances,
        "feature_names": feature_names,
        "model": best_model,
        "preprocessor": preprocessor,
        "device": device,
    }
