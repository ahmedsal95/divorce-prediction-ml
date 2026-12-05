#!/usr/bin/env python
"""
tabnet_runner.py
-----------------
Standalone entry point that runs ONLY the TabNet stage, in its own OS
process, and writes its results to disk for main.py to pick back up.

Why a separate process: on this development machine (macOS 26 / Python 3.14
/ arm64), importing `torch` and then fitting `xgboost.XGBClassifier` in the
SAME interpreter reproducibly crashes with SIGSEGV inside libomp.dylib's
thread-barrier code (confirmed via macOS crash reports; persists even with
`KMP_DUPLICATE_LIB_OK=TRUE`, capped OMP_NUM_THREADS, and XGBoost pinned to
n_jobs=1 -- i.e. it is a genuine native library incompatibility, not a
tunable threading/oversubscription issue). Running TabNet in an isolated
subprocess that never imports xgboost/lightgbm/catboost sidesteps the
conflict entirely and keeps the rest of the pipeline unaffected if TabNet
itself has any issue.

Run directly:
    python -m src.tabnet_runner
(invoked automatically by main.py via subprocess.run)
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

import numpy as np
import pandas as pd

from . import data_preprocessing as dp
from . import tabnet_model as tm
from .utils import PREDICTIONS_DIR, TABLES_DIR, compute_full_metrics, ensure_dirs, get_logger, save_table

logger = get_logger("tabnet_runner")

STATUS_PATH = TABLES_DIR / "_tabnet_status.json"
IMPORTANCE_PATH = TABLES_DIR / "_tabnet_feature_importance_raw.csv"


def main() -> None:
    ensure_dirs()
    logger.info("TabNet subprocess started (isolated from xgboost/lightgbm/catboost).")

    df = dp.load_data()
    bundle = dp.make_data_bundle(df)  # same RANDOM_SEED -> identical split to main.py
    X_train, X_test = bundle.X_train, bundle.X_test
    y_train, y_test = bundle.y_train, bundle.y_test
    numeric_features, categorical_features = dp.get_feature_lists(X_train)

    result = tm.train_tabnet(X_train, y_train, X_test, y_test, numeric_features, categorical_features)

    if not result.get("available"):
        with open(STATUS_PATH, "w") as f:
            json.dump({"available": False, "error": result.get("error", "unknown")}, f, indent=2)
        logger.error(f"TabNet unavailable: {result.get('error')}")
        return

    val_metrics = compute_full_metrics(result["y_val"], result["val_pred"], result["val_proba"])
    test_metrics = compute_full_metrics(y_test.values, result["test_pred"], result["test_proba"])

    save_table(result["search_log"], TABLES_DIR / "04b_tabnet_hyperparameter_search.csv")
    save_table(
        pd.DataFrame([{"split": "validation", **val_metrics}, {"split": "test", **test_metrics}]),
        TABLES_DIR / "05b_tabnet_val_test_metrics.csv",
    )

    pred_df = pd.DataFrame(
        {
            "y_true": y_test.values,
            "y_pred": result["test_pred"],
            "y_proba_divorced": result["test_proba"],
        },
        index=X_test.index,
    )
    pred_df.to_csv(PREDICTIONS_DIR / "TabNet_test_predictions.csv")

    imp_df = pd.DataFrame(
        {"feature": result["feature_names"], "importance": result["feature_importances"]}
    )
    imp_df.to_csv(IMPORTANCE_PATH, index=False)

    status = {
        "available": True,
        "best_params": result["best_params"],
        "val_auc": float(result["val_auc"]),
        "test_metrics": test_metrics,
        "device": result["device"],
    }
    with open(STATUS_PATH, "w") as f:
        json.dump(status, f, indent=2, default=str)

    logger.info(f"TabNet best params: {result['best_params']}")
    logger.info(f"TabNet val ROC-AUC: {result['val_auc']:.4f} | test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    logger.info("TabNet subprocess complete.")


if __name__ == "__main__":
    main()
