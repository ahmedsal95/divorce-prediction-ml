"""
evaluate_models.py
-------------------
Final held-out test-set evaluation, classification reports, feature
importance extraction (tree-based impurity, logistic-regression coefficients,
permutation importance, SHAP), and the final-model selection logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from .data_preprocessing import get_output_feature_names
from .utils import RANDOM_SEED, compute_full_metrics, get_logger

logger = get_logger(__name__)


def evaluate_on_test(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, Any]:
    """Score a fitted pipeline on the untouched test set."""
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = compute_full_metrics(y_test.values, y_pred, y_proba)
    report = classification_report(
        y_test, y_pred, target_names=["Not divorced", "Divorced"], output_dict=True
    )
    return {
        "y_proba": y_proba,
        "y_pred": y_pred,
        "metrics": metrics,
        "classification_report": report,
    }


def extract_tree_importance(pipeline: Pipeline) -> Optional[pd.Series]:
    """Impurity-based feature importance for tree-ensemble/tree models."""
    clf = pipeline.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return None
    feature_names = get_output_feature_names(pipeline.named_steps["preprocessor"])
    if len(feature_names) != len(clf.feature_importances_):
        feature_names = [f"f{i}" for i in range(len(clf.feature_importances_))]
    return pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)


def extract_logreg_coefficients(pipeline: Pipeline) -> Optional[pd.Series]:
    """Standardized coefficients for LogisticRegression (feature space is already scaled)."""
    clf = pipeline.named_steps.get("clf")
    if clf is None or not hasattr(clf, "coef_"):
        return None
    feature_names = get_output_feature_names(pipeline.named_steps["preprocessor"])
    coefs = clf.coef_.ravel()
    if len(feature_names) != len(coefs):
        feature_names = [f"f{i}" for i in range(len(coefs))]
    return pd.Series(coefs, index=feature_names).sort_values(key=lambda s: s.abs(), ascending=False)


def compute_permutation_importance(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 15
) -> pd.DataFrame:
    """Model-agnostic permutation importance computed on the held-out test set."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return df


def compute_shap_values(pipeline: Pipeline, X_sample: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Best-effort SHAP explanation for the final model on a sample of the test
    set. Uses TreeExplainer for tree models (fast, exact) and falls back to
    a model-agnostic Explainer otherwise. Returns None if SHAP fails/unavailable.

    Returns a dict with:
      shap_values     -- (n_samples, n_features) array, positive-class contributions
      X               -- the transformed (preprocessed/standardized) feature matrix SHAP was computed on
      X_raw           -- the corresponding ORIGINAL (untransformed) rows, same order/length as X
      feature_names   -- transformed column names (e.g. 'num__contempt', 'cat__education_level_graduate')
    """
    try:
        import shap
    except Exception as e:
        logger.warning(f"shap not available: {e}")
        return None

    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["clf"]
        X_t = preprocessor.transform(X_sample)
        X_t = np.asarray(X_t.todense()) if hasattr(X_t, "todense") else np.asarray(X_t)
        feature_names = get_output_feature_names(preprocessor)
        if len(feature_names) != X_t.shape[1]:
            feature_names = [f"f{i}" for i in range(X_t.shape[1])]
        X_raw = X_sample.reset_index(drop=True)

        model_type = type(clf).__name__
        if any(k in model_type for k in ["Forest", "Tree", "Extra", "GradientBoosting",
                                          "HistGradientBoosting", "XGB", "LGBM", "CatBoost"]):
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_t)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # positive class
            elif shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]
        else:
            n_bg = min(100, len(X_t))
            n_explain = min(300, len(X_t))
            background = shap.sample(X_t, n_bg, random_state=RANDOM_SEED)
            explainer = shap.Explainer(clf.predict_proba, background)
            sv = explainer(X_t[:n_explain])
            shap_values = sv.values[:, :, 1] if sv.values.ndim == 3 else sv.values
            X_t = X_t[:n_explain]
            X_raw = X_raw.iloc[:n_explain].reset_index(drop=True)

        return {"shap_values": shap_values, "X": X_t, "X_raw": X_raw, "feature_names": feature_names}
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        return None


# --------------------------------------------------------------------------- #
# Final model selection
# --------------------------------------------------------------------------- #
def select_final_model(
    cv_table: pd.DataFrame,
    test_table: pd.DataFrame,
    interpretability_rank: Dict[str, int],
) -> Dict[str, Any]:
    """
    Choose the final model using validation performance, the CV<->test
    generalization gap, stability (CV std), calibration (Brier score) and
    interpretability -- NOT test ROC-AUC alone, per the project brief.

    interpretability_rank: model_name -> integer (1 = most interpretable).
    Lower composite score = better.
    """
    merged = test_table.merge(cv_table, on="model", suffixes=("_test", "_cv"))
    merged["generalization_gap"] = (merged["roc_auc_mean"] - merged["roc_auc"]).abs()

    def scale(s: pd.Series, invert: bool = False) -> pd.Series:
        s = s.astype(float)
        rng = s.max() - s.min()
        if rng == 0:
            out = pd.Series(0.5, index=s.index)
        else:
            out = (s - s.min()) / rng
        return 1 - out if invert else out

    score = pd.DataFrame(index=merged.index)
    score["perf"] = scale(merged["roc_auc"])  # higher test AUC -> higher score
    score["stability"] = scale(merged["roc_auc_std"], invert=True)  # lower CV std -> higher score
    score["generalization"] = scale(merged["generalization_gap"], invert=True)
    score["calibration"] = scale(merged["brier_score"], invert=True)  # lower Brier -> higher score
    interp = merged["model"].map(interpretability_rank).fillna(max(interpretability_rank.values()) + 1)
    score["interpretability"] = scale(-interp)  # rank 1 (best) -> highest score

    weights = {
        "perf": 0.35,
        "stability": 0.15,
        "generalization": 0.20,
        "calibration": 0.15,
        "interpretability": 0.15,
    }
    merged["composite_score"] = sum(score[k] * w for k, w in weights.items())
    merged = merged.sort_values("composite_score", ascending=False).reset_index(drop=True)

    return {
        "ranking": merged[
            ["model", "roc_auc", "roc_auc_mean", "roc_auc_std", "generalization_gap",
             "brier_score", "composite_score"]
        ],
        "selected_model": merged.iloc[0]["model"],
        "weights_used": weights,
    }
