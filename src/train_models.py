"""
train_models.py
----------------
Model registry, preprocessing experiments, cross-validated model comparison,
hyperparameter tuning, and final refit on the development set for every
conventional (non-TabNet) classifier requested:

    Dummy, LogisticRegression, KNN, SVM, DecisionTree, RandomForest,
    ExtraTrees, GradientBoosting, HistGradientBoosting
    (+ optional XGBoost / LightGBM / CatBoost if importable)

Design notes on validation strategy (see final report for full discussion):
  * A single stratified 80/20 split separates the untouched TEST set from the
    DEVELOPMENT set (created in data_preprocessing.make_data_bundle).
  * For every model we run RandomizedSearchCV (inner 3-fold StratifiedKFold)
    on the full development set to select hyperparameters.
  * We then assess the TUNED configuration with an independent 5x2 Repeated
    StratifiedKFold on the development set -- this is a clearly-separated
    validation/tuning process rather than full nested CV (which would need
    n_iter x 5 x 2 refits x 12 models and was not computationally realistic
    at this scale); it still guarantees the tuning folds and the reported CV
    metrics are not identical folds, and the FINAL test set is never used for
    any of this.
  * Only after that does each tuned pipeline get refit once on the *entire*
    development set and scored on the held-out test set.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data_preprocessing import build_preprocessor
from .utils import CV_REPEATS, CV_SPLITS, RANDOM_SEED, get_logger

logger = get_logger(__name__)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------- #
# Optional gradient-boosting libraries
# --------------------------------------------------------------------------- #
OPTIONAL_LIBS_STATUS: Dict[str, str] = {}

try:
    from xgboost import XGBClassifier

    OPTIONAL_LIBS_STATUS["xgboost"] = "available"
except Exception as e:  # pragma: no cover
    XGBClassifier = None
    OPTIONAL_LIBS_STATUS["xgboost"] = f"unavailable ({e})"

try:
    from lightgbm import LGBMClassifier

    OPTIONAL_LIBS_STATUS["lightgbm"] = "available"
except Exception as e:  # pragma: no cover
    LGBMClassifier = None
    OPTIONAL_LIBS_STATUS["lightgbm"] = f"unavailable ({e})"

try:
    from catboost import CatBoostClassifier

    OPTIONAL_LIBS_STATUS["catboost"] = "available"
except Exception as e:  # pragma: no cover
    CatBoostClassifier = None
    OPTIONAL_LIBS_STATUS["catboost"] = f"unavailable ({e})"

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    IMBLEARN_AVAILABLE = True
except Exception as e:  # pragma: no cover
    IMBLEARN_AVAILABLE = False
    logger.warning(f"imbalanced-learn unavailable, SMOTE experiment will be skipped: {e}")


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    name: str
    estimator: Any
    param_distributions: Optional[Dict[str, list]]
    search_n_iter: int
    search_cv: int = 3
    notes: str = ""
    # If set, hyperparameter search + the repeated-CV assessment are run on a
    # stratified subsample of this size instead of the full development set.
    # Used only for models whose training cost scales super-linearly (SVM)
    # where a full-data search was empirically confirmed to take >30 minutes
    # for a handful of percentage points of extra tuning granularity. The
    # FINAL model (fit once, scored on the untouched test set) is always
    # fit on the complete development set regardless of this setting, so the
    # reported test-set comparison remains apples-to-apples across models.
    max_train_samples: Optional[int] = None


def build_model_registry() -> "list[ModelSpec]":
    registry = [
        ModelSpec(
            name="Dummy (baseline)",
            estimator=DummyClassifier(strategy="stratified", random_state=RANDOM_SEED),
            param_distributions={"clf__strategy": ["most_frequent", "stratified", "prior"]},
            search_n_iter=3,
            notes="Sanity floor: predicts by class prevalence only.",
        ),
        ModelSpec(
            name="LogisticRegression",
            estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            param_distributions={
                "clf__C": np.logspace(-3, 2, 30),
                "clf__penalty": ["l2"],
                "clf__class_weight": [None, "balanced"],
                "clf__solver": ["lbfgs"],
            },
            search_n_iter=15,
            notes="Linear, interpretable coefficients; benefits from scaling.",
        ),
        ModelSpec(
            name="KNN",
            estimator=KNeighborsClassifier(),
            param_distributions={
                "clf__n_neighbors": list(range(5, 61, 2)),
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
            search_n_iter=15,
            notes="Distance-based; sensitive to scaling and curse of dimensionality.",
        ),
        ModelSpec(
            name="SVM (RBF, probability)",
            estimator=SVC(probability=True, random_state=RANDOM_SEED, cache_size=1000),
            param_distributions={
                "clf__C": np.logspace(-2, 2, 15),
                "clf__gamma": ["scale", "auto"] + list(np.logspace(-4, 0, 8)),
                "clf__kernel": ["rbf"],
                "clf__class_weight": [None, "balanced"],
            },
            search_n_iter=8,
            search_cv=3,
            notes="probability=True enables predict_proba via internal Platt scaling "
            "(costly: O(n^2)-O(n^3)). A full-data search was empirically timed at "
            "~24 min for just 8x3=24 fits, so tuning/CV-assessment run on a "
            "stratified 12,000-row subsample of the development set (documented "
            "computational necessity); the final reported test-set model is still "
            "refit on the FULL 36,000-row development set for a fair comparison.",
            max_train_samples=12000,
        ),
        ModelSpec(
            name="DecisionTree",
            estimator=DecisionTreeClassifier(random_state=RANDOM_SEED),
            param_distributions={
                "clf__max_depth": [3, 4, 5, 6, 8, 10, 14, None],
                "clf__min_samples_split": [2, 5, 10, 20, 40],
                "clf__min_samples_leaf": [1, 2, 5, 10, 20],
                "clf__criterion": ["gini", "entropy"],
                "clf__class_weight": [None, "balanced"],
            },
            search_n_iter=20,
            notes="Fully interpretable single tree; prone to overfitting if unconstrained.",
        ),
        ModelSpec(
            name="RandomForest",
            estimator=RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=4),
            param_distributions={
                "clf__n_estimators": [200, 300, 400, 600],
                "clf__max_depth": [4, 6, 8, 10, 14, None],
                "clf__min_samples_leaf": [1, 2, 5, 10],
                "clf__max_features": ["sqrt", "log2", 0.5, None],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            search_n_iter=15,
            notes="Bagged trees; robust default choice, gives impurity-based importances.",
        ),
        ModelSpec(
            name="ExtraTrees",
            estimator=ExtraTreesClassifier(random_state=RANDOM_SEED, n_jobs=4),
            param_distributions={
                "clf__n_estimators": [200, 300, 400, 600],
                "clf__max_depth": [4, 6, 8, 10, 14, None],
                "clf__min_samples_leaf": [1, 2, 5, 10],
                "clf__max_features": ["sqrt", "log2", 0.5, None],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            search_n_iter=15,
            notes="Extremely randomized trees; typically lower variance than RF.",
        ),
        ModelSpec(
            name="GradientBoosting",
            estimator=GradientBoostingClassifier(random_state=RANDOM_SEED),
            param_distributions={
                "clf__n_estimators": [100, 150, 200, 300],
                "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                "clf__max_depth": [2, 3, 4, 5],
                "clf__subsample": [0.7, 0.85, 1.0],
            },
            search_n_iter=8,
            notes="sklearn's classic sequential boosting; slower than histogram variant.",
        ),
        ModelSpec(
            name="HistGradientBoosting",
            estimator=HistGradientBoostingClassifier(random_state=RANDOM_SEED),
            param_distributions={
                "clf__max_iter": [100, 150, 200, 300],
                "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                "clf__max_leaf_nodes": [15, 31, 63, 127],
                "clf__l2_regularization": [0.0, 0.1, 0.5, 1.0],
            },
            search_n_iter=15,
            notes="Histogram-binned GBM (LightGBM-like); fast and strong out of the box.",
        ),
    ]

    if XGBClassifier is not None:
        registry.append(
            ModelSpec(
                name="XGBoost",
                estimator=XGBClassifier(
                    random_state=RANDOM_SEED,
                    eval_metric="logloss",
                    n_jobs=4,
                    tree_method="hist",
                ),
                param_distributions={
                    "clf__n_estimators": [150, 250, 350, 500],
                    "clf__max_depth": [2, 3, 4, 5, 6],
                    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                    "clf__subsample": [0.7, 0.85, 1.0],
                    "clf__colsample_bytree": [0.6, 0.8, 1.0],
                },
                search_n_iter=12,
                notes="Optional extra gradient-boosting library.",
            )
        )
    if LGBMClassifier is not None:
        registry.append(
            ModelSpec(
                name="LightGBM",
                estimator=LGBMClassifier(random_state=RANDOM_SEED, n_jobs=4, verbosity=-1),
                param_distributions={
                    "clf__n_estimators": [150, 250, 350, 500],
                    "clf__num_leaves": [15, 31, 63, 127],
                    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                    "clf__subsample": [0.7, 0.85, 1.0],
                    "clf__colsample_bytree": [0.6, 0.8, 1.0],
                },
                search_n_iter=12,
                notes="Optional extra gradient-boosting library.",
            )
        )
    if CatBoostClassifier is not None:
        registry.append(
            ModelSpec(
                name="CatBoost",
                estimator=CatBoostClassifier(
                    random_state=RANDOM_SEED, verbose=0, thread_count=-1
                ),
                param_distributions={
                    "clf__iterations": [150, 250, 350],
                    "clf__depth": [3, 4, 5, 6, 8],
                    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                    "clf__l2_leaf_reg": [1, 3, 5, 7],
                },
                search_n_iter=8,
                notes="Optional extra gradient-boosting library.",
            )
        )

    return registry


# --------------------------------------------------------------------------- #
# Preprocessing experiments
# --------------------------------------------------------------------------- #
def run_preprocessing_experiments(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
) -> pd.DataFrame:
    """
    Compare imputation / scaling / feature-selection / resampling variants
    using two representative, cheap-to-fit models (LogisticRegression and
    RandomForest) under 5-fold stratified CV, scoring = ROC-AUC.

    Returns a tidy comparison table saved by the caller.
    """
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    def _eval(pipeline, label, model_label, comment):
        t0 = time.time()
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        rows.append(
            {
                "config": label,
                "model": model_label,
                "cv_roc_auc_mean": scores.mean(),
                "cv_roc_auc_std": scores.std(),
                "seconds": round(time.time() - t0, 1),
                "comment": comment,
            }
        )
        logger.info(f"  [{model_label}] {label}: ROC-AUC={scores.mean():.4f} +/- {scores.std():.4f}")

    base_models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=4
        ),
    }

    scaler_variants = [
        ("median_impute + StandardScaler", "median", "standard"),
        ("median_impute + RobustScaler", "median", "robust"),
        ("median_impute + MinMaxScaler", "median", "minmax"),
        ("mean_impute + StandardScaler", "mean", "standard"),
        ("KNNImputer(k=5) + StandardScaler", "knn", "standard"),
    ]

    for label, imputer, scaler in scaler_variants:
        pre = build_preprocessor(numeric_features, categorical_features, imputer, scaler)
        for model_label, model in base_models.items():
            # cross_val_score clones the whole pipeline internally per fold, so
            # reusing the same unfitted `pre`/`model` template objects here is safe.
            pipe = Pipeline([("preprocessor", pre), ("clf", clone(model))])
            comment = (
                "Dataset has 0% missingness in modeling features -> imputer choice "
                "is expected to have no measurable effect; kept for pipeline robustness."
                if model_label == "LogisticRegression"
                else ""
            )
            _eval(pipe, label, model_label, comment)

    # Feature selection variants (on top of the baseline preprocessor)
    base_pre = build_preprocessor(numeric_features, categorical_features, "median", "standard")

    fs_variants = [
        (
            "VarianceThreshold(0.0)",
            VarianceThreshold(threshold=0.0),
            "Removes zero-variance columns only; none exist post one-hot here, so "
            "no change is expected vs. baseline.",
        ),
        (
            "SelectKBest(mutual_info, k=15)",
            SelectKBest(score_func=mutual_info_classif, k=15),
            "Keeps the 15 features most informative about the target by mutual information.",
        ),
        (
            "SelectKBest(f_classif, k=15)",
            SelectKBest(score_func=f_classif, k=15),
            "Keeps the 15 features with strongest linear (ANOVA F) association with the target.",
        ),
    ]
    for label, selector, comment in fs_variants:
        for model_label, model in base_models.items():
            pipe = Pipeline(
                [("preprocessor", clone(base_pre)), ("select", clone(selector)), ("clf", clone(model))]
            )
            _eval(pipe, label, model_label, comment)

    # L1-based selection (embedded in LogisticRegression itself)
    l1_logreg = LogisticRegression(
        max_iter=3000, penalty="l1", solver="liblinear", C=0.5, random_state=RANDOM_SEED
    )
    pipe = Pipeline([("preprocessor", clone(base_pre)), ("clf", l1_logreg)])
    _eval(pipe, "L1-regularized LogisticRegression (embedded selection)", "LogisticRegression",
          "L1 penalty shrinks uninformative coefficients to exactly 0.")

    # Class-imbalance handling: class_weight='balanced'
    for model_label, model in base_models.items():
        model_bal = clone(model).set_params(class_weight="balanced")
        pipe = Pipeline([("preprocessor", clone(base_pre)), ("clf", model_bal)])
        _eval(pipe, "class_weight='balanced'", model_label,
              "Dataset is only mildly imbalanced (~46% positive); limited expected benefit.")

    # Class-imbalance handling: SMOTE (imblearn pipeline, fit inside CV folds only)
    if IMBLEARN_AVAILABLE:
        for model_label, model in base_models.items():
            pipe = ImbPipeline(
                [
                    ("preprocessor", clone(base_pre)),
                    ("smote", SMOTE(random_state=RANDOM_SEED)),
                    ("clf", clone(model)),
                ]
            )
            _eval(pipe, "SMOTE oversampling (train folds only)", model_label,
                  "Synthetic minority oversampling applied strictly inside CV training folds.")

    df = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    return df


def _stratified_subsample(
    X: pd.DataFrame, y: pd.Series, max_n: int, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return a stratified subsample of at most max_n rows (no-op if already smaller)."""
    if max_n is None or len(X) <= max_n:
        return X, y
    from sklearn.model_selection import train_test_split as _tts

    X_sub, _, y_sub, _ = _tts(
        X, y, train_size=max_n, random_state=seed, stratify=y
    )
    return X_sub, y_sub


# --------------------------------------------------------------------------- #
# Hyperparameter tuning
# --------------------------------------------------------------------------- #
def tune_model(
    spec: ModelSpec,
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[Pipeline, Dict[str, Any], float, float]:
    """Run RandomizedSearchCV for one model; return (best_pipeline, best_params, best_cv_score, seconds)."""
    X_search, y_search = _stratified_subsample(X_train, y_train, spec.max_train_samples)
    if spec.max_train_samples is not None and len(X_search) < len(X_train):
        logger.info(
            f"  {spec.name}: tuning on a stratified subsample "
            f"({len(X_search):,}/{len(X_train):,} rows) -- see ModelSpec.notes."
        )

    pipe = Pipeline([("preprocessor", clone(preprocessor)), ("clf", clone(spec.estimator))])
    t0 = time.time()

    if spec.param_distributions is None:
        pipe.fit(X_search, y_search)
        return pipe, {}, np.nan, time.time() - t0

    search_cv = StratifiedKFold(n_splits=spec.search_cv, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=spec.param_distributions,
        n_iter=spec.search_n_iter,
        cv=search_cv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(X_search, y_search)
    elapsed = time.time() - t0
    logger.info(
        f"  Tuned {spec.name}: best CV ROC-AUC={search.best_score_:.4f} "
        f"in {elapsed:.1f}s | params={search.best_params_}"
    )
    return search.best_estimator_, search.best_params_, search.best_score_, elapsed


# --------------------------------------------------------------------------- #
# Repeated CV assessment of the tuned pipeline
# --------------------------------------------------------------------------- #
def repeated_cv_assess(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_train_samples: Optional[int] = None,
) -> Dict[str, float]:
    X_cv, y_cv = _stratified_subsample(X_train, y_train, max_train_samples)
    rcv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_SEED
    )
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "accuracy": "accuracy",
        "pr_auc": "average_precision",
    }
    cv_res = cross_validate(
        clone(best_pipeline), X_cv, y_cv, cv=rcv, scoring=scoring, n_jobs=1
    )
    out = {}
    for k in scoring:
        out[f"{k}_mean"] = float(np.mean(cv_res[f"test_{k}"]))
        out[f"{k}_std"] = float(np.std(cv_res[f"test_{k}"]))
    out["n_folds"] = len(cv_res["test_roc_auc"])
    return out
