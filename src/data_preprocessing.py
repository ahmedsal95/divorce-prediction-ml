"""
data_preprocessing.py
----------------------
Data loading, quality inspection, leakage analysis, train/dev/test splitting,
and reusable sklearn preprocessing pipeline builders.

All preprocessing (imputation, encoding, scaling) is implemented as sklearn
`ColumnTransformer` / `Pipeline` objects that are fit ONLY on training folds
downstream (in train_models.py) -- nothing here fits on the full dataset,
which is what keeps the whole project leakage-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from .utils import (
    DATA_DICT_FILE,
    ID_COL,
    LEAKAGE_COLS,
    RANDOM_SEED,
    RAW_DATA_FILE,
    TARGET_COL,
    TEST_SIZE,
    get_logger,
)

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Feature schema (post leakage-removal)
# --------------------------------------------------------------------------- #
# Binary/count columns are numeric but encoded as small integers; we keep them
# in the "numeric" bucket for scaling since several models (KNN, SVM,
# LogisticRegression) benefit from consistent scaling of all continuous inputs.
NUMERIC_FEATURES: List[str] = [
    "marriage_number",
    "age_at_marriage",
    "age_gap_years",
    "household_income_usd",
    "financial_stress",
    "both_employed",
    "cohabited_before",
    "premarital_counseling",
    "child_before_marriage",
    "n_children",
    "criticism",
    "contempt",
    "defensiveness",
    "stonewalling",
    "repair_attempt_success",
    "positive_negative_ratio",
    "conflict_frequency_weekly",
    "shared_activities_weekly",
]

CATEGORICAL_FEATURES: List[str] = [
    "education_level",
    "religious_attendance",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class DataBundle:
    """Container for the raw dataframe plus the leakage-safe train/test split."""

    df_raw: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    quality_report: pd.DataFrame
    leakage_report: pd.DataFrame


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_data(path=RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw marriage/divorce dataset."""
    df = pd.read_csv(path)
    logger.info(f"Loaded {path.name}: shape={df.shape}")
    return df


# --------------------------------------------------------------------------- #
# Data quality inspection
# --------------------------------------------------------------------------- #
def build_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-column data-quality summary: dtype, missing count/%, n_unique,
    constant flag, min/max for numeric columns.
    """
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        n_unique = int(s.nunique(dropna=True))
        is_numeric = pd.api.types.is_numeric_dtype(s)
        row = {
            "column": col,
            "dtype": str(s.dtype),
            "n_missing": n_missing,
            "pct_missing": round(100 * n_missing / n, 3),
            "n_unique": n_unique,
            "is_constant": n_unique <= 1,
            "is_near_constant (>99% one value)": (
                s.value_counts(normalize=True, dropna=True).iloc[0] > 0.99
                if n_unique > 0
                else False
            ),
            "min": float(s.min()) if is_numeric else np.nan,
            "max": float(s.max()) if is_numeric else np.nan,
            "mean": float(s.mean()) if is_numeric else np.nan,
            "std": float(s.std()) if is_numeric else np.nan,
        }
        rows.append(row)
    report = pd.DataFrame(rows)
    return report


def build_leakage_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Quantify why LEAKAGE_COLS (and the id column) are excluded from modeling.
    Reports, for each candidate leak column, correlation/agreement with the
    target and a short justification.
    """
    rows = []

    # marriage_id: unique identifier, zero predictive content by construction
    rows.append(
        {
            "column": ID_COL,
            "reason_excluded": "Unique row identifier; no generalizable signal, "
            "trivially memorizes rows if included.",
            "evidence": f"{df[ID_COL].nunique()} unique values / {len(df)} rows",
        }
    )

    # years_to_divorce: NaN unless divorced == 1 -> a deterministic encoding
    missing_when_not_divorced = df.loc[df[TARGET_COL] == 0, "years_to_divorce"].isna().mean()
    missing_when_divorced = df.loc[df[TARGET_COL] == 1, "years_to_divorce"].isna().mean()
    rows.append(
        {
            "column": "years_to_divorce",
            "reason_excluded": "Only observed (non-NaN) when divorced==1; its "
            "missingness pattern alone perfectly predicts the target "
            "(this is the definition of the outcome, not a predictor).",
            "evidence": (
                f"NaN rate | divorced=0: {missing_when_not_divorced:.3f}, "
                f"divorced=1: {missing_when_divorced:.3f}"
            ),
        }
    )

    # years_married: identical to years_to_divorce for divorced==1 rows
    divorced_mask = df[TARGET_COL] == 1
    exact_match_rate = (
        df.loc[divorced_mask, "years_married"] == df.loc[divorced_mask, "years_to_divorce"]
    ).mean()
    mean_if_divorced = df.loc[divorced_mask, "years_married"].mean()
    mean_if_not = df.loc[~divorced_mask, "years_married"].mean()
    rows.append(
        {
            "column": "years_married",
            "reason_excluded": "For divorced==1 rows this equals years_to_divorce "
            "exactly (post-hoc observed duration), not information available at "
            "prediction time. Including it lets models learn a near-perfect "
            "duration threshold instead of genuine risk factors.",
            "evidence": (
                f"years_married == years_to_divorce for {exact_match_rate:.1%} of "
                f"divorced cases; mean years_married divorced={mean_if_divorced:.2f} "
                f"vs not-divorced={mean_if_not:.2f}"
            ),
        }
    )

    return pd.DataFrame(rows)


def correlation_with_target(df: pd.DataFrame) -> pd.DataFrame:
    """Point-biserial (Pearson) correlation of each numeric feature with the target."""
    numeric_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    corrs = (
        df[numeric_cols + [TARGET_COL]]
        .corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    return corrs.rename("correlation_with_target").to_frame()


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def make_data_bundle(df: pd.DataFrame) -> DataBundle:
    """
    Produce the leakage-safe feature matrix / target, quality + leakage
    reports, and a single stratified train(dev)/test split (80/20).

    The dev set (X_train/y_train here) is further split internally by
    train_models.py for cross-validation and hyper-parameter tuning; the
    test set returned here is NEVER touched until final evaluation.
    """
    quality_report = build_quality_report(df)
    leakage_report = build_leakage_report(df)

    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    logger.info(
        f"Split -> dev(train+val): {X_train.shape}, test(held-out): {X_test.shape}"
    )
    logger.info(
        f"Class balance | dev: {y_train.mean():.3f} divorced, "
        f"test: {y_test.mean():.3f} divorced"
    )

    return DataBundle(
        df_raw=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        quality_report=quality_report,
        leakage_report=leakage_report,
    )


# --------------------------------------------------------------------------- #
# Preprocessing pipeline builders (used inside model Pipelines / CV folds)
# --------------------------------------------------------------------------- #
def get_feature_lists(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric = [c for c in NUMERIC_FEATURES if c in X.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    return numeric, categorical


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    numeric_imputer: str = "median",
    scaler: str = "standard",
) -> ColumnTransformer:
    """
    Build a ColumnTransformer with configurable numeric imputation + scaling
    and one-hot encoding for categoricals (no genuine ordinal categories exist
    in this schema, so one-hot is used throughout).

    numeric_imputer: 'median' | 'mean' | 'knn'
    scaler: 'standard' | 'robust' | 'minmax' | 'none'
    """
    if numeric_imputer == "median":
        num_imputer = SimpleImputer(strategy="median")
    elif numeric_imputer == "mean":
        num_imputer = SimpleImputer(strategy="mean")
    elif numeric_imputer == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    else:
        raise ValueError(f"Unknown numeric_imputer: {numeric_imputer}")

    if scaler == "standard":
        scale_step = StandardScaler()
    elif scaler == "robust":
        scale_step = RobustScaler()
    elif scaler == "minmax":
        scale_step = MinMaxScaler()
    elif scaler == "none":
        scale_step = "passthrough"
    else:
        raise ValueError(f"Unknown scaler: {scaler}")

    numeric_pipeline = Pipeline(
        steps=[("imputer", num_imputer), ("scaler", scale_step)]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def get_output_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Best-effort retrieval of post-transform feature names (fitted transformer)."""
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return []
