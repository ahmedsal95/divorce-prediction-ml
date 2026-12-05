"""
common.py
---------
Shared helpers for the advanced analyses.

All advanced outputs go to outputs/advanced/{tables,figures} so that the
original pipeline outputs are never overwritten. Every analysis re-uses the
exact leakage-safe 80/20 split (RANDOM_SEED = 42) of the main pipeline and the
tuned pipelines saved in outputs/models/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .. import data_preprocessing as dp  # noqa: E402
from ..utils import MODELS_DIR, OUTPUTS_DIR, PREDICTIONS_DIR, RANDOM_SEED, get_logger, save_table  # noqa: E402

ADV_DIR = OUTPUTS_DIR / "advanced"
ADV_TABLES = ADV_DIR / "tables"
ADV_FIGURES = ADV_DIR / "figures"
ADV_MODELS = ADV_DIR / "models"
ADV_PRED = ADV_DIR / "predictions"
for _d in (ADV_TABLES, ADV_FIGURES, ADV_MODELS, ADV_PRED):
    _d.mkdir(parents=True, exist_ok=True)

logger = get_logger("advanced")

# Display name -> file stem used by the main pipeline
SIX_MODELS: Dict[str, str] = {
    "CatBoost": "CatBoost",
    "SVM (RBF)": "SVM_RBF_probability",
    "XGBoost": "XGBoost",
    "Logistic Regression": "LogisticRegression",
    "LightGBM": "LightGBM",
    "TabNet": "TabNet",
}
CONVENTIONAL = [k for k in SIX_MODELS if k != "TabNet"]

MODEL_COLORS = {
    "CatBoost": "#1f3a5f",
    "SVM (RBF)": "#2a9d8f",
    "XGBoost": "#e76f51",
    "Logistic Regression": "#8d99ae",
    "LightGBM": "#f4a261",
    "TabNet": "#6a4c93",
}

# Conceptual feature groups used for the ablation analysis
FEATURE_GROUPS: Dict[str, List[str]] = {
    "Relationship behaviour": [
        "criticism",
        "contempt",
        "defensiveness",
        "stonewalling",
        "repair_attempt_success",
        "positive_negative_ratio",
        "conflict_frequency_weekly",
        "shared_activities_weekly",
    ],
    "Marital history & demographics": [
        "marriage_number",
        "age_at_marriage",
        "age_gap_years",
        "n_children",
        "child_before_marriage",
        "cohabited_before",
        "premarital_counseling",
        "education_level",
        "religious_attendance",
    ],
    "Socioeconomic": [
        "household_income_usd",
        "financial_stress",
        "both_employed",
    ],
}
GOTTMAN_FOUR = ["criticism", "contempt", "defensiveness", "stonewalling"]

PRETTY = {
    "marriage_number": "Marriage number",
    "age_at_marriage": "Age at marriage",
    "age_gap_years": "Age gap",
    "household_income_usd": "Household income",
    "financial_stress": "Financial stress",
    "both_employed": "Both employed",
    "cohabited_before": "Cohabited before",
    "premarital_counseling": "Premarital counselling",
    "child_before_marriage": "Child before marriage",
    "n_children": "Number of children",
    "criticism": "Criticism",
    "contempt": "Contempt",
    "defensiveness": "Defensiveness",
    "stonewalling": "Stonewalling",
    "repair_attempt_success": "Repair-attempt success",
    "positive_negative_ratio": "Positive-to-negative ratio",
    "conflict_frequency_weekly": "Conflicts per week",
    "shared_activities_weekly": "Shared activities per week",
    "education_level": "Education level",
    "religious_attendance": "Religious attendance",
}

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 110})


def pretty(name: str) -> str:
    """Human-readable label for a raw or one-hot-encoded feature name."""
    name = name.replace("num__", "").replace("cat__", "")
    for k, v in PRETTY.items():
        if name == k:
            return v
        if name.startswith(k + "_"):
            return f"{v}: {name[len(k) + 1:].replace('_', ' ')}"
    return name


def load_split():
    """Return (df_raw, X_train, X_test, y_train, y_test) -- identical to main.py."""
    df = dp.load_data()
    b = dp.make_data_bundle(df)
    return df, b.X_train, b.X_test, b.y_train, b.y_test


def load_pipeline(display_name: str):
    return joblib.load(MODELS_DIR / f"{SIX_MODELS[display_name]}.joblib")


def load_test_predictions(display_name: str) -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    p = pd.read_csv(PREDICTIONS_DIR / f"{SIX_MODELS[display_name]}_test_predictions.csv", index_col=0)
    return p["y_true"].to_numpy(), p["y_proba_divorced"].to_numpy(), p.index


def save(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = ADV_TABLES / f"{name}.csv"
    save_table(df, path, index=index)
    logger.info(f"  table -> {path.relative_to(OUTPUTS_DIR)}")
    return path


def savefig(fig, name: str) -> Path:
    path = ADV_FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"  figure -> {path.relative_to(OUTPUTS_DIR)}")
    return path


def rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    return np.random.default_rng(seed)
