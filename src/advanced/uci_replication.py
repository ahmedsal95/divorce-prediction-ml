"""
uci_replication.py
------------------
External replication on REAL survey data: the UCI Divorce Predictors Scale
(DPS) dataset (Yöntem et al., 2019; 170 Turkish participants, 84 divorced /
86 married, 54 Gottman-based items rated 0-4; CC BY 4.0;
https://doi.org/10.24432/C53W5P).

The feature spaces differ (54 questionnaire items vs. 20 marriage-record
variables), so this is a replication of the *framework* (same model families,
same leakage-safe pipeline, same interpretability tools) and of the
*construct-level* findings (Gottman conflict behaviours), not of the trained
model.

Because n = 170, a single hold-out split would be unstable: performance is
estimated by 10 x repeated stratified 5-fold CV (50 folds) with fixed,
conservative hyperparameters (no tuning on the evaluation folds).

Also reported:
  * single-item discrimination (how separable the classes are),
  * accuracy reached with only the top-k items (selection inside CV),
  * Gottman-aligned item clusters used alone,
  * SHAP item importance aggregated by cluster.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ..utils import PROJECT_ROOT, RANDOM_SEED
from .common import logger, plt, save, savefig

DATA = PROJECT_ROOT / "data" / "external" / "uci_divorce_predictors" / "raw" / "divorce.csv"

# Content-based grouping of the 54 DPS items onto Gottman constructs (grouping
# by the present authors from the item wording; not the published factor
# structure of the scale).
CLUSTERS = {
    "Repair attempts (1–4)": range(1, 5),
    "Shared time & meaning (5–20)": range(5, 21),
    "Love maps / partner knowledge (21–30)": range(21, 31),
    "Criticism, contempt & harsh start-up (31–41)": range(31, 42),
    "Stonewalling / withdrawal (42–47)": range(42, 48),
    "Defensiveness (48–51)": range(48, 52),
    "Criticism of partner's inadequacy (52–54)": range(52, 55),
}

def _models():
    return {
        "CatBoost": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_state=RANDOM_SEED, thread_count=4),
        "SVM (RBF)": Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1.0, gamma="scale", probability=True, random_state=RANDOM_SEED))]),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, n_jobs=4, random_state=RANDOM_SEED, verbosity=0),
        "Logistic Regression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=5000))]),
        "LightGBM": LGBMClassifier(n_estimators=200, num_leaves=7, learning_rate=0.05, min_child_samples=5, verbose=-1, random_state=RANDOM_SEED),
    }


def _spec(est, X, y):
    p = est.predict(X)
    return np.mean(p[y == 0] == 0)


def run():
    logger.info("[UCI] external replication on the Divorce Predictors Scale data")
    df = pd.read_csv(DATA, sep=";")
    X = df.drop(columns="Class")
    X.columns = [f"Item {c.replace('Atr', '')}" for c in X.columns]
    y = df["Class"].astype(int)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_SEED)
    scoring = {"accuracy": "accuracy", "roc_auc": "roc_auc", "sensitivity": "recall", "f1": "f1", "specificity": _spec}

    # 1. model comparison
    rows = []
    for name, est in _models().items():
        r = cross_validate(est, X, y, cv=cv, scoring=scoring, n_jobs=4)
        row = {"Model": name}
        for k in ["accuracy", "sensitivity", "specificity", "f1", "roc_auc"]:
            s = r[f"test_{k}"]
            row[f"{k.replace('_', '-').upper() if k == 'roc_auc' else k.capitalize()} mean"] = s.mean()
            row[f"{k.replace('_', '-').upper() if k == 'roc_auc' else k.capitalize()} SD"] = s.std(ddof=1)
        rows.append(row)
        logger.info(f"   {name}: accuracy {row['Accuracy mean']:.3f}, AUC {row['ROC-AUC mean']:.3f}")
    save(pd.DataFrame(rows), "G1_uci_model_performance")

    # 2. single-item separability
    single = pd.DataFrame({"Item": X.columns, "Single-item ROC-AUC": [roc_auc_score(y, X[c]) for c in X.columns],
                           "Mean (divorced)": X[y == 1].mean().values, "Mean (married)": X[y == 0].mean().values})
    single["|AUC − 0.5|"] = (single["Single-item ROC-AUC"] - 0.5).abs()
    single = single.sort_values("|AUC − 0.5|", ascending=False)
    save(single, "G2_uci_single_item_auc")

    # 3. top-k items (selection inside each CV training fold)
    rows = []
    for k in [1, 2, 3, 5, 10, 20, 54]:
        pipe = Pipeline([("sel", SelectKBest(f_classif, k=k)), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=5000))])
        r = cross_validate(pipe, X, y, cv=cv, scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"}, n_jobs=4)
        rows.append({"Number of items": k, "Accuracy mean": r["test_accuracy"].mean(), "Accuracy SD": r["test_accuracy"].std(ddof=1),
                     "ROC-AUC mean": r["test_roc_auc"].mean()})
    save(pd.DataFrame(rows), "G3_uci_topk_items")

    # 4. construct clusters alone
    rows = []
    for cname, items in CLUSTERS.items():
        cols = [f"Item {i}" for i in items]
        pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.1, max_iter=5000))])
        r = cross_validate(pipe, X[cols], y, cv=cv, scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"}, n_jobs=4)
        rows.append({"Item cluster": cname, "Items": len(cols), "Accuracy mean": r["test_accuracy"].mean(),
                     "Accuracy SD": r["test_accuracy"].std(ddof=1), "ROC-AUC mean": r["test_roc_auc"].mean()})
    save(pd.DataFrame(rows), "G4_uci_construct_clusters")

    # 5. SHAP (CatBoost on all 170 -- descriptive)
    cb = clone(_models()["CatBoost"]).fit(X, y)
    sv = shap.TreeExplainer(cb).shap_values(X)
    imp = pd.DataFrame({"Item": X.columns, "Mean |SHAP|": np.abs(sv).mean(0)}).sort_values("Mean |SHAP|", ascending=False)
    item_to_cluster = {f"Item {i}": c for c, items in CLUSTERS.items() for i in items}
    imp["Cluster"] = imp["Item"].map(item_to_cluster)
    save(imp, "G5_uci_shap_items")
    grp = imp.groupby("Cluster")["Mean |SHAP|"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False).reset_index()
    grp.columns = ["Cluster", "Total mean |SHAP|", "Mean per item", "Items"]
    grp["Share of total (%)"] = 100 * grp["Total mean |SHAP|"] / grp["Total mean |SHAP|"].sum()
    save(grp, "G5_uci_shap_by_cluster")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    top = imp.head(15)[::-1]
    axes[0].barh(top["Item"], top["Mean |SHAP|"], color="#1f3a5f")
    axes[0].set(xlabel="Mean |SHAP| (log-odds)", title="UCI DPS: top-15 items (CatBoost)")
    g = grp[::-1]
    axes[1].barh(g["Cluster"], g["Share of total (%)"], color="#2a9d8f")
    axes[1].set(xlabel="Share of total SHAP importance (%)", title="Importance by Gottman-aligned item cluster")
    plt.setp(axes[1].get_yticklabels(), fontsize=8)
    fig.tight_layout()
    savefig(fig, "G5_uci_shap")


if __name__ == "__main__":
    run()
