"""
ablation_robustness.py
----------------------
1. Feature-group ablation (CatBoost and logistic regression, tuned
   hyperparameters fixed): each group alone, all-but-one-group, and removal of
   the two marital-history variables. 5x2 repeated CV on dev + test ROC-AUC
   with paired-bootstrap CI of the difference from the full model.
2. Seed stability: 10 alternative stratified 80/20 splits.
3. Learning curves: training-set size from 170 (size of the UCI Divorce
   Predictors Scale dataset) to the full development set.
4. Subgroup / fairness analysis of the CatBoost test predictions.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .. import data_preprocessing as dp
from ..utils import RANDOM_SEED
from .common import (
    FEATURE_GROUPS,
    GOTTMAN_FOUR,
    MODEL_COLORS,
    load_pipeline,
    load_split,
    load_test_predictions,
    logger,
    plt,
    save,
    savefig,
)

ALL = dp.ALL_FEATURES


def _pipe_for(model_name: str, cols):
    base = load_pipeline(model_name)
    num = [c for c in dp.NUMERIC_FEATURES if c in cols]
    cat = [c for c in dp.CATEGORICAL_FEATURES if c in cols]
    return Pipeline([("preprocessor", dp.build_preprocessor(num, cat)), ("clf", clone(base.named_steps["clf"]))])


def _fit_score(pipe, Xtr, ytr, Xte, yte):
    est = clone(pipe).fit(Xtr, ytr)
    return roc_auc_score(yte, est.predict_proba(Xte)[:, 1]), est


# --------------------------------------------------------------------------- #
def ablation():
    logger.info("[ablation] feature-group ablation")
    _, X_train, X_test, y_train, y_test = load_split()
    beh, dem, soc = (FEATURE_GROUPS[k] for k in FEATURE_GROUPS)
    configs = {
        "All 20 features": ALL,
        "Relationship behaviour only (8)": beh,
        "Gottman Four Horsemen only (4)": GOTTMAN_FOUR,
        "Marital history & demographics only (9)": dem,
        "Socioeconomic only (3)": soc,
        "All − relationship behaviour": [c for c in ALL if c not in beh],
        "All − marital history & demographics": [c for c in ALL if c not in dem],
        "All − socioeconomic": [c for c in ALL if c not in soc],
        "All − marriage number": [c for c in ALL if c != "marriage_number"],
        "All − age at marriage": [c for c in ALL if c != "age_at_marriage"],
        "All − marriage number & age at marriage": [c for c in ALL if c not in ("marriage_number", "age_at_marriage")],
    }
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED).split(X_train, y_train))
    rng = np.random.default_rng(RANDOM_SEED)
    boot_idx = [rng.integers(0, len(y_test), len(y_test)) for _ in range(1000)]
    yt = y_test.to_numpy()
    rows, test_probs = [], {}
    for model in ["CatBoost", "Logistic Regression"]:
        for cname, cols in configs.items():
            t0 = time.time()
            pipe = _pipe_for(model, cols)
            cv_scores = Parallel(n_jobs=5 if model == "Logistic Regression" else 2)(
                delayed(lambda tr, te: _fit_score(pipe, X_train.iloc[tr][cols], y_train.iloc[tr], X_train.iloc[te][cols], y_train.iloc[te])[0])(tr, te)
                for tr, te in cv
            )
            est = clone(pipe).fit(X_train[cols], y_train)
            p = est.predict_proba(X_test[cols])[:, 1]
            test_probs[(model, cname)] = p
            rows.append({"Model": model, "Feature set": cname, "n features": len(cols),
                         "CV ROC-AUC mean": np.mean(cv_scores), "CV ROC-AUC SD": np.std(cv_scores, ddof=1),
                         "Test ROC-AUC": roc_auc_score(yt, p)})
            logger.info(f"   {model} | {cname}: CV {np.mean(cv_scores):.4f} ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows)
    # paired bootstrap of ΔAUC vs full model
    lo, hi = [], []
    for _, r in res.iterrows():
        full = test_probs[(r["Model"], "All 20 features")]
        cur = test_probs[(r["Model"], r["Feature set"])]
        d = [roc_auc_score(yt[i], cur[i]) - roc_auc_score(yt[i], full[i]) for i in boot_idx]
        lo.append(np.percentile(d, 2.5))
        hi.append(np.percentile(d, 97.5))
    res["Test ΔAUC vs full"] = res["Test ROC-AUC"] - res.apply(lambda r: res[(res.Model == r.Model) & (res["Feature set"] == "All 20 features")]["Test ROC-AUC"].iloc[0], axis=1)
    res["ΔAUC 95% CI low"], res["ΔAUC 95% CI high"] = lo, hi
    save(res, "D1_feature_group_ablation")

    fig, ax = plt.subplots(figsize=(8, 5.6))
    order = list(configs)[::-1]
    for k, model in enumerate(["CatBoost", "Logistic Regression"]):
        d = res[res.Model == model].set_index("Feature set").loc[order]
        yy = np.arange(len(order)) + (0.18 if k == 0 else -0.18)
        ax.errorbar(d["CV ROC-AUC mean"], yy, xerr=d["CV ROC-AUC SD"], fmt="o", color=MODEL_COLORS[model], capsize=3, label=model)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=9)
    ax.axvline(res[(res.Model == "CatBoost") & (res["Feature set"] == "All 20 features")]["CV ROC-AUC mean"].iloc[0], color="grey", ls="--", lw=1)
    ax.set_xlabel("Cross-validated ROC-AUC (mean ± SD, 5 × 2 folds)")
    ax.set_title("Feature-group ablation")
    ax.legend(fontsize=9, loc="lower left")
    savefig(fig, "D1_feature_group_ablation")


# --------------------------------------------------------------------------- #
def seed_stability():
    logger.info("[robustness] seed stability (10 alternative splits)")
    df = dp.load_data()
    X, y = df[ALL], df["divorced"].astype(int)
    models = ["CatBoost", "XGBoost", "LightGBM", "Logistic Regression"]
    rows = []
    for seed in range(10):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1000 + seed)
        for m in models:
            est = clone(load_pipeline(m)).fit(Xtr, ytr)
            p = est.predict_proba(Xte)[:, 1]
            pred = (p >= 0.5).astype(int)
            rows.append({"Split seed": 1000 + seed, "Model": m, "ROC-AUC": roc_auc_score(yte, p),
                         "Accuracy": np.mean(pred == yte), "Sensitivity": pred[yte == 1].mean(), "Specificity": 1 - pred[yte == 0].mean()})
        logger.info(f"   seed {seed} done")
    res = pd.DataFrame(rows)
    save(res, "D2_seed_stability_raw")
    res["Rank by AUC"] = res.groupby("Split seed")["ROC-AUC"].rank(ascending=False)
    summ = res.groupby("Model").agg(**{
        "ROC-AUC mean": ("ROC-AUC", "mean"), "ROC-AUC SD": ("ROC-AUC", "std"),
        "ROC-AUC min": ("ROC-AUC", "min"), "ROC-AUC max": ("ROC-AUC", "max"),
        "Accuracy mean": ("Accuracy", "mean"), "Accuracy SD": ("Accuracy", "std"),
        "Mean rank": ("Rank by AUC", "mean"), "Times ranked 1st": ("Rank by AUC", lambda s: int((s == 1).sum())),
    }).sort_values("ROC-AUC mean", ascending=False).reset_index()
    save(summ, "D2_seed_stability_summary")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in models:
        d = res[res.Model == m]
        ax.plot(range(10), d["ROC-AUC"], "o-", color=MODEL_COLORS[m], label=m, ms=4)
    ax.set(xlabel="Alternative split (seed index)", ylabel="Test ROC-AUC", title="Stability across 10 random train/test splits")
    ax.legend(fontsize=8)
    savefig(fig, "D2_seed_stability")


# --------------------------------------------------------------------------- #
def learning_curves():
    logger.info("[robustness] learning curves")
    _, X_train, X_test, y_train, y_test = load_split()
    sizes = [170, 500, 1000, 2500, 5000, 10000, 20000, len(X_train)]
    rows = []
    for m in ["CatBoost", "Logistic Regression"]:
        base = load_pipeline(m)
        for n in sizes:
            reps = 1 if n == len(X_train) else 5
            for r in range(reps):
                if n == len(X_train):
                    Xs, ys = X_train, y_train
                else:
                    Xs, _, ys, _ = train_test_split(X_train, y_train, train_size=n, stratify=y_train, random_state=r)
                est = clone(base).fit(Xs, ys)
                rows.append({"Model": m, "Training size": n, "Repeat": r,
                             "Train ROC-AUC": roc_auc_score(ys, est.predict_proba(Xs)[:, 1]),
                             "Test ROC-AUC": roc_auc_score(y_test, est.predict_proba(X_test)[:, 1]),
                             "Test accuracy": np.mean(est.predict(X_test) == y_test)})
            logger.info(f"   {m} n={n} done")
    res = pd.DataFrame(rows)
    save(res, "D3_learning_curves_raw")
    summ = res.groupby(["Model", "Training size"]).agg(**{
        "Train ROC-AUC": ("Train ROC-AUC", "mean"), "Test ROC-AUC mean": ("Test ROC-AUC", "mean"),
        "Test ROC-AUC SD": ("Test ROC-AUC", "std"), "Test accuracy mean": ("Test accuracy", "mean")}).reset_index()
    save(summ, "D3_learning_curves_summary")
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for m in ["CatBoost", "Logistic Regression"]:
        d = summ[summ.Model == m]
        ax.errorbar(d["Training size"], d["Test ROC-AUC mean"], yerr=d["Test ROC-AUC SD"].fillna(0), fmt="o-", color=MODEL_COLORS[m], capsize=3, label=f"{m} — test")
        ax.plot(d["Training size"], d["Train ROC-AUC"], "--", color=MODEL_COLORS[m], alpha=0.6, label=f"{m} — training")
    ax.axvline(170, color="crimson", ls=":", lw=1.2)
    ax.text(185, ax.get_ylim()[0] + 0.01, "n = 170\n(UCI DPS size)", color="crimson", fontsize=8)
    ax.set_xscale("log")
    ax.set(xlabel="Training-set size (log scale)", ylabel="ROC-AUC", title="Learning curves")
    ax.legend(fontsize=8)
    savefig(fig, "D3_learning_curves")


# --------------------------------------------------------------------------- #
def subgroups():
    logger.info("[fairness] subgroup analysis of CatBoost test predictions")
    _, _, X_test, _, _ = load_split()
    y, p, idx = load_test_predictions("CatBoost")
    X = X_test.loc[idx]
    pred = (p >= 0.5).astype(int)
    attrs = {
        "Education level": X["education_level"].str.replace("less_than_hs", "less than high school").str.replace("_", " "),
        "Religious attendance": X["religious_attendance"],
        "Marriage number": X["marriage_number"].astype(str),
        "Age at marriage": pd.cut(X["age_at_marriage"], [0, 24, 34, 200], labels=["< 25", "25–34", "≥ 35"]).astype(str),
        "Household income": pd.qcut(X["household_income_usd"], 3, labels=["Low tertile", "Middle tertile", "High tertile"]).astype(str),
        "Children": np.where(X["n_children"] > 0, "≥ 1 child", "No children"),
    }
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for attr, g in attrs.items():
        g = np.asarray(g)
        for lvl in sorted(pd.unique(g)):
            m = g == lvl
            yy, pp, pr = y[m], p[m], pred[m]
            boots = []
            for _ in range(500):
                i = rng.integers(0, m.sum(), m.sum())
                if yy[i].min() != yy[i].max():
                    boots.append(roc_auc_score(yy[i], pp[i]))
            rows.append({"Attribute": attr, "Group": lvl, "n": int(m.sum()), "Prevalence": yy.mean(),
                         "ROC-AUC": roc_auc_score(yy, pp), "AUC 95% CI low": np.percentile(boots, 2.5), "AUC 95% CI high": np.percentile(boots, 97.5),
                         "Sensitivity (TPR)": pr[yy == 1].mean(), "False-positive rate": pr[yy == 0].mean(),
                         "Precision (PPV)": yy[pr == 1].mean() if pr.sum() else np.nan,
                         "Predicted positive rate": pr.mean(), "Observed/Expected": yy.mean() / pp.mean(), "Brier score": brier_score_loss(yy, pp)})
    res = pd.DataFrame(rows)
    save(res, "D4_subgroup_performance")
    gaps = res.groupby("Attribute").agg(**{
        "AUC range": ("ROC-AUC", lambda s: s.max() - s.min()),
        "Equal-opportunity gap (TPR max−min)": ("Sensitivity (TPR)", lambda s: s.max() - s.min()),
        "FPR gap (max−min)": ("False-positive rate", lambda s: s.max() - s.min()),
        "Demographic-parity gap": ("Predicted positive rate", lambda s: s.max() - s.min()),
        "O/E range": ("Observed/Expected", lambda s: f"{s.min():.2f}–{s.max():.2f}")}).reset_index()
    save(gaps, "D4_fairness_gaps")

    fig, ax = plt.subplots(figsize=(7, 7))
    labels = []
    k = 0
    for attr in attrs:
        d = res[res.Attribute == attr]
        for _, r in d.iterrows():
            ax.errorbar(r["ROC-AUC"], k, xerr=[[r["ROC-AUC"] - r["AUC 95% CI low"]], [r["AUC 95% CI high"] - r["ROC-AUC"]]], fmt="o", color="#1f3a5f", capsize=3)
            labels.append(f"{attr}: {r['Group']} (n={r['n']:,})")
            k += 1
        k += 0.6
    pos = []
    k = 0
    for attr in attrs:
        n_l = (res.Attribute == attr).sum()
        pos += list(np.arange(k, k + n_l))
        k += n_l + 0.6
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    overall = roc_auc_score(y, p)
    ax.axvline(overall, color="crimson", ls="--", lw=1, label=f"Overall AUC = {overall:.3f}")
    ax.set_xlabel("ROC-AUC (95% bootstrap CI)")
    ax.set_title("CatBoost performance across subgroups (test set)")
    ax.legend(fontsize=8)
    savefig(fig, "D4_subgroup_auc")


def run():
    subgroups()
    ablation()
    seed_stability()
    learning_curves()


if __name__ == "__main__":
    run()
