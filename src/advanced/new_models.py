"""
new_models.py
-------------
Additional modelling approaches (torch-free; the FT-Transformer runs in its own
process -- see ft_transformer_runner.py -- because of the torch/xgboost libomp
conflict documented in src/tabnet_runner.py).

1. Explainable Boosting Machine (EBM, glass-box GA2M) + its shape functions.
2. Ensembles: soft voting and stacking (logistic meta-learner) of CatBoost,
   XGBoost, LightGBM and logistic regression.
3. Bayesian hyperparameter optimisation (Optuna TPE) for CatBoost and
   LightGBM with NESTED cross-validation (outer 5-fold / inner 3-fold) for an
   unbiased performance estimate, then a final Optuna search on the full
   development set evaluated once on the test set.
4. Supplementary benchmark of all 13 models from the main pipeline.
"""

from __future__ import annotations

import time

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from .. import data_preprocessing as dp
from ..utils import RANDOM_SEED, TABLES_DIR, compute_full_metrics
from .common import ADV_PRED, load_pipeline, load_split, logger, plt, pretty, save, savefig

optuna.logging.set_verbosity(optuna.logging.WARNING)
CV10 = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)


def _row(name, y, p, cv_scores=None, extra=None):
    m = compute_full_metrics(y, (p >= 0.5).astype(int), p)
    r = {"Model": name}
    if cv_scores is not None:
        r["CV ROC-AUC mean"] = np.mean(cv_scores)
        r["CV ROC-AUC SD"] = np.std(cv_scores, ddof=1)
    r.update({"Test accuracy": m["accuracy"], "Test sensitivity": m["recall"], "Test specificity": m["specificity"],
              "Test precision": m["precision"], "Test F1": m["f1"], "Test ROC-AUC": m["roc_auc"], "Test PR-AUC": m["pr_auc"],
              "Test Brier": m["brier_score"]})
    if extra:
        r.update(extra)
    return r


# --------------------------------------------------------------------------- #
def ebm(X_train, X_test, y_train, y_test):
    logger.info("[new models] Explainable Boosting Machine")
    t0 = time.time()
    base = ExplainableBoostingClassifier(interactions=10, random_state=RANDOM_SEED, n_jobs=-1)
    cv = cross_val_score(clone(base), X_train, y_train, cv=CV10, scoring="roc_auc", n_jobs=1)
    model = clone(base).fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    logger.info(f"   EBM done ({time.time() - t0:.0f}s): CV {cv.mean():.4f}, test {roc_auc_score(y_test, p):.4f}")
    gl = model.explain_global()
    d = gl.data()
    imp = pd.DataFrame({"Term": [pretty(n.replace(" & ", " × ")) if " & " not in n else " × ".join(pretty(t) for t in n.split(" & ")) for n in d["names"]],
                        "Mean |score| (log-odds)": d["scores"]}).sort_values("Mean |score| (log-odds)", ascending=False)
    save(imp, "F1_ebm_term_importance")
    fig, ax = plt.subplots(figsize=(7, 6.5))
    top = imp.head(20)[::-1]
    ax.barh(top["Term"], top["Mean |score| (log-odds)"], color=["#e76f51" if "×" in t else "#1f3a5f" for t in top["Term"]])
    ax.set(xlabel="Mean absolute contribution (log-odds)", title="EBM term importance (orange = pairwise interaction)")
    plt.setp(ax.get_yticklabels(), fontsize=8)
    savefig(fig, "F1_ebm_term_importance")

    names = list(d["names"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, f in zip(axes, ["marriage_number", "age_at_marriage", "contempt"]):
        k = names.index(f)
        dd = gl.data(k)
        x = np.asarray(dd["names"], dtype=float)
        s = np.asarray(dd["scores"], dtype=float)
        if len(x) == len(s) + 1:
            ax.stairs(s, x, color="#1f3a5f", lw=1.8, baseline=None)
        else:
            ax.plot(x[: len(s)], s, "o-", color="#1f3a5f")
        ax.axhline(0, color="grey", lw=0.7)
        ax.set(title=pretty(f), xlabel=pretty(f), ylabel="EBM shape function (log-odds)")
    fig.tight_layout()
    savefig(fig, "F1_ebm_shape_functions")
    return _row("Explainable Boosting Machine", y_test.to_numpy(), p, cv), p


# --------------------------------------------------------------------------- #
def ensembles(X_train, X_test, y_train, y_test):
    logger.info("[new models] voting + stacking ensembles")
    members = [(n.replace(" ", "_"), clone(load_pipeline(n))) for n in ["CatBoost", "XGBoost", "LightGBM", "Logistic Regression"]]
    out = []
    preds = {}
    for name, est in [
        ("Soft-voting ensemble", VotingClassifier(members, voting="soft", n_jobs=1)),
        ("Stacking ensemble (LR meta-learner)", StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000),
                                                                   cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED),
                                                                   stack_method="predict_proba", n_jobs=1)),
    ]:
        t0 = time.time()
        cv = cross_val_score(clone(est), X_train, y_train, cv=CV10, scoring="roc_auc", n_jobs=2)
        fit = clone(est).fit(X_train, y_train)
        p = fit.predict_proba(X_test)[:, 1]
        preds[name] = p
        extra = {}
        if name.startswith("Stacking"):
            coefs = fit.final_estimator_.coef_[0]
            extra = {"Meta-learner weights": "; ".join(f"{n.split('_')[0]}={c:.2f}" for (n, _), c in zip(members, coefs))}
        out.append(_row(name, y_test.to_numpy(), p, cv, extra))
        logger.info(f"   {name} done ({time.time() - t0:.0f}s): CV {cv.mean():.4f}, test {roc_auc_score(y_test, p):.4f}")
    return out, preds


# --------------------------------------------------------------------------- #
def _cat_space(trial):
    return dict(iterations=trial.suggest_int("iterations", 200, 1200, step=50), depth=trial.suggest_int("depth", 3, 9),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
                random_strength=trial.suggest_float("random_strength", 0.1, 10, log=True),
                bagging_temperature=trial.suggest_float("bagging_temperature", 0, 2))


def _lgb_space(trial):
    return dict(n_estimators=trial.suggest_int("n_estimators", 100, 1500, step=50), num_leaves=trial.suggest_int("num_leaves", 7, 127, log=True),
                learning_rate=trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
                subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))


def _make(kind, params):
    num, cat = dp.NUMERIC_FEATURES, dp.CATEGORICAL_FEATURES
    clf = (CatBoostClassifier(verbose=0, random_state=RANDOM_SEED, thread_count=8, **params) if kind == "CatBoost"
           else LGBMClassifier(random_state=RANDOM_SEED, verbose=-1, n_jobs=8, **params))
    return Pipeline([("preprocessor", dp.build_preprocessor(num, cat)), ("clf", clf)])


def _tune(kind, X, y, n_trials, seed):
    space = _cat_space if kind == "CatBoost" else _lgb_space
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)

    def objective(trial):
        return cross_val_score(_make(kind, space(trial)), X, y, cv=inner, scoring="roc_auc", n_jobs=1).mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study


def optuna_nested(X_train, X_test, y_train, y_test):
    logger.info("[new models] Optuna TPE with nested CV")
    rows, final_rows, preds = [], [], {}
    outer = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    for kind, n_trials in [("LightGBM", 30), ("CatBoost", 25)]:
        t0 = time.time()
        for k, (tr, te) in enumerate(outer.split(X_train, y_train)):
            st = _tune(kind, X_train.iloc[tr], y_train.iloc[tr], n_trials, RANDOM_SEED + k)
            est = _make(kind, st.best_params).fit(X_train.iloc[tr], y_train.iloc[tr])
            auc = roc_auc_score(y_train.iloc[te], est.predict_proba(X_train.iloc[te])[:, 1])
            rows.append({"Model": kind, "Outer fold": k + 1, "Inner best CV AUC": st.best_value, "Outer-fold AUC": auc, **st.best_params})
            logger.info(f"   {kind} outer fold {k + 1}: inner {st.best_value:.4f} | outer {auc:.4f} ({time.time() - t0:.0f}s)")
        st = _tune(kind, X_train, y_train, n_trials + 10, RANDOM_SEED)
        est = _make(kind, st.best_params).fit(X_train, y_train)
        p = est.predict_proba(X_test)[:, 1]
        preds[f"{kind} (Optuna)"] = p
        nested = [r["Outer-fold AUC"] for r in rows if r["Model"] == kind]
        final_rows.append(_row(f"{kind} (Optuna TPE, nested CV)", y_test.to_numpy(), p, nested,
                               {"Final hyperparameters": "; ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in st.best_params.items())}))
        logger.info(f"   {kind} final test AUC {roc_auc_score(y_test, p):.4f}")
    save(pd.DataFrame(rows), "F3_optuna_nested_cv_folds")
    return final_rows, preds


# --------------------------------------------------------------------------- #
def supplementary_benchmark():
    logger.info("[new models] supplementary 13-model benchmark table")
    cv = pd.read_csv(TABLES_DIR / "03_cv_results_all_models.csv")
    te = pd.read_csv(TABLES_DIR / "05_final_test_comparison.csv")
    m = te.merge(cv[["model", "roc_auc_mean", "roc_auc_std", "f1_mean", "accuracy_mean"]], on="model", how="left")
    m = m.rename(columns={"model": "Model", "roc_auc_mean": "CV ROC-AUC mean", "roc_auc_std": "CV ROC-AUC SD", "f1_mean": "CV F1 mean",
                          "accuracy_mean": "CV accuracy mean", "accuracy": "Test accuracy", "balanced_accuracy": "Test balanced accuracy",
                          "precision": "Test precision", "recall": "Test sensitivity", "specificity": "Test specificity", "f1": "Test F1",
                          "mcc": "Test MCC", "roc_auc": "Test ROC-AUC", "pr_auc": "Test PR-AUC", "log_loss": "Test log loss", "brier_score": "Test Brier"})
    m = m.sort_values("Test ROC-AUC", ascending=False)
    save(m, "F4_supplementary_all_models_benchmark")


def run():
    _, X_train, X_test, y_train, y_test = load_split()
    supplementary_benchmark()
    rows = []
    r, p_ebm = ebm(X_train, X_test, y_train, y_test)
    rows.append(r)
    save(pd.DataFrame(rows), "F2_new_models_performance")
    ens_rows, ens_preds = ensembles(X_train, X_test, y_train, y_test)
    rows += ens_rows
    save(pd.DataFrame(rows), "F2_new_models_performance")
    opt_rows, opt_preds = optuna_nested(X_train, X_test, y_train, y_test)
    rows += opt_rows
    save(pd.DataFrame(rows), "F2_new_models_performance")
    allp = {"Explainable Boosting Machine": p_ebm, **ens_preds, **opt_preds}
    pd.DataFrame(allp, index=X_test.index).assign(y_true=y_test.to_numpy()).to_csv(ADV_PRED / "new_models_test_predictions.csv")


if __name__ == "__main__":
    run()
