"""
calibration.py
--------------
Discrimination curves, probability calibration, decision-curve analysis and
decision-threshold selection.

1. ROC and precision-recall curves for the six proposed classifiers.
2. Calibration: reliability diagrams (10 quantile bins), expected calibration
   error (ECE), calibration-in-the-large (intercept) and calibration slope,
   observed/expected ratio, Brier score.
3. Post-hoc recalibration (Platt / isotonic) fitted ONLY on out-of-fold
   development-set predictions, then applied to the untouched test set.
4. Decision-curve analysis (net benefit) across risk thresholds.
5. Threshold selection on development OOF predictions (Youden J, max-F1,
   sensitivity >= 0.80), evaluated on the test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..utils import RANDOM_SEED, compute_full_metrics
from .common import (
    ADV_PRED,
    MODEL_COLORS,
    SIX_MODELS,
    load_pipeline,
    load_split,
    load_test_predictions,
    logger,
    plt,
    save,
    savefig,
)

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_stats(y, p, n_bins=10):
    # ECE over quantile bins
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    bins[0], bins[-1] = -np.inf, np.inf
    ids = np.digitize(p, bins[1:-1])
    ece = sum(np.abs(y[ids == b].mean() - p[ids == b].mean()) * np.mean(ids == b) for b in range(n_bins) if np.any(ids == b))
    lp = _logit(p)
    slope_fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    citl_fit = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    return {
        "Brier score": brier_score_loss(y, p),
        "ECE (10 quantile bins)": ece,
        "Calibration intercept (CITL)": citl_fit.params[0],
        "Calibration slope": slope_fit.params[1],
        "Observed/Expected ratio": y.mean() / p.mean(),
    }


def curves_and_calibration():
    logger.info("[calibration] ROC/PR curves, reliability diagrams, calibration statistics")
    preds = {m: load_test_predictions(m) for m in SIX_MODELS}
    y = preds["CatBoost"][0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, (_, p, _) in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=MODEL_COLORS[m], lw=1.6, label=f"{m} (AUC = {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=MODEL_COLORS[m], lw=1.6, label=m)
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="False-positive rate (1 − specificity)", ylabel="True-positive rate (sensitivity)", title="ROC curves")
    axes[1].axhline(y.mean(), ls="--", color="grey", lw=1, label=f"Prevalence ({y.mean():.2f})")
    axes[1].set(xlabel="Recall (sensitivity)", ylabel="Precision", title="Precision–recall curves")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower left")
    savefig(fig, "B1_roc_pr_curves")

    rows = []
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect calibration")
    for m, (_, p, _) in preds.items():
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, "o-", ms=4, lw=1.4, color=MODEL_COLORS[m], label=m)
        rows.append({"Classifier": m, **calibration_stats(y, p)})
    ax.set(xlabel="Mean predicted probability", ylabel="Observed proportion divorced", title="Reliability diagram (test set)")
    ax.legend(fontsize=8)
    savefig(fig, "B2_reliability_diagram")
    save(pd.DataFrame(rows), "B2_calibration_statistics")
    return y, preds


def recalibration_and_thresholds(y_test, preds):
    logger.info("[calibration] out-of-fold recalibration + threshold selection (dev set only)")
    _, X_train, X_test, y_train, _ = load_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows, thr_rows = [], []
    oof_store = {}
    for m in ["CatBoost", "XGBoost", "LightGBM", "Logistic Regression"]:
        pipe = load_pipeline(m)
        oof = cross_val_predict(clone(pipe), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        oof_store[m] = oof
        p_test = preds[m][1]
        platt = LogisticRegression(C=1e6).fit(_logit(oof).reshape(-1, 1), y_train)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(oof, y_train)
        variants = {
            "Uncalibrated": p_test,
            "Platt scaling": platt.predict_proba(_logit(p_test).reshape(-1, 1))[:, 1],
            "Isotonic regression": iso.predict(p_test),
        }
        for v, pv in variants.items():
            rows.append({"Classifier": m, "Calibration": v, "ROC-AUC": roc_auc_score(y_test, pv), **calibration_stats(y_test, pv)})

        # thresholds chosen on OOF predictions, applied to test
        fpr, tpr, th = roc_curve(y_train, oof)
        t_youden = th[np.argmax(tpr - fpr)]
        cand = np.linspace(0.05, 0.95, 181)
        t_f1 = cand[np.argmax([f1_score(y_train, (oof >= t).astype(int)) for t in cand])]
        t_sens = th[np.argmax(tpr >= 0.80)]
        for name, t in [("Default 0.5", 0.5), ("Youden J (OOF)", t_youden), ("Max F1 (OOF)", t_f1), ("Sensitivity ≥ 0.80 (OOF)", t_sens)]:
            met = compute_full_metrics(y_test, (p_test >= t).astype(int), p_test)
            thr_rows.append({"Classifier": m, "Threshold rule": name, "Threshold": t,
                             "Accuracy": met["accuracy"], "Sensitivity": met["recall"], "Specificity": met["specificity"],
                             "Precision": met["precision"], "F1-score": met["f1"], "Balanced accuracy": met["balanced_accuracy"]})
    save(pd.DataFrame(rows), "B3_recalibration_results")
    save(pd.DataFrame(thr_rows), "B4_threshold_selection")
    pd.DataFrame(oof_store, index=X_train.index).to_csv(ADV_PRED / "oof_dev_predictions.csv")

    rc = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, m in zip(axes, ["CatBoost", "Logistic Regression"]):
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        p_test = preds[m][1]
        for v, col in [("Uncalibrated", MODEL_COLORS[m]), ("Isotonic regression", "#2a9d8f")]:
            pv = p_test if v == "Uncalibrated" else IsotonicRegression(out_of_bounds="clip").fit(oof_store[m], y_train).predict(p_test)
            frac, mp = calibration_curve(y_test, pv, n_bins=10, strategy="quantile")
            ece = rc[(rc.Classifier == m) & (rc.Calibration == v)]["ECE (10 quantile bins)"].iloc[0]
            ax.plot(mp, frac, "o-", color=col, ms=4, label=f"{v} (ECE = {ece:.3f})")
        ax.set(title=m, xlabel="Mean predicted probability")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Observed proportion divorced")
    savefig(fig, "B3_recalibration_reliability")


def decision_curves(y, preds):
    logger.info("[calibration] decision-curve analysis")
    ts = np.round(np.arange(0.05, 0.81, 0.01), 2)
    n = len(y)
    prev = y.mean()
    rows = []
    for t in ts:
        w = t / (1 - t)
        rows.append({"Threshold": t, "Model": "Treat all", "Net benefit": prev - (1 - prev) * w})
        rows.append({"Threshold": t, "Model": "Treat none", "Net benefit": 0.0})
        for m, (_, p, _) in preds.items():
            pred = p >= t
            tp = np.sum(pred & (y == 1)) / n
            fp = np.sum(pred & (y == 0)) / n
            rows.append({"Threshold": t, "Model": m, "Net benefit": tp - fp * w})
    df = pd.DataFrame(rows)
    save(df, "B5_decision_curve_net_benefit")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for m in list(SIX_MODELS) + ["Treat all", "Treat none"]:
        d = df[df.Model == m]
        style = dict(color=MODEL_COLORS.get(m, "black"), lw=1.5)
        if m == "Treat all":
            style = dict(color="grey", lw=1.2, ls="--")
        if m == "Treat none":
            style = dict(color="black", lw=1.0, ls=":")
        ax.plot(d.Threshold, d["Net benefit"], label=m, **style)
    ax.set_ylim(-0.05, prev + 0.03)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision-curve analysis (test set)")
    ax.legend(fontsize=8, ncol=2)
    savefig(fig, "B5_decision_curve")
    # summary at representative thresholds
    piv = df[df.Threshold.isin([0.2, 0.3, 0.4, 0.5, 0.6])].pivot(index="Model", columns="Threshold", values="Net benefit")
    save(piv.reset_index(), "B5_decision_curve_summary")


def run():
    y, preds = curves_and_calibration()
    decision_curves(y, preds)
    recalibration_and_thresholds(y, preds)


if __name__ == "__main__":
    run()
