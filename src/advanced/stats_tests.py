"""
stats_tests.py
--------------
Statistical comparison of the six proposed classifiers.

1. Paired bootstrap (B = 2000) 95% confidence intervals for every test-set
   metric, plus bootstrap CIs for the ROC-AUC difference vs. CatBoost.
2. DeLong's test for correlated ROC-AUCs (all pairs, Holm-adjusted).
3. McNemar's test on 0.5-threshold predictions (all pairs, Holm-adjusted).
4. Fold-level comparison of the five conventional classifiers on IDENTICAL
   repeated stratified CV folds (5 x 2): Nadeau-Bengio corrected resampled
   t-test, Friedman test and Nemenyi critical-difference diagram.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from ..utils import CV_REPEATS, CV_SPLITS, RANDOM_SEED
from .common import (
    CONVENTIONAL,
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

B = 2000


# --------------------------------------------------------------------------- #
# Fast DeLong (Sun & Xu, 2014)
# --------------------------------------------------------------------------- #
def _midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray):
    """Return (auc1, auc2, z, two-sided p) for two correlated ROC curves."""
    order = np.argsort(-y, kind="mergesort")
    y = y[order]
    preds = np.vstack([p1, p2])[:, order]
    m = int(y.sum())
    n = len(y) - m
    pos, neg = preds[:, :m], preds[:, m:]
    k = preds.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return aucs[0], aucs[1], z, p


# --------------------------------------------------------------------------- #
def _metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0))
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Sensitivity": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp),
        "F1-score": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
        "ROC-AUC": roc_auc_score(y, prob),
        "PR-AUC": average_precision_score(y, prob),
        "Brier score": brier_score_loss(y, prob),
    }


def bootstrap_cis():
    logger.info("[stats] paired bootstrap confidence intervals (B=2000)")
    preds = {m: load_test_predictions(m) for m in SIX_MODELS}
    y = preds["CatBoost"][0]
    for m, (yy, _, _) in preds.items():
        assert np.array_equal(yy, y), f"test rows misaligned for {m}"
    probs = {m: v[1] for m, v in preds.items()}
    r = np.random.default_rng(RANDOM_SEED)
    idx_all = [r.integers(0, len(y), len(y)) for _ in range(B)]

    rows, diff_rows = [], []
    boot = {m: [] for m in probs}
    for idx in idx_all:
        yb = y[idx]
        for m, p in probs.items():
            boot[m].append(_metrics(yb, p[idx]))
    for m, p in probs.items():
        point = _metrics(y, p)
        bdf = pd.DataFrame(boot[m])
        for k, v in point.items():
            lo, hi = np.percentile(bdf[k], [2.5, 97.5])
            rows.append({"Classifier": m, "Metric": k, "Estimate": v, "CI 2.5%": lo, "CI 97.5%": hi})
    ref = pd.DataFrame(boot["CatBoost"])["ROC-AUC"].to_numpy()
    for m in probs:
        if m == "CatBoost":
            continue
        d = ref - pd.DataFrame(boot[m])["ROC-AUC"].to_numpy()
        point = roc_auc_score(y, probs["CatBoost"]) - roc_auc_score(y, probs[m])
        diff_rows.append(
            {
                "Comparison": f"CatBoost − {m}",
                "ΔROC-AUC": point,
                "CI 2.5%": np.percentile(d, 2.5),
                "CI 97.5%": np.percentile(d, 97.5),
                "Bootstrap P(Δ ≤ 0)": float(np.mean(d <= 0)),
            }
        )
    long = pd.DataFrame(rows)
    save(long, "A1_bootstrap_ci_long")
    wide = long.assign(
        Value=lambda d: d.apply(lambda r: f"{r['Estimate']:.3f} ({r['CI 2.5%']:.3f}–{r['CI 97.5%']:.3f})", axis=1)
    ).pivot(index="Classifier", columns="Metric", values="Value")
    wide = wide.loc[list(SIX_MODELS), ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1-score", "MCC", "ROC-AUC", "PR-AUC", "Brier score"]]
    save(wide.reset_index(), "A1_bootstrap_ci_table")
    save(pd.DataFrame(diff_rows), "A2_bootstrap_auc_difference_vs_catboost")

    # Forest plot of ROC-AUC with CIs
    auc = long[long.Metric == "ROC-AUC"].set_index("Classifier").loc[list(SIX_MODELS)[::-1]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, (m, r_) in enumerate(auc.iterrows()):
        ax.errorbar(r_["Estimate"], i, xerr=[[r_["Estimate"] - r_["CI 2.5%"]], [r_["CI 97.5%"] - r_["Estimate"]]],
                    fmt="o", color=MODEL_COLORS[m], capsize=4, ms=7)
    ax.set_yticks(range(len(auc)))
    ax.set_yticklabels(auc.index)
    ax.set_xlabel("Test-set ROC-AUC (95% bootstrap CI)")
    ax.set_title("ROC-AUC with 95% confidence intervals (n = 9,000)")
    savefig(fig, "A1_auc_forest_plot")
    return y, probs


def pairwise_tests(y, probs):
    logger.info("[stats] DeLong and McNemar pairwise tests")
    rows = []
    for a, b in itertools.combinations(SIX_MODELS, 2):
        auc_a, auc_b, z, p = delong_test(y, probs[a], probs[b])
        pa, pb = (probs[a] >= 0.5).astype(int), (probs[b] >= 0.5).astype(int)
        ca, cb = pa == y, pb == y
        table = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
        mc = mcnemar(table, exact=False, correction=True)
        rows.append(
            {"Model A": a, "Model B": b, "AUC A": auc_a, "AUC B": auc_b, "ΔAUC": auc_a - auc_b,
             "DeLong z": z, "DeLong p": p,
             "A right / B wrong": table[0][1], "A wrong / B right": table[1][0],
             "McNemar χ²": mc.statistic, "McNemar p": mc.pvalue}
        )
    df = pd.DataFrame(rows)
    df["DeLong p (Holm)"] = multipletests(df["DeLong p"], method="holm")[1]
    df["McNemar p (Holm)"] = multipletests(df["McNemar p"], method="holm")[1]
    save(df, "A3_pairwise_delong_mcnemar")
    return df


# --------------------------------------------------------------------------- #
def _fold_score(name, pipe, X, y, tr, te):
    est = clone(pipe)
    if name == "SVM (RBF)":
        est.set_params(clf__probability=False)  # AUC needs only a ranking score
    est.fit(X.iloc[tr], y.iloc[tr])
    if hasattr(est, "predict_proba") and name != "SVM (RBF)":
        s = est.predict_proba(X.iloc[te])[:, 1]
    else:
        s = est.decision_function(X.iloc[te])
    return roc_auc_score(y.iloc[te], s)


def cv_fold_comparison():
    logger.info("[stats] identical-fold repeated CV for the 5 conventional classifiers")
    _, X_train, _, y_train, _ = load_split()
    cv = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_SEED)
    folds = list(cv.split(X_train, y_train))
    rows = []
    for m in CONVENTIONAL:
        t0 = time.time()
        pipe = load_pipeline(m)
        n_jobs = 5 if m in ("SVM (RBF)", "Logistic Regression") else 1
        scores = Parallel(n_jobs=n_jobs)(delayed(_fold_score)(m, pipe, X_train, y_train, tr, te) for tr, te in folds)
        for f, s in enumerate(scores):
            rows.append({"Classifier": m, "Fold": f + 1, "ROC-AUC": s})
        logger.info(f"   {m}: mean AUC {np.mean(scores):.4f} ({time.time() - t0:.0f}s)")
    fold = pd.DataFrame(rows)
    save(fold, "A4_cv_fold_scores_identical_folds")
    wide = fold.pivot(index="Fold", columns="Classifier", values="ROC-AUC")[CONVENTIONAL]

    # Nadeau & Bengio (2003) corrected resampled t-test
    J = len(wide)
    rho = 1.0 / CV_SPLITS / (1 - 1.0 / CV_SPLITS)  # n_test / n_train
    rows = []
    for a, b in itertools.combinations(CONVENTIONAL, 2):
        d = (wide[a] - wide[b]).to_numpy()
        var = np.var(d, ddof=1)
        t = d.mean() / np.sqrt((1 / J + rho) * var) if var > 0 else np.nan
        p = 2 * stats.t.sf(abs(t), df=J - 1)
        rows.append({"Model A": a, "Model B": b, "Mean ΔAUC": d.mean(), "Corrected t": t, "p": p})
    nb = pd.DataFrame(rows)
    nb["p (Holm)"] = multipletests(nb["p"], method="holm")[1]
    save(nb, "A5_nadeau_bengio_corrected_ttest")

    # Friedman + Nemenyi
    fr = stats.friedmanchisquare(*[wide[c] for c in CONVENTIONAL])
    ranks = wide.rank(axis=1, ascending=False).mean()
    k, n = len(CONVENTIONAL), J
    q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}[k]
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))
    summ = pd.DataFrame({"Classifier": ranks.index, "Mean rank (1 = best)": ranks.values,
                         "Mean CV ROC-AUC": wide.mean().values, "SD": wide.std().values})
    summ = summ.sort_values("Mean rank (1 = best)")
    summ["Friedman χ²"] = fr.statistic
    summ["Friedman p"] = fr.pvalue
    summ["Nemenyi CD (α=0.05)"] = cd
    save(summ, "A6_friedman_nemenyi")

    fig, ax = plt.subplots(figsize=(7, 2.6))
    lo, hi = 1, k
    ax.set_xlim(hi + 0.3, lo - 0.3)
    ax.set_ylim(0, 1)
    ax.axhline(0.6, color="black", lw=1)
    for i, (c, r_) in enumerate(ranks.sort_values().items()):
        ax.plot([r_, r_], [0.6, 0.15 + 0.1 * (i % 4)], color=MODEL_COLORS[c], lw=1.5)
        ax.plot(r_, 0.6, "o", color=MODEL_COLORS[c])
        ax.text(r_, 0.08 + 0.1 * (i % 4), f"{c}\n({r_:.2f})", ha="center", va="top", fontsize=8)
    ax.plot([lo, lo + cd], [0.85, 0.85], color="crimson", lw=3)
    ax.text(lo + cd / 2, 0.9, f"CD = {cd:.2f}", ha="center", color="crimson", fontsize=9)
    ax.set_yticks([])
    ax.set_xlabel("Mean rank across 10 CV folds (1 = best)")
    ax.set_title(f"Critical-difference diagram (Friedman p = {fr.pvalue:.3g})")
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    savefig(fig, "A6_critical_difference_diagram")


def run():
    y, probs = bootstrap_cis()
    pairwise_tests(y, probs)
    cv_fold_comparison()


if __name__ == "__main__":
    run()
