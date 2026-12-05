"""
survival.py
-----------
Time-to-divorce (survival) analysis.

`years_married` equals the time to divorce for divorced marriages and the
follow-up time "to date" for intact marriages (data dictionary), i.e. it is a
right-censored time-to-event outcome. It was excluded from the classifiers as
leakage, but it is the natural *outcome* of a survival model.

Analyses (same dev/test split as the classifiers):
  1. Kaplan-Meier curves + log-rank tests (overall and by key factors).
  2. Multivariable Cox proportional-hazards model (statsmodels PHReg) with
     hazard ratios per 1 SD, 95% CIs and a Schoenfeld-residual PH check.
  3. Machine-learning survival models: penalised Cox (sksurv), random survival
     forest, gradient-boosted Cox (XGBoost "survival:cox" + Breslow baseline),
     plus the CatBoost classifier risk score as a reference.
     Test metrics: Harrell's C, Uno's C, time-dependent AUC (5/10/15/20 y),
     integrated Brier score; risk-group stratification of the test set.
  4. SHAP explanation of the gradient-boosted Cox model (log-hazard scale).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import KFold, ParameterSampler
from sksurv.compare import compare_survival
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.linear_model.coxph import BreslowEstimator
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv
from statsmodels.duration.hazard_regression import PHReg

from .. import data_preprocessing as dp
from ..utils import RANDOM_SEED
from .common import ADV_PRED, load_pipeline, load_split, logger, plt, pretty, save, savefig

EVAL_TIMES = np.array([5.0, 10.0, 15.0, 20.0])


def _surv_data():
    df, X_train, X_test, y_train, y_test = load_split()
    t = df["years_married"]
    e = df["divorced"].astype(bool)
    return df, X_train, X_test, Surv.from_arrays(e.loc[X_train.index], t.loc[X_train.index]), Surv.from_arrays(e.loc[X_test.index], t.loc[X_test.index])


# --------------------------------------------------------------------------- #
def kaplan_meier(df: pd.DataFrame):
    logger.info("[survival] Kaplan-Meier curves and log-rank tests (full cohort, descriptive)")
    d = df.copy()
    d["Contempt tertile"] = pd.qcut(d["contempt"], 3, labels=["Low", "Medium", "High"])
    d["Repair-attempt tertile"] = pd.qcut(d["repair_attempt_success"], 3, labels=["Low", "Medium", "High"])
    d["Marriage number"] = d["marriage_number"].astype(str)
    d["Premarital counselling"] = d["premarital_counseling"].map({0: "No", 1: "Yes"})
    y = Surv.from_arrays(d["divorced"].astype(bool), d["years_married"])

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    for ax, col in zip(axes.ravel(), ["Marriage number", "Contempt tertile", "Repair-attempt tertile", "Premarital counselling"]):
        groups = [g for g in (sorted(d[col].dropna().unique()) if col != "Contempt tertile" and col != "Repair-attempt tertile" else ["Low", "Medium", "High"])]
        for g in groups:
            m = (d[col] == g).to_numpy()
            tt, s = kaplan_meier_estimator(d.loc[m, "divorced"].astype(bool), d.loc[m, "years_married"])
            ax.step(tt, s, where="post", lw=1.6, label=f"{g} (n = {m.sum():,})")
            for yr in (5, 10, 20):
                rows.append({"Factor": col, "Group": g, "Years": yr, "KM survival (still married)": float(np.interp(yr, tt, s))})
        chi2, p = compare_survival(y, d[col].astype(str).to_numpy())
        rows.append({"Factor": col, "Group": "Log-rank test", "Years": np.nan, "KM survival (still married)": np.nan, "Log-rank χ²": chi2, "p": p})
        ax.set(title=f"{col} (log-rank p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})", xlabel="Years since marriage",
               ylabel="Probability marriage intact", xlim=(0, 30), ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.suptitle("Kaplan–Meier estimates of marital survival", y=1.0)
    fig.tight_layout()
    savefig(fig, "C1_kaplan_meier_curves")
    save(pd.DataFrame(rows), "C1_kaplan_meier_logrank")


# --------------------------------------------------------------------------- #
def cox_model(df, X_train):
    logger.info("[survival] multivariable Cox PH model (dev set) with Schoenfeld PH check")
    d = df.loc[X_train.index]
    Xn = d[dp.NUMERIC_FEATURES].astype(float)
    Xn = (Xn - Xn.mean()) / Xn.std()
    edu = pd.get_dummies(d["education_level"], prefix="education_level", dtype=float).drop(columns="education_level_high_school")
    rel = pd.get_dummies(d["religious_attendance"], prefix="religious_attendance", dtype=float).drop(columns="religious_attendance_never")
    X = pd.concat([Xn, edu, rel], axis=1)
    res = PHReg(d["years_married"].to_numpy(), X.to_numpy(), status=d["divorced"].to_numpy(), ties="efron").fit()
    ci = np.exp(res.conf_int())
    out = pd.DataFrame({
        "Covariate": [pretty(c) for c in X.columns],
        "Scale": ["per 1 SD" if c in dp.NUMERIC_FEATURES else "vs. reference" for c in X.columns],
        "Hazard ratio": np.exp(res.params), "HR 95% CI low": ci[:, 0], "HR 95% CI high": ci[:, 1],
        "z": res.tvalues, "p": res.pvalues,
    })
    # PH assumption: correlation of Schoenfeld residuals with rank(time) among events
    sch = res.schoenfeld_residuals
    ev = d["divorced"].to_numpy() == 1
    tr = stats.rankdata(d["years_married"].to_numpy()[ev])
    ph = [stats.spearmanr(sch[ev, j], tr) for j in range(X.shape[1])]
    out["Schoenfeld ρ (vs rank time)"] = [r.statistic for r in ph]
    out["PH test p"] = [r.pvalue for r in ph]
    out = out.sort_values("Hazard ratio", ascending=False)
    save(out, "C2_cox_hazard_ratios")

    o = out.sort_values("Hazard ratio")
    fig, ax = plt.subplots(figsize=(7, 7.5))
    yy = np.arange(len(o))
    col = np.where(o["p"] < 0.05, "#1f3a5f", "#a0a0a0")
    for yi, (hr, lo, hi, c) in enumerate(zip(o["Hazard ratio"], o["HR 95% CI low"], o["HR 95% CI high"], col)):
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.4)
    ax.scatter(o["Hazard ratio"], yy, c=col, zorder=3)
    ax.axvline(1, color="crimson", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{c} ({s})" if s == "per 1 SD" else c for c, s in zip(o["Covariate"], o["Scale"])], fontsize=8)
    ax.set_xlabel("Hazard ratio of divorce (95% CI, log scale)")
    ax.set_title(f"Multivariable Cox model (dev set, n = {len(d):,}, events = {int(ev.sum()):,})")
    savefig(fig, "C2_cox_forest_plot")


# --------------------------------------------------------------------------- #
def _metrics(name, y_tr, y_te, risk, surv_fn=None):
    hc = concordance_index_censored(y_te["event"], y_te["time"], risk)[0]
    tau = 30.0
    uc = concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0]
    aucs, mean_auc = cumulative_dynamic_auc(y_tr, y_te, risk, EVAL_TIMES)
    row = {"Model": name, "Harrell's C": hc, "Uno's C (τ = 30 y)": uc, **{f"AUC({int(t)} y)": a for t, a in zip(EVAL_TIMES, aucs)},
           "Mean time-dependent AUC": mean_auc}
    if surv_fn is not None:
        grid = np.arange(1.0, 25.01, 0.5)
        S = np.vstack([fn(grid) for fn in surv_fn])
        row["Integrated Brier score (1–25 y)"] = integrated_brier_score(y_tr, y_te, S, grid)
    return row


def ml_survival(X_train, X_test, y_tr, y_te):
    logger.info("[survival] ML survival models (Cox, RSF, XGBoost-Cox)")
    num, cat = dp.get_feature_lists(X_train)
    pre = dp.build_preprocessor(num, cat).fit(X_train)
    Xtr = pre.transform(X_train)
    Xte = pre.transform(X_test)
    names = [pretty(n) for n in pre.get_feature_names_out()]
    rows, risks = [], {}

    t0 = time.time()
    cox = CoxPHSurvivalAnalysis(alpha=1e-4, ties="efron").fit(Xtr, y_tr)
    r = cox.predict(Xte)
    rows.append(_metrics("Cox proportional hazards", y_tr, y_te, r, cox.predict_survival_function(Xte)))
    risks["Cox proportional hazards"] = r
    logger.info(f"   Cox done ({time.time() - t0:.0f}s)")

    t0 = time.time()
    rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=50, max_features="sqrt", max_samples=0.5,
                               n_jobs=-1, random_state=RANDOM_SEED, low_memory=False).fit(Xtr, y_tr)
    r = rsf.predict(Xte)
    rows.append(_metrics("Random survival forest", y_tr, y_te, r, rsf.predict_survival_function(Xte)))
    risks["Random survival forest"] = r
    logger.info(f"   RSF done ({time.time() - t0:.0f}s)")

    # XGBoost Cox with a small random search on dev (3-fold CV, Harrell's C)
    t0 = time.time()
    label_tr = np.where(y_tr["event"], y_tr["time"], -y_tr["time"])
    space = {"max_depth": [2, 3, 4, 5], "learning_rate": [0.02, 0.05, 0.1], "n_estimators": [200, 400, 700],
             "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 20]}
    best, best_c = None, -1
    kf = KFold(3, shuffle=True, random_state=RANDOM_SEED)
    search_rows = []
    for params in ParameterSampler(space, n_iter=12, random_state=RANDOM_SEED):
        cs = []
        for a, b in kf.split(Xtr):
            mdl = xgb.XGBRegressor(objective="survival:cox", tree_method="hist", n_jobs=4, random_state=RANDOM_SEED, **params)
            mdl.fit(Xtr[a], label_tr[a])
            cs.append(concordance_index_censored(y_tr["event"][b], y_tr["time"][b], mdl.predict(Xtr[b], output_margin=True))[0])
        search_rows.append({**params, "CV Harrell's C": np.mean(cs)})
        if np.mean(cs) > best_c:
            best, best_c = params, np.mean(cs)
    save(pd.DataFrame(search_rows).sort_values("CV Harrell's C", ascending=False), "C3_xgbcox_search")
    xgbc = xgb.XGBRegressor(objective="survival:cox", tree_method="hist", n_jobs=4, random_state=RANDOM_SEED, **best).fit(Xtr, label_tr)
    lp_tr = xgbc.predict(Xtr, output_margin=True)
    lp_te = xgbc.predict(Xte, output_margin=True)
    bre = BreslowEstimator().fit(lp_tr, y_tr["event"], y_tr["time"])
    rows.append(_metrics("Gradient-boosted Cox (XGBoost)", y_tr, y_te, lp_te, bre.get_survival_function(lp_te)))
    risks["Gradient-boosted Cox (XGBoost)"] = lp_te
    logger.info(f"   XGBoost-Cox done ({time.time() - t0:.0f}s), best={best}")

    # Reference: CatBoost classifier probability used as a risk score
    cb = load_pipeline("CatBoost")
    r = cb.predict_proba(X_test)[:, 1]
    rows.append(_metrics("CatBoost classifier (reference, no timing info)", y_tr, y_te, r))
    risks["CatBoost classifier (reference)"] = r

    # Bootstrap CI for Harrell's C
    rng = np.random.default_rng(RANDOM_SEED)
    boot = {k: [] for k in risks}
    for _ in range(300):
        i = rng.integers(0, len(y_te), len(y_te))
        for k, v in risks.items():
            boot[k].append(concordance_index_censored(y_te["event"][i], y_te["time"][i], v[i])[0])
    res = pd.DataFrame(rows)
    keymap = dict(zip(res["Model"], risks))
    res["Harrell's C 95% CI"] = [f"{np.percentile(boot[keymap[m]], 2.5):.3f}–{np.percentile(boot[keymap[m]], 97.5):.3f}" for m in res["Model"]]
    save(res, "C3_survival_model_performance")
    pd.DataFrame(risks, index=X_test.index).to_csv(ADV_PRED / "survival_test_risk_scores.csv")

    # Time-dependent AUC curves
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    grid = np.arange(2.0, 30.01, 1.0)
    for k, v in risks.items():
        a, _ = cumulative_dynamic_auc(y_tr, y_te, v, grid)
        ax.plot(grid, a, lw=1.6, label=k)
    ax.set(xlabel="Years since marriage (t)", ylabel="Cumulative/dynamic AUC(t)", title="Time-dependent discrimination (test set)")
    ax.legend(fontsize=8)
    savefig(fig, "C3_time_dependent_auc")

    # Risk-group stratification on the test set by XGBoost-Cox tertiles
    lp = risks["Gradient-boosted Cox (XGBoost)"]
    grp = pd.qcut(lp, 3, labels=["Low risk", "Intermediate risk", "High risk"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    surv_fns = bre.get_survival_function(lp_te)
    tgrid = np.linspace(0, 30, 121)
    strat = []
    for g in ["Low risk", "Intermediate risk", "High risk"]:
        m = np.asarray(grp == g)
        tt, s = kaplan_meier_estimator(y_te["event"][m], y_te["time"][m])
        line = ax.step(tt, s, where="post", lw=1.8, label=f"{g} — observed (KM)")
        pred = np.mean([fn(np.clip(tgrid, None, fn.x[-1])) for fn, mm in zip(surv_fns, m) if mm], axis=0)
        ax.plot(tgrid, pred, ls="--", color=line[0].get_color(), lw=1.2, label=f"{g} — predicted")
        strat.append({"Risk group": g, "n": int(m.sum()), "Events": int(y_te["event"][m].sum()),
                      "Observed 10-y survival": float(np.interp(10, tt, s)), "Predicted 10-y survival": float(np.interp(10, tgrid, pred))})
    chi2, p = compare_survival(y_te, np.asarray(grp).astype(str))
    strat.append({"Risk group": "Log-rank test", "n": np.nan, "Events": np.nan, "Observed 10-y survival": chi2, "Predicted 10-y survival": p})
    ax.set(xlim=(0, 30), ylim=(0, 1.02), xlabel="Years since marriage", ylabel="Probability marriage intact",
           title="Test-set risk groups: observed vs. predicted survival")
    ax.legend(fontsize=7)
    savefig(fig, "C4_risk_group_survival")
    save(pd.DataFrame(strat), "C4_risk_group_stratification")
    return xgbc, Xte, names


def shap_survival(xgbc, Xte, names):
    logger.info("[survival] SHAP for gradient-boosted Cox model")
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(Xte.shape[0], 1000, replace=False)
    ex = shap.TreeExplainer(xgbc)
    sv = ex.shap_values(Xte[idx])
    imp = pd.DataFrame({"Feature": names, "Mean |SHAP| (log-hazard)": np.abs(sv).mean(0)}).sort_values("Mean |SHAP| (log-hazard)", ascending=False)
    save(imp, "C5_shap_survival_importance")
    plt.figure()
    shap.summary_plot(sv, Xte[idx], feature_names=names, max_display=15, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    plt.title("SHAP values — gradient-boosted Cox model (log-hazard of divorce)")
    savefig(fig, "C5_shap_survival_beeswarm")


def run():
    df, X_train, X_test, y_tr, y_te = _surv_data()
    kaplan_meier(df)
    cox_model(df, X_train)
    xgbc, Xte, names = ml_survival(X_train, X_test, y_tr, y_te)
    shap_survival(xgbc, Xte, names)


if __name__ == "__main__":
    run()
