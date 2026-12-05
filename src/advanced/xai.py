"""
xai.py
------
Extended explainability for the best classifier (CatBoost).

1. SHAP interaction values: ranked pairwise interactions, interaction heatmap,
   and the age-at-marriage x marriage-number dependence.
2. Accumulated local effects (ALE; Apley & Zhu, 2020) -- valid under
   correlated features -- compared with partial dependence (PDP).
3. Cross-model agreement of global importances: mean |SHAP| for CatBoost,
   XGBoost, LightGBM (TreeExplainer) and logistic regression
   (LinearExplainer), Kendall's tau between rankings; plus permutation
   importance of CatBoost on the test set.
4. Counterfactual explanations restricted to modifiable relationship
   behaviours: minimal (L1, SD-scaled) behaviour changes that lower a
   high-risk couple's predicted risk below 0.5.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import partial_dependence, permutation_importance

from .. import data_preprocessing as dp
from ..utils import RANDOM_SEED
from .common import load_pipeline, load_split, logger, plt, pretty, save, savefig, sns

N_SHAP = 1000
BEHAVIOUR = ["criticism", "contempt", "defensiveness", "stonewalling", "repair_attempt_success",
             "positive_negative_ratio", "conflict_frequency_weekly", "shared_activities_weekly"]
# direction in which a change is "improvement"
IMPROVE = {"criticism": -1, "contempt": -1, "defensiveness": -1, "stonewalling": -1, "repair_attempt_success": +1,
           "positive_negative_ratio": +1, "conflict_frequency_weekly": -1, "shared_activities_weekly": +1}


def _transform(pipe, X):
    pre = pipe.named_steps["preprocessor"]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())
    return np.asarray(Xt), names


# --------------------------------------------------------------------------- #
def shap_interactions(pipe, X_s):
    logger.info("[xai] SHAP interaction values (CatBoost)")
    Xt, names = _transform(pipe, X_s)
    clf = pipe.named_steps["clf"]
    ex = shap.TreeExplainer(clf)
    inter = np.asarray(ex.shap_interaction_values(Xt))
    mean_abs = np.abs(inter).mean(0)
    pn = [pretty(n) for n in names]
    rows = []
    for i, j in itertools.combinations(range(len(names)), 2):
        rows.append({"Feature A": pn[i], "Feature B": pn[j], "Mean |SHAP interaction| (×2)": 2 * mean_abs[i, j]})
    tab = pd.DataFrame(rows).sort_values("Mean |SHAP interaction| (×2)", ascending=False)
    main = pd.DataFrame({"Feature": pn, "Mean |main effect|": np.abs(np.diagonal(inter, axis1=1, axis2=2)).mean(0),
                         "Mean |total interaction|": mean_abs.sum(1) - np.diagonal(mean_abs)}).sort_values("Mean |main effect|", ascending=False)
    save(tab.head(25), "E1_shap_top_interactions")
    save(main, "E1_shap_main_vs_interaction")

    top = main["Feature"].head(12).tolist()
    ix = [pn.index(f) for f in top]
    M = mean_abs[np.ix_(ix, ix)].copy()
    np.fill_diagonal(M, np.nan)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    sns.heatmap(M * 2, xticklabels=top, yticklabels=top, cmap="rocket_r", annot=True, fmt=".3f", annot_kws={"fontsize": 7}, ax=ax, cbar_kws={"label": "Mean |SHAP interaction value|"})
    ax.set_title("Pairwise SHAP interaction strength (CatBoost, top-12 features)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    savefig(fig, "E1_shap_interaction_heatmap")

    # age at marriage x marriage number
    sv = ex.shap_values(Xt)
    ia, im = names.index("num__age_at_marriage"), names.index("num__marriage_number")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sc = axes[0].scatter(X_s["age_at_marriage"], sv[:, ia], c=X_s["marriage_number"], cmap="viridis", s=10, alpha=0.8)
    axes[0].set(xlabel="Age at marriage (years)", ylabel="SHAP value (log-odds)", title="Age at marriage — total SHAP effect")
    plt.colorbar(sc, ax=axes[0], label="Marriage number")
    axes[1].scatter(X_s["age_at_marriage"], 2 * inter[:, ia, im], c=X_s["marriage_number"], cmap="viridis", s=10, alpha=0.8)
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set(xlabel="Age at marriage (years)", ylabel="SHAP interaction value", title="Age at marriage × marriage number interaction")
    savefig(fig, "E1_age_marriage_interaction")
    # within-stratum correlation: explains the near-zero marginal correlation
    df, *_ = load_split()
    strat = []
    for k_, g in df.groupby("marriage_number"):
        r, p = stats.pearsonr(g["age_at_marriage"], g["divorced"])
        strat.append({"Marriage number": k_, "n": len(g), "Mean age at marriage": g["age_at_marriage"].mean(),
                      "Divorce rate": g["divorced"].mean(), "r(age at marriage, divorced)": r, "p": p})
    r, p = stats.pearsonr(df["age_at_marriage"], df["divorced"])
    strat.append({"Marriage number": "All (marginal)", "n": len(df), "Mean age at marriage": df["age_at_marriage"].mean(),
                  "Divorce rate": df["divorced"].mean(), "r(age at marriage, divorced)": r, "p": p})
    save(pd.DataFrame(strat), "E1_age_at_marriage_stratified_correlation")
    return names, sv


# --------------------------------------------------------------------------- #
def ale_1d(predict, X: pd.DataFrame, feat: str, bins: int = 20):
    x = X[feat].to_numpy(dtype=float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # binary / low-cardinality
        edges = np.unique(x)
        edges = np.r_[edges[0] - 1e-9, edges]
    idx = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
    effects, counts = [], []
    for k in range(len(edges) - 1):
        m = idx == k
        if not m.any():
            effects.append(0.0)
            counts.append(0)
            continue
        lo, hi = X[m].copy(), X[m].copy()
        lo[feat] = edges[k]
        hi[feat] = edges[k + 1]
        effects.append(np.mean(predict(hi) - predict(lo)))
        counts.append(m.sum())
    ale = np.r_[0, np.cumsum(effects)]
    centers_w = np.array(counts) / max(sum(counts), 1)
    ale_mid = (ale[:-1] + ale[1:]) / 2
    ale = ale - np.sum(ale_mid * centers_w)
    return edges, ale


def ale_and_pdp(pipe, X_ref):
    logger.info("[xai] ALE vs PDP")
    feats = ["marriage_number", "contempt", "age_at_marriage", "repair_attempt_success", "positive_negative_ratio", "criticism"]
    X_ref = X_ref.astype({c: float for c in dp.NUMERIC_FEATURES})

    def logit_pred(Xd):
        p = np.clip(pipe.predict_proba(Xd)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    rows = []
    for ax, f in zip(axes.ravel(), feats):
        edges, ale = ale_1d(logit_pred, X_ref, f)
        ax.plot(edges, ale, "o-", color="#1f3a5f", ms=3, lw=1.6, label="ALE")
        pd_ = partial_dependence(pipe, X_ref, [f], kind="average", grid_resolution=20, response_method="predict_proba")
        g = pd_["grid_values"][0]
        pdv = np.clip(pd_["average"][0], 1e-6, 1 - 1e-6)
        pdl = np.log(pdv / (1 - pdv))
        ax.plot(g, pdl - pdl.mean(), "--", color="#e76f51", lw=1.4, label="PDP (centred)")
        ax.axhline(0, color="grey", lw=0.7)
        ax.set(title=pretty(f), xlabel=pretty(f), ylabel="Effect on log-odds of divorce")
        ax.legend(fontsize=8)
        rows += [{"Feature": pretty(f), "Value": e, "ALE (log-odds)": a} for e, a in zip(edges, ale)]
    fig.suptitle("Accumulated local effects vs. partial dependence (CatBoost)", y=1.0)
    fig.tight_layout()
    savefig(fig, "E2_ale_vs_pdp")
    save(pd.DataFrame(rows), "E2_ale_values")


# --------------------------------------------------------------------------- #
def cross_model_importance(X_s, X_test, y_test):
    logger.info("[xai] cross-model SHAP agreement + permutation importance")
    imps = {}
    for m in ["CatBoost", "XGBoost", "LightGBM", "Logistic Regression"]:
        pipe = load_pipeline(m)
        Xt, names = _transform(pipe, X_s)
        clf = pipe.named_steps["clf"]
        if m == "Logistic Regression":
            sv = shap.LinearExplainer(clf, Xt).shap_values(Xt)
        else:
            sv = shap.TreeExplainer(clf).shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[..., 1] if sv.ndim == 3 else sv
        imps[m] = pd.Series(np.abs(sv).mean(0), index=[pretty(n) for n in names])
    imp = pd.DataFrame(imps)
    imp = imp.loc[imp["CatBoost"].sort_values(ascending=False).index]
    ranks = imp.rank(ascending=False)
    save(pd.concat([imp.add_suffix(" mean|SHAP|"), ranks.add_suffix(" rank")], axis=1).reset_index(names="Feature"), "E3_cross_model_shap_importance")
    rows = []
    for a, b in itertools.combinations(imp.columns, 2):
        tau, p = stats.kendalltau(imp[a], imp[b])
        top10 = len(set(imp[a].nlargest(10).index) & set(imp[b].nlargest(10).index))
        rows.append({"Model A": a, "Model B": b, "Kendall τ": tau, "p": p, "Top-10 overlap": top10})
    save(pd.DataFrame(rows), "E3_cross_model_rank_agreement")

    norm = imp / imp.sum()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    top = norm.head(15)[::-1]
    yy = np.arange(len(top))
    w = 0.2
    for k, m in enumerate(norm.columns):
        ax.barh(yy + (k - 1.5) * w, top[m], height=w, label=m)
    ax.set_yticks(yy)
    ax.set_yticklabels(top.index, fontsize=8)
    ax.set_xlabel("Share of total mean |SHAP| (normalised)")
    ax.set_title("Agreement of global feature importance across models")
    ax.legend(fontsize=8)
    savefig(fig, "E3_cross_model_shap")

    cb = load_pipeline("CatBoost")
    pi = permutation_importance(cb, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_SEED, n_jobs=1)
    pim = pd.DataFrame({"Feature": [pretty(c) for c in X_test.columns], "Mean AUC decrease": pi.importances_mean,
                        "SD": pi.importances_std}).sort_values("Mean AUC decrease", ascending=False)
    save(pim, "E4_catboost_permutation_importance")
    fig, ax = plt.subplots(figsize=(7, 6))
    d = pim[::-1]
    ax.barh(d["Feature"], d["Mean AUC decrease"], xerr=d["SD"], color="#1f3a5f")
    ax.set(xlabel="Decrease in test ROC-AUC when permuted (mean ± SD, 10 repeats)", title="Permutation importance (CatBoost, test set)")
    savefig(fig, "E4_catboost_permutation_importance")


# --------------------------------------------------------------------------- #
def counterfactuals(X_train, X_test):
    logger.info("[xai] counterfactual explanations (modifiable behaviours only)")
    pipe = load_pipeline("CatBoost")
    lo = X_train[BEHAVIOUR].quantile(0.01)
    hi = X_train[BEHAVIOUR].quantile(0.99)
    sd = X_train[BEHAVIOUR].std()
    p = pipe.predict_proba(X_test)[:, 1]
    cand = X_test[p >= 0.70]
    rng = np.random.default_rng(RANDOM_SEED)
    sample = cand.loc[rng.choice(cand.index, size=min(300, len(cand)), replace=False)]
    step = 0.25  # SD units per move
    results, examples = [], []
    for k, (idx, row) in enumerate(sample.iterrows()):
        x = row.to_frame().T.copy()
        cur = pipe.predict_proba(x)[:, 1][0]
        p0 = cur
        moves = 0
        while cur >= 0.5 and moves < 40:
            trials = []
            for f in BEHAVIOUR:
                new = x[f].iloc[0] + IMPROVE[f] * step * sd[f]
                new = float(np.clip(new, lo[f], hi[f]))
                if np.isclose(new, x[f].iloc[0]):
                    continue
                xt = x.copy()
                xt[f] = new
                trials.append((f, xt))
            if not trials:
                break
            probs = pipe.predict_proba(pd.concat([t[1] for t in trials]))[:, 1]
            best = int(np.argmin(probs))
            if probs[best] >= cur - 1e-4:
                break
            x, cur = trials[best][1], probs[best]
            moves += 1
        delta = ((x[BEHAVIOUR].iloc[0].astype(float) - row[BEHAVIOUR].astype(float)) / sd)
        changed = delta[delta.abs() > 1e-9]
        results.append({"Index": idx, "Initial risk": p0, "Final risk": cur, "Valid (risk < 0.5)": cur < 0.5,
                        "Features changed": len(changed), "Total change (SD units, L1)": changed.abs().sum(),
                        **{f"Δ {pretty(f)} (SD)": delta[f] for f in BEHAVIOUR}})
        if k < 5:
            examples.append({"Case": k + 1, "Initial risk": p0, "Final risk": cur,
                             "Suggested changes": "; ".join(f"{pretty(f)}: {row[f]:.1f} → {x[f].iloc[0]:.1f}" for f in changed.index)})
    res = pd.DataFrame(results)
    save(res, "E5_counterfactuals_all")
    save(pd.DataFrame(examples), "E5_counterfactual_examples")
    valid = res[res["Valid (risk < 0.5)"]]
    summ = pd.DataFrame([{
        "High-risk couples analysed (p ≥ 0.70)": len(res),
        "Counterfactual found (%)": 100 * res["Valid (risk < 0.5)"].mean(),
        "Median features changed": valid["Features changed"].median(),
        "Median total change (SD units)": valid["Total change (SD units, L1)"].median(),
        "Median initial risk": valid["Initial risk"].median(),
    }])
    save(summ, "E5_counterfactual_summary")
    freq = pd.DataFrame({"Behaviour": [pretty(f) for f in BEHAVIOUR],
                         "Changed in % of valid counterfactuals": [100 * (valid[f"Δ {pretty(f)} (SD)"].abs() > 1e-9).mean() for f in BEHAVIOUR],
                         "Mean |change| when changed (SD)": [valid.loc[valid[f"Δ {pretty(f)} (SD)"].abs() > 1e-9, f"Δ {pretty(f)} (SD)"].abs().mean() for f in BEHAVIOUR]}
                        ).sort_values("Changed in % of valid counterfactuals", ascending=False)
    save(freq, "E5_counterfactual_feature_frequency")
    fig, ax = plt.subplots(figsize=(7, 4))
    d = freq[::-1]
    ax.barh(d["Behaviour"], d["Changed in % of valid counterfactuals"], color="#2a9d8f")
    ax.set(xlabel="% of counterfactuals in which the behaviour was changed", title="Which modifiable behaviours most often flip high-risk predictions?")
    savefig(fig, "E5_counterfactual_feature_frequency")


def run():
    _, X_train, X_test, y_train, y_test = load_split()
    X_s = X_test.sample(N_SHAP, random_state=RANDOM_SEED)
    pipe = load_pipeline("CatBoost")
    shap_interactions(pipe, X_s)
    ale_and_pdp(pipe, X_test.sample(3000, random_state=RANDOM_SEED))
    cross_model_importance(X_s, X_test, y_test)
    counterfactuals(X_train, X_test)


if __name__ == "__main__":
    run()
