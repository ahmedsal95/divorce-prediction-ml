"""
visualizations.py
------------------
All figure-generation functions for EDA and model evaluation. Every function
saves a publication-quality PNG (300 dpi) into outputs/figures/ and returns
the matplotlib Figure for optional further use.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .utils import FIGURES_DIR, get_logger

logger = get_logger(__name__)

# A restrained, colour-blind-friendly palette and a light grid keep the EDA
# figures readable both on screen and after downscaling in a manuscript.
sns.set_theme(style="whitegrid", context="talk", font_scale=0.78)
PALETTE = {"0": "#287DA1", "1": "#C84D68"}
CLASS_LABELS = {0: "Not divorced", 1: "Divorced"}
CLASS_PALETTE = {
    "Not divorced": PALETTE["0"],
    "Divorced": PALETTE["1"],
}
DISPLAY_LABELS = {
    "marriage_number": "Marriage number",
    "age_at_marriage": "Age at marriage (years)",
    "age_gap_years": "Age gap (years)",
    "household_income_usd": "Household income (USD)",
    "financial_stress": "Financial stress",
    "both_employed": "Both partners employed",
    "cohabited_before": "Cohabited before marriage",
    "premarital_counseling": "Premarital counseling",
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
    "divorced": "Divorce outcome",
}
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.pad_inches"] = 0.12


def _display_label(column: str) -> str:
    """Return a manuscript-friendly label for a dataset column."""
    return DISPLAY_LABELS.get(column, column.replace("_", " ").title())


def _clean_transformed_name(name: str) -> str:
    """
    Strip a ColumnTransformer's 'num__'/'cat__' prefix (and, for one-hot
    columns, keep the category suffix readable) before display-labeling.
    e.g. 'num__contempt' -> 'Contempt'; 'cat__education_level_graduate' ->
    'Education Level: Graduate'.
    """
    raw = name.split("__", 1)[-1]
    if name.startswith("cat__"):
        for base_col in DISPLAY_LABELS:
            prefix = base_col + "_"
            if raw.startswith(prefix):
                category = raw[len(prefix):].replace("_", " ").title()
                return f"{_display_label(base_col)}: {category}"
    return _display_label(raw)


def _is_binary(series: pd.Series) -> bool:
    """Whether a numeric feature is encoded as a binary indicator."""
    values = set(series.dropna().unique())
    return values.issubset({0, 1}) and len(values) <= 2


def _is_discrete(series: pd.Series) -> bool:
    """Whether a feature should be plotted as a discrete count variable."""
    values = series.dropna()
    return values.nunique() <= 20 and np.allclose(values, np.round(values))


def _nice_bin_edges(series: pd.Series, target_bins: int = 28) -> np.ndarray:
    """
    Histogram bin edges snapped to the feature's own numeric resolution.

    Many features here are stored at a fixed decimal precision (e.g. Gottman
    scores rounded to 0.1 on a 0-10 scale, 101 possible values). Matplotlib's
    default bin count doesn't divide that resolution evenly, which produces a
    misleading "comb" of tall/short alternating bars. Snapping the bin width
    to a whole multiple of the detected resolution keeps every bar
    representing the same number of raw values -> a clean histogram.
    """
    values = np.sort(series.dropna().unique())
    if len(values) < 2:
        return np.array([values[0] - 0.5, values[0] + 0.5]) if len(values) else np.array([0, 1])
    diffs = np.diff(values)
    positive_diffs = diffs[diffs > 1e-9]
    resolution = positive_diffs.min() if len(positive_diffs) else (values[-1] - values[0]) / target_bins
    span = values[-1] - values[0]
    raw_width = span / target_bins
    k = max(1, round(raw_width / resolution))
    width = k * resolution
    return np.arange(values[0], values[-1] + width, width)


def _style_axis(ax: plt.Axes) -> None:
    """Apply small, consistent refinements to a subplot."""
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.65)
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"Saved figure: {path.relative_to(FIGURES_DIR.parents[1])}")
    return path


# --------------------------------------------------------------------------- #
# 1. Target class distribution
# --------------------------------------------------------------------------- #
def plot_target_distribution(y: pd.Series, name: str = "01_target_distribution") -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = y.value_counts().sort_index()
    labels = ["Not divorced (0)", "Divorced (1)"]
    colors = [PALETTE["0"], PALETTE["1"]]
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v/len(y):.1%})",
                 ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Number of marriages")
    ax.set_title("Target class distribution: divorce outcome")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 2. Missing-data visualization
# --------------------------------------------------------------------------- #
def plot_missing_data(df: pd.DataFrame, name: str = "02_missing_data") -> Path:
    miss = df.isna().mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(miss))))
    colors = ["#C73E5A" if v > 0 else "#8DB3C9" for v in miss.values]
    ax.barh(miss.index[::-1], miss.values[::-1], color=colors[::-1], edgecolor="black", linewidth=0.4)
    ax.set_xlabel("% missing")
    ax.set_title("Missing data by column\n(years_to_divorce is expected to be missing for non-divorced couples)")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 3. Feature distributions
# --------------------------------------------------------------------------- #
def plot_feature_distributions(
    df: pd.DataFrame, numeric_cols: Sequence[str], name: str = "03_feature_distributions"
) -> Path:
    """
    One panel per feature. Binary (0/1) and low-cardinality integer features
    are drawn as bar charts of their value counts (a KDE overlaid on a handful
    of spikes produces a misleading "comb" artifact); genuinely continuous
    features get a histogram + KDE as usual.
    """
    n = len(numeric_cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        s = df[col].dropna()
        if _is_binary(s):
            counts = s.value_counts().sort_index()
            bars = ax.bar(
                [str(int(v)) for v in counts.index], counts.values,
                color=PALETTE["0"], edgecolor="black", linewidth=0.7, width=0.55,
            )
            for b, v in zip(bars, counts.values):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}",
                         ha="center", va="bottom", fontsize=8, fontweight="bold")
            ax.margins(y=0.15)
        elif _is_discrete(s):
            counts = s.value_counts().sort_index()
            ax.bar(counts.index.astype(int).astype(str), counts.values,
                    color=PALETTE["0"], edgecolor="black", linewidth=0.6, width=0.72)
        else:
            sns.histplot(s, bins=_nice_bin_edges(s), kde=True, ax=ax, color=PALETTE["0"], edgecolor="white",
                         line_kws={"linewidth": 1.8, "color": "#16323F"})
        ax.set_title(_display_label(col), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=9, fontweight="bold")
        _style_axis(ax)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature Distributions (Full Dataset)", y=1.01, fontsize=18, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 4. Boxplots / violin plots by class
# --------------------------------------------------------------------------- #
def plot_feature_by_class(
    df: pd.DataFrame, numeric_cols: Sequence[str], target_col: str, name: str = "04_features_by_class"
) -> Path:
    """
    One panel per feature, split by divorce outcome. Binary features are
    shown as a grouped bar of the rate of "1" per class (a violin plot on a
    two-point variable is uninformative); other features use violin plots.
    """
    n = len(numeric_cols)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.9 * nrows))
    axes = np.array(axes).reshape(-1)
    plot_df = df.copy()
    plot_df["_class"] = plot_df[target_col].map(CLASS_LABELS)
    class_order = ["Not divorced", "Divorced"]
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        if _is_binary(df[col]):
            rate = plot_df.groupby("_class")[col].mean().reindex(class_order)
            bars = ax.bar(
                rate.index, rate.values,
                color=[PALETTE["0"], PALETTE["1"]], edgecolor="black", linewidth=0.7, width=0.55,
            )
            for b, v in zip(bars, rate.values):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0%}",
                         ha="center", va="bottom", fontsize=9.5, fontweight="bold")
            ax.set_ylim(0, 1.18)
            ax.set_ylabel("Share = 1", fontsize=9, fontweight="bold")
        else:
            sns.violinplot(
                data=plot_df, x="_class", y=col, order=class_order, ax=ax,
                hue="_class", hue_order=class_order,
                palette=[PALETTE["0"], PALETTE["1"]],
                legend=False, inner="quartile", cut=0, linewidth=1.1,
            )
            ax.set_ylabel("")
        ax.set_title(_display_label(col), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9)
        for lbl in ax.get_xticklabels():
            lbl.set_fontweight("bold")
        _style_axis(ax)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature Distributions by Divorce Outcome", y=1.01, fontsize=18, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 5. Correlation heatmap
# --------------------------------------------------------------------------- #
def plot_correlation_heatmap(
    df: pd.DataFrame, numeric_cols: Sequence[str], target_col: str, name: str = "05_correlation_heatmap"
) -> Path:
    cols = list(numeric_cols) + [target_col]
    corr = df[cols].corr(numeric_only=True)
    labels = [_display_label(c) for c in cols]
    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 3, 0.58 * len(cols) + 2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7.5, "fontweight": "bold"},
        square=True, linewidths=0.8, linecolor="white",
        cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax,
    )
    cbar = ax.collections[0].colorbar
    cbar.set_label("Pearson r", fontsize=11, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)

    ax.set_title("Correlation Heatmap: Numeric Features + Target", fontsize=15, fontweight="bold", pad=16)
    ax.tick_params(labelsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontweight="bold")
    plt.setp(ax.get_yticklabels(), rotation=0, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 6. Ranked feature-target relationship / importance chart
# --------------------------------------------------------------------------- #
def plot_ranked_relationships(
    series: pd.Series, title: str, xlabel: str, name: str
) -> Path:
    series = series.sort_values(key=lambda s: s.abs())
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(series))))
    colors = ["#C73E5A" if v > 0 else "#2E86AB" for v in series.values]
    ax.barh(series.index, series.values, color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 7. PCA (and optional t-SNE)
# --------------------------------------------------------------------------- #
def plot_pca(X_scaled: np.ndarray, y: pd.Series, name: str = "07_pca_projection") -> Path:
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls, color, label in [(0, PALETTE["0"], "Not divorced"), (1, PALETTE["1"], "Divorced")]:
        mask = y.values == cls
        ax.scatter(proj[mask, 0], proj[mask, 1], s=8, alpha=0.35, color=color, label=label)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title("PCA projection of standardized features")
    ax.legend(markerscale=3)
    return _save(fig, name)


def plot_tsne(X_scaled: np.ndarray, y: pd.Series, name: str = "07b_tsne_projection", n_sample: int = 5000) -> Optional[Path]:
    from sklearn.manifold import TSNE

    rng = np.random.RandomState(42)
    if len(X_scaled) > n_sample:
        idx = rng.choice(len(X_scaled), n_sample, replace=False)
        X_s, y_s = X_scaled[idx], y.iloc[idx]
    else:
        X_s, y_s = X_scaled, y
    tsne = TSNE(n_components=2, random_state=42, init="pca", perplexity=30)
    proj = tsne.fit_transform(X_s)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls, color, label in [(0, PALETTE["0"], "Not divorced"), (1, PALETTE["1"], "Divorced")]:
        mask = y_s.values == cls
        ax.scatter(proj[mask, 0], proj[mask, 1], s=8, alpha=0.35, color=color, label=label)
    ax.set_title(f"t-SNE projection (n={len(X_s):,} sampled)")
    ax.legend(markerscale=3)
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 8. Confusion matrices
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, title: str, name: str) -> Path:
    """
    Built with a plain imshow (rather than sklearn's ConfusionMatrixDisplay)
    so the seaborn whitegrid theme cannot draw gridlines across the cells --
    with ConfusionMatrixDisplay those lines land directly on top of the count
    annotations. Each cell shows the raw count and its share of all
    predictions; the title is hard-wrapped and the colorbar uses a small
    fraction/pad so long titles never collide with it.
    """
    labels = ["Not divorced", "Divorced"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_pct = cm / cm.sum() * 100

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    # vmin=0 (rather than imshow's default autoscale-to-data-min) so the
    # cm.max()/2 contrast threshold below actually matches the rendered
    # color intensity of each cell -- otherwise a mid-range cell can render
    # light-colored but still get assigned white (illegible) text.
    im = ax.imshow(cm, cmap="Blues", aspect="equal", vmin=0, vmax=cm.max())

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11.5, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=11.5, fontweight="bold", rotation=90, va="center")
    ax.set_xlabel("Predicted label", fontsize=12.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("True label", fontsize=12.5, fontweight="bold", labelpad=10)

    # No gridlines through the cells, no axis spines/tick marks cluttering the image.
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#132A38"
            ax.text(
                j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=15, fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count", fontsize=10.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=9)
    cbar.outline.set_visible(False)

    wrapped_title = "\n".join(textwrap.wrap(title, width=38))
    ax.set_title(wrapped_title, fontsize=13.5, fontweight="bold", pad=14)
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 9. ROC curves (all models overlaid)
# --------------------------------------------------------------------------- #
def plot_roc_curves(results: Dict[str, Dict[str, np.ndarray]], name: str = "09_roc_curves") -> Path:
    """
    results: {model_name: {"y_true": arr, "y_proba": arr}}
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    for model_name, d in results.items():
        fpr, tpr, _ = roc_curve(d["y_true"], d["y_proba"])
        auc = roc_auc_score(d["y_true"], d["y_proba"])
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})", linewidth=1.8)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves — held-out test set")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 10. Precision-Recall curves
# --------------------------------------------------------------------------- #
def plot_pr_curves(results: Dict[str, Dict[str, np.ndarray]], pos_rate: float, name: str = "10_pr_curves") -> Path:
    fig, ax = plt.subplots(figsize=(8, 7))
    for model_name, d in results.items():
        precision, recall, _ = precision_recall_curve(d["y_true"], d["y_proba"])
        ap = average_precision_score(d["y_true"], d["y_proba"])
        ax.plot(recall, precision, label=f"{model_name} (AP={ap:.3f})", linewidth=1.8)
    ax.axhline(pos_rate, linestyle="--", color="grey", linewidth=1, label=f"Chance (prevalence={pos_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curves — held-out test set")
    ax.legend(fontsize=8, loc="lower left")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 11. Calibration curve
# --------------------------------------------------------------------------- #
def plot_calibration_curve(y_true, y_proba, model_name: str, name: str = "11_calibration_curve") -> Path:
    fig, ax = plt.subplots(figsize=(7, 7))
    frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac_pos, "o-", color="#C73E5A", label=model_name)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency of divorce")
    ax.set_title(f"Calibration curve — {model_name}")
    ax.legend()
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# Extra: CV model comparison bar chart
# --------------------------------------------------------------------------- #
def plot_cv_comparison(cv_table: pd.DataFrame, metric: str = "roc_auc_mean", err_col: str = "roc_auc_std",
                        name: str = "12_cv_model_comparison") -> Path:
    df = cv_table.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(df))))
    ax.barh(df["model"], df[metric], xerr=df[err_col], color="#2E86AB", edgecolor="black", linewidth=0.5, capsize=3)
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title("Cross-validated model comparison (development set)")
    return _save(fig, name)


def plot_final_test_comparison(test_table: pd.DataFrame, metric: str = "roc_auc",
                                name: str = "13_test_model_comparison") -> Path:
    df = test_table.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(df))))
    ax.barh(df["model"], df[metric], color="#C73E5A", edgecolor="black", linewidth=0.5)
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title("Held-out test-set model comparison")
    return _save(fig, name)


def plot_tabnet_importance(importances: np.ndarray, feature_names: Sequence[str],
                            name: str = "14_tabnet_feature_importance", top_n: int = 20) -> Path:
    s = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top_n)
    s = s.sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(s))))
    ax.barh(s.index, s.values, color="#5C4D7D", edgecolor="black", linewidth=0.4)
    ax.set_xlabel("TabNet feature importance (mask-based)")
    ax.set_title("TabNet global feature importance")
    return _save(fig, name)


# --------------------------------------------------------------------------- #
# 16-18. SHAP analysis (final model)
# --------------------------------------------------------------------------- #
def plot_shap_beeswarm(
    shap_values: np.ndarray, X_transformed: np.ndarray, feature_names: Sequence[str],
    model_name: str, name: str = "16_shap_beeswarm", max_display: int = 15,
) -> Path:
    """
    Classic SHAP summary/beeswarm plot: one dot per (sample, feature), x =
    that sample's SHAP contribution, color = the feature's own value (red =
    high, blue = low). Shows both the magnitude AND the direction of each
    feature's effect, which a plain bar-chart of mean|SHAP| cannot.
    """
    import shap

    display_names = [_clean_transformed_name(f) for f in feature_names]
    shap.summary_plot(
        shap_values, X_transformed, feature_names=display_names,
        max_display=max_display, show=False, plot_size=(9.5, 0.42 * min(max_display, len(feature_names)) + 2.2),
    )
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_title(f"SHAP Summary — {model_name} (impact on divorce prediction)",
                 fontsize=14, fontweight="bold", pad=16)
    ax.set_xlabel(ax.get_xlabel(), fontsize=11.5, fontweight="bold")
    for lbl in ax.get_yticklabels():
        lbl.set_fontweight("bold")
        lbl.set_fontsize(9.5)
    fig.tight_layout()
    return _save(fig, name)


def plot_shap_bar(
    mean_abs_shap: pd.Series, model_name: str, name: str = "17_shap_bar_importance", top_n: int = 15,
) -> Path:
    """Ranked bar chart of mean |SHAP value| -- the magnitude-only companion to the beeswarm plot."""
    s = mean_abs_shap.copy()
    s.index = [_clean_transformed_name(f) for f in s.index]
    s = s.sort_values(ascending=False).head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.42 * len(s))))
    bars = ax.barh(s.index, s.values, color="#5C4D7D", edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, s.values):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:.3f}",
                 va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value| (impact on model output, log-odds)", fontsize=11, fontweight="bold")
    ax.set_title(f"SHAP Global Feature Importance — {model_name}", fontsize=13.5, fontweight="bold", pad=14)
    ax.margins(x=0.12)
    _style_axis(ax)
    fig.tight_layout()
    return _save(fig, name)


def plot_shap_dependence(
    feature_raw_values: np.ndarray, shap_col_values: np.ndarray, feature_col: str,
    name: str,
) -> Path:
    """
    SHAP dependence plot for one feature, in the feature's ORIGINAL units
    (not the standardized/transformed scale SHAP was computed on -- since
    StandardScaler is a monotonic per-feature transform, pairing raw values
    with their corresponding SHAP contributions index-for-index is valid and
    far more interpretable on the x-axis).
    """
    label = _display_label(feature_col)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sc = ax.scatter(
        feature_raw_values, shap_col_values, c=feature_raw_values, cmap="RdBu_r",
        s=22, alpha=0.75, edgecolor="white", linewidth=0.3,
    )
    ax.axhline(0, color="grey", linewidth=0.9, linestyle="--")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(label, fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_xlabel(label, fontsize=12, fontweight="bold")
    ax.set_ylabel("SHAP value (impact on divorce log-odds)", fontsize=11.5, fontweight="bold")
    ax.set_title(f"SHAP Dependence — {label}", fontsize=13.5, fontweight="bold", pad=14)
    _style_axis(ax)
    fig.tight_layout()
    return _save(fig, name)
