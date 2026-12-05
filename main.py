#!/usr/bin/env python
"""
main.py
-------
End-to-end, reproducible pipeline for the divorce-prediction project.

Run with:
    python main.py

All stages are logged to stdout. Intermediate and final artifacts are written
to outputs/{tables,figures,models,predictions}/. See README.md for details.
"""

from __future__ import annotations

import os

# --------------------------------------------------------------------------- #
# Thread-safety guard, set BEFORE numpy/scikit-learn/xgboost/lightgbm/torch are
# imported. On macOS, loading several native OpenMP runtimes in one process
# (Homebrew's libomp for XGBoost, LightGBM's bundled copy, Apple's Accelerate
# BLAS via numpy, plus sklearn's own n_jobs=-1 thread pools) can crash with a
# SIGSEGV deep inside libomp's thread-barrier code once enough libraries have
# spun up their own thread teams. Capping thread counts and allowing duplicate
# runtimes to coexist avoids the crash; it was reproduced and confirmed via
# the macOS crash report during development of this pipeline (SIGSEGV in
# libomp.dylib __kmp_launch_worker, triggered right as XGBoost started).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# NOTE: `src.tabnet_model` (and therefore `torch`) is deliberately NOT
# imported here. On this machine, importing torch and then fitting an
# XGBClassifier in the same process reproducibly SIGSEGVs inside
# libomp.dylib (see src/tabnet_runner.py docstring for the full
# investigation). TabNet is run in an isolated subprocess (Stage 6) instead.
from src import data_preprocessing as dp
from src import evaluate_models as em
from src import train_models as trm
from src import visualizations as viz
from src.utils import (
    MODELS_DIR,
    PREDICTIONS_DIR,
    RANDOM_SEED,
    TABLES_DIR,
    ensure_dirs,
    format_seconds,
    get_logger,
    save_table,
)

logger = get_logger("main")

INTERPRETABILITY_RANK = {
    "LogisticRegression": 1,
    "DecisionTree": 2,
    "RandomForest": 3,
    "ExtraTrees": 3,
    "GradientBoosting": 3,
    "HistGradientBoosting": 3,
    "XGBoost": 3,
    "LightGBM": 3,
    "CatBoost": 3,
    "KNN": 4,
    "SVM (RBF, probability)": 5,
}


def parse_args():
    p = argparse.ArgumentParser(description="Divorce prediction end-to-end pipeline")
    p.add_argument("--skip-tabnet", action="store_true", help="Skip the TabNet stage (debugging)")
    p.add_argument("--skip-tsne", action="store_true", help="Skip the (slower) t-SNE plot")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.time()
    ensure_dirs()
    np.random.seed(RANDOM_SEED)

    logger.info("=" * 70)
    logger.info("STAGE 1: Load data & data-quality inspection")
    logger.info("=" * 70)
    df = dp.load_data()
    quality_report = dp.build_quality_report(df)
    leakage_report = dp.build_leakage_report(df)
    corr_report = dp.correlation_with_target(df)
    save_table(quality_report, TABLES_DIR / "01_dataset_quality_summary.csv")
    save_table(leakage_report, TABLES_DIR / "01b_leakage_analysis.csv")
    save_table(corr_report.reset_index().rename(columns={"index": "feature"}),
               TABLES_DIR / "01c_feature_target_correlation.csv")
    duplicate_rows = int(df.duplicated().sum())
    logger.info(f"Duplicate rows: {duplicate_rows}")
    logger.info(f"Target distribution:\n{df['divorced'].value_counts(normalize=True)}")

    logger.info("=" * 70)
    logger.info("STAGE 2: Exploratory data analysis figures")
    logger.info("=" * 70)
    viz.plot_target_distribution(df["divorced"])
    viz.plot_missing_data(df)
    viz.plot_feature_distributions(df, dp.NUMERIC_FEATURES)
    viz.plot_feature_by_class(df, dp.NUMERIC_FEATURES, "divorced")
    viz.plot_correlation_heatmap(df, dp.NUMERIC_FEATURES, "divorced")
    viz.plot_ranked_relationships(
        corr_report["correlation_with_target"],
        title="Feature correlation with divorce outcome (ranked)",
        xlabel="Pearson correlation with target",
        name="06_ranked_feature_target_correlation",
    )

    logger.info("=" * 70)
    logger.info("STAGE 3: Train/dev/test split (leakage-safe feature set)")
    logger.info("=" * 70)
    bundle = dp.make_data_bundle(df)
    X_train, X_test = bundle.X_train, bundle.X_test
    y_train, y_test = bundle.y_train, bundle.y_test
    numeric_features, categorical_features = dp.get_feature_lists(X_train)
    logger.info(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    logger.info(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    # PCA / t-SNE visualization on standardized dev features
    viz_pre = dp.build_preprocessor(numeric_features, categorical_features, "median", "standard")
    X_train_viz = viz_pre.fit_transform(X_train)
    X_train_viz = np.asarray(X_train_viz)
    viz.plot_pca(X_train_viz, y_train)
    if not args.skip_tsne:
        try:
            viz.plot_tsne(X_train_viz, y_train)
        except Exception as e:
            logger.warning(f"t-SNE failed/skipped: {e}")

    logger.info("=" * 70)
    logger.info("STAGE 4: Preprocessing experiments")
    logger.info("=" * 70)
    preproc_table = trm.run_preprocessing_experiments(
        X_train, y_train, numeric_features, categorical_features
    )
    save_table(preproc_table, TABLES_DIR / "02_preprocessing_comparison.csv")

    logger.info("=" * 70)
    logger.info("STAGE 5: Model registry, hyperparameter tuning, repeated CV")
    logger.info("=" * 70)
    base_preprocessor = dp.build_preprocessor(
        numeric_features, categorical_features, numeric_imputer="median", scaler="standard"
    )
    registry = trm.build_model_registry()
    logger.info(f"Optional gradient-boosting libraries: {trm.OPTIONAL_LIBS_STATUS}")

    hyperparam_rows = []
    cv_rows = []
    test_rows = []
    fitted_pipelines = {}
    test_results_for_roc = {}

    for spec in registry:
        logger.info(f"--- {spec.name} ---")
        best_pipeline, best_params, search_cv_score, tune_seconds = trm.tune_model(
            spec, base_preprocessor, X_train, y_train
        )
        hyperparam_rows.append(
            {
                "model": spec.name,
                "best_params": json.dumps(best_params, default=str),
                "search_cv_roc_auc": search_cv_score,
                "tuning_seconds": round(tune_seconds, 1),
                "notes": spec.notes,
            }
        )

        cv_metrics = trm.repeated_cv_assess(
            best_pipeline, X_train, y_train, max_train_samples=spec.max_train_samples
        )
        cv_rows.append({"model": spec.name, **cv_metrics})

        # Refit tuned pipeline on the FULL development set, then score on test
        final_pipeline = clone(best_pipeline)
        final_pipeline.fit(X_train, y_train)
        eval_result = em.evaluate_on_test(final_pipeline, X_test, y_test)
        test_rows.append({"model": spec.name, **eval_result["metrics"]})
        fitted_pipelines[spec.name] = final_pipeline
        test_results_for_roc[spec.name] = {
            "y_true": y_test.values,
            "y_proba": eval_result["y_proba"],
        }

        # Persist model + predictions
        safe_name = spec.name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        # compress=3: these are unpruned tree ensembles (some tuned to
        # max_depth=None, n_estimators<=600) that can otherwise serialize to
        # several hundred MB uncompressed.
        joblib.dump(final_pipeline, MODELS_DIR / f"{safe_name}.joblib", compress=3)
        pred_df = pd.DataFrame(
            {
                "y_true": y_test.values,
                "y_pred": eval_result["y_pred"],
                "y_proba_divorced": eval_result["y_proba"],
            },
            index=X_test.index,
        )
        pred_df.to_csv(PREDICTIONS_DIR / f"{safe_name}_test_predictions.csv")

    hyperparam_table = pd.DataFrame(hyperparam_rows)
    cv_table = pd.DataFrame(cv_rows)
    test_table = pd.DataFrame(test_rows)
    save_table(hyperparam_table, TABLES_DIR / "04_hyperparameter_settings.csv")
    save_table(cv_table, TABLES_DIR / "03_cv_results_all_models.csv")
    save_table(test_table, TABLES_DIR / "05_final_test_comparison.csv")

    logger.info("=" * 70)
    logger.info("STAGE 6: TabNet (isolated subprocess -- see src/tabnet_runner.py)")
    logger.info("=" * 70)
    tabnet_status_path = TABLES_DIR / "_tabnet_status.json"
    tabnet_importance_path = TABLES_DIR / "_tabnet_feature_importance_raw.csv"
    tabnet_pred_path = PREDICTIONS_DIR / "TabNet_test_predictions.csv"
    for p in (tabnet_status_path, tabnet_importance_path, tabnet_pred_path):
        p.unlink(missing_ok=True)

    if not args.skip_tabnet:
        logger.info("Launching isolated TabNet subprocess (keeps torch out of the "
                     "xgboost/lightgbm/catboost process -- see main.py header comment)...")
        proc = subprocess.run([sys.executable, "-m", "src.tabnet_runner"], cwd=str(Path(__file__).resolve().parent))
        if proc.returncode != 0:
            logger.error(f"TabNet subprocess exited with code {proc.returncode}")

    if tabnet_status_path.exists():
        with open(tabnet_status_path) as f:
            tabnet_status = json.load(f)
    else:
        tabnet_status = {"available": False, "error": "skipped by flag" if args.skip_tabnet
                          else "subprocess did not produce a status file (see log above for its stderr)"}

    if tabnet_status.get("available"):
        tb_metrics_test = tabnet_status["test_metrics"]
        test_table_with_tabnet = pd.concat(
            [test_table, pd.DataFrame([{"model": "TabNet", **tb_metrics_test}])],
            ignore_index=True,
        )
        tabnet_pred_df = pd.read_csv(tabnet_pred_path, index_col=0)
        test_results_for_roc["TabNet"] = {
            "y_true": tabnet_pred_df["y_true"].values,
            "y_proba": tabnet_pred_df["y_proba_divorced"].values,
        }
        tabnet_imp_df = pd.read_csv(tabnet_importance_path)
        viz.plot_tabnet_importance(
            tabnet_imp_df["importance"].values, tabnet_imp_df["feature"].values
        )
        viz.plot_confusion_matrix(
            tabnet_pred_df["y_true"].values, tabnet_pred_df["y_pred"].values,
            "Confusion matrix — TabNet (test set)", "08b_confusion_matrix_tabnet",
        )
        logger.info(f"TabNet best params: {tabnet_status['best_params']}")
        logger.info(f"TabNet val ROC-AUC: {tabnet_status['val_auc']:.4f} | "
                     f"test ROC-AUC: {tb_metrics_test['roc_auc']:.4f}")
    else:
        logger.warning(f"TabNet unavailable/skipped: {tabnet_status.get('error', 'unknown')}")
        save_table(
            pd.DataFrame([{"status": "unavailable", "detail": tabnet_status.get("error", "unknown")}]),
            TABLES_DIR / "05b_tabnet_val_test_metrics.csv",
        )
        test_table_with_tabnet = test_table

    save_table(test_table_with_tabnet, TABLES_DIR / "05_final_test_comparison.csv")

    logger.info("=" * 70)
    logger.info("STAGE 7: Evaluation figures")
    logger.info("=" * 70)
    viz.plot_cv_comparison(cv_table)
    viz.plot_final_test_comparison(test_table_with_tabnet)
    viz.plot_roc_curves(test_results_for_roc)
    viz.plot_pr_curves(test_results_for_roc, pos_rate=float(y_test.mean()))

    non_dummy = test_table[test_table["model"] != "Dummy (baseline)"]
    best_conventional_name = non_dummy.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    best_conventional_pipeline = fitted_pipelines[best_conventional_name]
    best_conventional_proba = test_results_for_roc[best_conventional_name]["y_proba"]
    best_conventional_pred = (best_conventional_proba >= 0.5).astype(int)
    viz.plot_confusion_matrix(
        y_test.values, best_conventional_pred,
        f"Confusion matrix — {best_conventional_name} (test set, best conventional model)",
        "08a_confusion_matrix_best_conventional",
    )

    logger.info("=" * 70)
    logger.info("STAGE 8: Model selection, feature importance, interpretability")
    logger.info("=" * 70)
    selection = em.select_final_model(
        cv_table[cv_table["model"] != "Dummy (baseline)"],
        test_table[test_table["model"] != "Dummy (baseline)"],
        INTERPRETABILITY_RANK,
    )
    save_table(selection["ranking"], TABLES_DIR / "06_final_model_ranking.csv")
    final_model_name = selection["selected_model"]
    final_pipeline = fitted_pipelines[final_model_name]
    logger.info(f"SELECTED FINAL MODEL: {final_model_name}")

    viz.plot_calibration_curve(
        y_test.values, test_results_for_roc[final_model_name]["y_proba"], final_model_name
    )

    # Feature importance comparison across explainable models
    importance_tables = {}
    for name, pipe in fitted_pipelines.items():
        tree_imp = em.extract_tree_importance(pipe)
        if tree_imp is not None:
            importance_tables[name] = tree_imp
        logreg_imp = em.extract_logreg_coefficients(pipe)
        if logreg_imp is not None:
            importance_tables[name] = logreg_imp

    if importance_tables:
        combined = pd.DataFrame(importance_tables)
        save_table(combined.reset_index().rename(columns={"index": "feature"}),
                   TABLES_DIR / "07_feature_importance_comparison.csv")

        if final_model_name in importance_tables:
            top_feats = importance_tables[final_model_name].head(15)
            viz.plot_ranked_relationships(
                top_feats, title=f"Top feature importances — {final_model_name}",
                xlabel="Importance", name="15_final_model_feature_importance",
            )

    # Permutation importance for the final model (model-agnostic, test-set based)
    try:
        perm_imp = em.compute_permutation_importance(final_pipeline, X_test, y_test)
        save_table(perm_imp, TABLES_DIR / "08_permutation_importance_final_model.csv")
    except Exception as e:
        logger.warning(f"Permutation importance failed: {e}")

    # SHAP for the final model (best-effort)
    try:
        shap_sample_size = min(500, len(X_test))
        shap_result = em.compute_shap_values(
            final_pipeline, X_test.sample(shap_sample_size, random_state=RANDOM_SEED)
        )
        if shap_result is not None:
            sv, X_t, X_raw, feat_names = (
                shap_result["shap_values"], shap_result["X"],
                shap_result["X_raw"], shap_result["feature_names"],
            )
            mean_abs_shap = pd.Series(
                np.abs(sv).mean(axis=0), index=feat_names, name="mean_abs_shap",
            ).sort_values(ascending=False)
            save_table(
                mean_abs_shap.reset_index().rename(columns={"index": "feature"}),
                TABLES_DIR / "09_shap_mean_abs_importance.csv",
            )
            # Raw SHAP matrix + the rows it was computed on, for full reproducibility
            # of the plots below without re-running the model.
            save_table(pd.DataFrame(sv, columns=feat_names), TABLES_DIR / "09b_shap_values_sample.csv")
            save_table(X_raw, TABLES_DIR / "09c_shap_X_raw_sample.csv")

            viz.plot_shap_beeswarm(sv, X_t, feat_names, final_model_name)
            viz.plot_shap_bar(mean_abs_shap, final_model_name)

            # Dependence plots for the two most influential ORIGINAL (non-one-hot)
            # features, in their natural units.
            numeric_top = [f for f in mean_abs_shap.index if f.startswith("num__")][:2]
            for feat in numeric_top:
                raw_col = feat.removeprefix("num__")
                if raw_col in X_raw.columns:
                    col_idx = feat_names.index(feat)
                    viz.plot_shap_dependence(
                        X_raw[raw_col].values, sv[:, col_idx], raw_col,
                        name=f"18_shap_dependence_{raw_col}",
                    )
            logger.info(f"SHAP top features (mean |SHAP|): {mean_abs_shap.head(5).round(3).to_dict()}")
    except Exception as e:
        logger.warning(f"SHAP stage failed: {e}")

    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    elapsed = time.time() - t_start
    logger.info(f"Total runtime: {format_seconds(elapsed)}")
    logger.info(f"Final selected model: {final_model_name}")
    best_row = test_table_with_tabnet[test_table_with_tabnet["model"] == final_model_name].iloc[0]
    logger.info(f"Final test ROC-AUC={best_row['roc_auc']:.4f} | "
                f"PR-AUC={best_row['pr_auc']:.4f} | F1={best_row['f1']:.4f} | "
                f"Accuracy={best_row['accuracy']:.4f} | MCC={best_row['mcc']:.4f}")

    summary = {
        "final_model": final_model_name,
        "final_test_metrics": best_row.to_dict(),
        "tabnet_available": tabnet_status.get("available", False),
        "optional_libs": trm.OPTIONAL_LIBS_STATUS,
        "runtime_seconds": elapsed,
        "duplicate_rows": duplicate_rows,
        "n_rows": len(df),
        "n_features_used": len(numeric_features) + len(categorical_features),
    }
    with open(TABLES_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
