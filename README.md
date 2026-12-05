# Divorce Prediction: a Comparative and Interpretable Machine Learning Framework

Code for the study *"A Comparative and Interpretable Machine Learning Framework for Predicting Marital Dissolution and Time to Divorce"* (A. M. Salaheldin and N. Saleh).

The repository contains a reproducible, leakage-safe pipeline that:

1. predicts whether a marriage ends in divorce (binary classification) from 20 demographic, socioeconomic and relationship-behaviour variables;
2. models **time to divorce** with survival analysis;
3. evaluates the models with confidence intervals, formal statistical tests, calibration and decision-curve analysis;
4. explains the predictions with SHAP, SHAP interaction values, accumulated local effects and behavioural counterfactuals;
5. replicates the framework on the public UCI *Divorce Predictors Scale* dataset.

No results, trained models or manuscript files are included. Running the code regenerates every table and figure in `outputs/`.

---

## Repository structure

```
divorce-prediction-ml/
├── main.py                     # Stage 1: core classification pipeline
├── run_advanced.py             # Stage 2: advanced analyses (each module in its own subprocess)
├── requirements.txt            # pinned dependencies
├── src/
│   ├── utils.py                # paths, constants (seed, split), logging, metrics
│   ├── data_preprocessing.py   # loading, quality checks, leakage analysis, split, preprocessing pipelines
│   ├── visualizations.py       # EDA and evaluation figures
│   ├── train_models.py         # model registry, preprocessing experiments, tuning, repeated CV
│   ├── tabnet_model.py         # TabNet training and configuration search
│   ├── tabnet_runner.py        # TabNet in an isolated process (see "Known issue")
│   ├── evaluate_models.py      # held-out evaluation, feature importance, SHAP, model selection
│   └── advanced/
│       ├── common.py               # shared helpers for the advanced modules
│       ├── stats_tests.py          # bootstrap CIs, DeLong, McNemar, Nadeau–Bengio, Friedman–Nemenyi
│       ├── calibration.py          # calibration metrics, Platt/isotonic, thresholds, decision curves
│       ├── survival.py             # Kaplan–Meier, Cox PH, random survival forest, gradient-boosted Cox
│       ├── ablation_robustness.py  # feature-group ablation, seed stability, learning curves, subgroups
│       ├── xai.py                  # SHAP interactions, ALE vs. PDP, cross-model agreement, counterfactuals
│       ├── new_models.py           # EBM, voting/stacking ensembles, Optuna with nested CV
│       ├── ft_transformer_runner.py# FT-Transformer (PyTorch, isolated process)
│       └── uci_replication.py      # external replication on the UCI Divorce Predictors Scale
└── data/
    ├── README.md                   # how to obtain and place the data
    └── external/uci_divorce_predictors/raw/divorce.csv   # UCI DPS data (CC BY 4.0)
```

---

## 1. Installation

Python **3.14** was used for development; Python 3.11–3.12 also works with the same packages if a wheel is missing for your platform.

```bash
git clone https://github.com/<your-account>/divorce-prediction-ml.git
cd divorce-prediction-ml
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

---

## 2. Data

Two datasets are used. See [`data/README.md`](data/README.md) for details.

| Dataset | Used by | Included? |
|---|---|---|
| Marriage-longevity dataset (45,000 records, 24 columns; Kaggle) | `main.py`, all advanced modules except `uci` | **No.** Place it at `data/marriage_longevity_master.csv` |
| UCI Divorce Predictors Scale (170 respondents, 54 items; CC BY 4.0, doi:10.24432/C53W5P) | `run_advanced.py uci` | Yes |

---

## 3. Running the pipeline

### Stage 1: core classification pipeline

```bash
python main.py
```

This command runs the following steps:

1. data-quality checks and leakage analysis;
2. exploratory figures;
3. a stratified 80/20 development/test split (seed 42);
4. comparison of preprocessing options;
5. randomised hyperparameter search (inner 3-fold CV) and 5 × 2 repeated stratified CV for 13 models;
6. TabNet training;
7. a single evaluation on the held-out test set;
8. feature importance, SHAP and final model selection.

The run takes about 30 minutes on a 10-core laptop.

Optional flags:

```bash
python main.py --skip-tabnet   # skip the deep-learning stage (debugging only)
python main.py --skip-tsne     # skip the slower t-SNE projection
```

### Stage 2: advanced analyses

Stage 2 requires the models and predictions produced by Stage 1.

```bash
python run_advanced.py                  # all modules, in order
python run_advanced.py stats survival   # selected modules only
```

| Module | What it does | Approx. time |
|---|---|---|
| `stats` | Paired-bootstrap 95% CIs, ΔAUC CIs, DeLong, McNemar, Nadeau–Bengio corrected *t*-test, Friedman–Nemenyi with Holm correction | 10 min |
| `calibration` | ECE, calibration-in-the-large, slope, O/E; Platt/isotonic recalibration on out-of-fold predictions; threshold rules; decision curves | 10 min |
| `survival` | Kaplan–Meier and log-rank tests; Cox PH with Schoenfeld test; random survival forest; gradient-boosted Cox; Harrell's/Uno's C, time-dependent AUC, integrated Brier score; survival SHAP | 15 min |
| `ablation` | Feature-group ablation, 10-seed stability, learning curves, subgroup and fairness metrics | 25 min |
| `xai` | SHAP interaction values, ALE vs. PDP, cross-model SHAP agreement, permutation importance, counterfactuals | 15 min |
| `new_models` | Explainable boosting machine, soft-voting and stacking ensembles, Optuna TPE with nested CV | 60–90 min |
| `ft_transformer` | FT-Transformer (three configurations, early stopping) | 10 min |
| `uci` | External replication on the UCI Divorce Predictors Scale | 2 min |

Each module runs in its own subprocess and writes a log to `outputs/advanced/logs/<module>.log`.

---

## 4. Outputs

All outputs are written to `outputs/`, which git ignores:

```
outputs/
├── tables/        # CSV + XLSX tables from main.py
├── figures/       # PNG figures from main.py
├── models/        # fitted scikit-learn Pipelines (.joblib), TabNet checkpoint
├── predictions/   # per-model test-set predictions (y_true, y_pred, y_proba_divorced)
└── advanced/
    ├── tables/    # A1–A6 statistics, B1–B5 calibration, C1–C5 survival, D1–D4 robustness,
    │              # E1–E5 explainability, F1–F5 additional models, G1–G5 UCI replication
    ├── figures/
    ├── predictions/
    ├── models/
    └── logs/
```

To score new records with a fitted pipeline:

```python
import joblib, pandas as pd
pipe = joblib.load("outputs/models/CatBoost.joblib")
X_new = pd.DataFrame([...])          # the 20 feature columns listed in data/README.md
p_divorce = pipe.predict_proba(X_new)[:, 1]
```

---

## 5. Methodological notes

- **Leakage control.** Three columns are excluded from the predictors:
  - `marriage_id`, an identifier;
  - `years_to_divorce`, which is present only for divorced couples;
  - `years_married`, which equals `years_to_divorce` for divorced couples.

  `years_married` is used only as the follow-up time in the survival analysis.
- **Validation.** All preprocessing is fitted inside scikit-learn pipelines on training folds only. The test set is used exactly once per model. The global seed is `RANDOM_SEED = 42` in `src/utils.py`.
- **Survival setup.** The time is `years_married`, the event is `divorced = 1`, and intact marriages are right-censored.
- **Known issue (macOS, arm64).** Importing `torch` and fitting XGBoost in the same process can crash with a `SIGSEGV` in `libomp`. TabNet and the FT-Transformer therefore run in separate processes that never import the gradient-boosting libraries. If your platform does not have this problem, the behaviour is identical.
- **Dependency note.** `lifelines` and `dice-ml` are deliberately not used, because both require pandas < 3. The survival analyses use `scikit-survival` and `statsmodels`, and counterfactuals are generated by a custom search in `src/advanced/xai.py`.

---

## 6. Responsible use

This code is for research and education only. The predicted probabilities describe statistical associations in the training data. They are not a diagnosis or judgement about any individual couple and must not be used to make decisions about real relationships. Counterfactual explanations describe the model, not causal effects.

---

## 7. Citation

If you use this code, please cite the accompanying article (citation details to be added on publication) and this repository (see [`CITATION.cff`](CITATION.cff)). Please also cite the UCI dataset:

> Yöntem, M. K., Adem, K., İlhan, T., & Kılıçarslan, S. (2019). *Divorce Predictors Data Set*. UCI Machine Learning Repository. https://doi.org/10.24432/C53W5P

## 8. License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The UCI dataset in `data/external/` is distributed under CC BY 4.0 by its original authors.
