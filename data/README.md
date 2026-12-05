# Data

## 1. Marriage-longevity dataset (required, not included)

- **Source:** Kaggle, *"Marriage Longevity. What Makes Relationships Last?"* (`sergionefedov/marriage-longevity-what-makes-relationships-last`).
- **Why it is not included:** the dataset is not redistributed here. Obtain it from the original source.
- **Where to put it:** save the file as `data/marriage_longevity_master.csv`. If you have the accompanying data dictionary, it can also go in `data/` as `data_dictionary.csv`.

The file has 45,000 rows (one per marriage) and these 24 columns:

| Column | Role |
|---|---|
| `marriage_id` | identifier, excluded |
| `marriage_number`, `age_at_marriage`, `age_gap_years`, `n_children`, `child_before_marriage`, `cohabited_before`, `premarital_counseling` | predictors: marital history and demographics |
| `education_level` (5 levels), `religious_attendance` (4 levels) | predictors: categorical |
| `household_income_usd`, `financial_stress`, `both_employed` | predictors: socioeconomic |
| `criticism`, `contempt`, `defensiveness`, `stonewalling`, `repair_attempt_success`, `positive_negative_ratio`, `conflict_frequency_weekly`, `shared_activities_weekly` | predictors: relationship behaviour |
| `years_married` | excluded from the predictors; follow-up time in the survival analysis |
| `years_to_divorce` | excluded (leakage) |
| `divorced` | outcome (1 = divorced, 0 = intact) |

## 2. UCI Divorce Predictors Scale (included)

- **Path:** `external/uci_divorce_predictors/raw/divorce.csv`
- **Contents:** 170 respondents (84 divorced, 86 married); 54 items rated 0–4 (`Atr1`–`Atr54`); the outcome is `Class` (1 = divorced). The file is semicolon-separated.
- **Source:** UCI Machine Learning Repository, https://doi.org/10.24432/C53W5P
- **Licence:** CC BY 4.0.
- **Original study:** Yöntem, M. K., Adem, K., İlhan, T., & Kılıçarslan, S. (2019). Divorce prediction using correlation based feature selection and artificial neural networks. *Nevşehir Hacı Bektaş Veli Üniversitesi SBE Dergisi*, 9(1), 259–273.
