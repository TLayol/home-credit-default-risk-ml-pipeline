# Technical Report — Home Credit Default Risk ML Pipeline (`PPA.MP03_Group9`)

> **Course:** Machine Learning / Python Programming for AI (`PPA.MP03`)  
> **Team:** Group 9 — Nguyễn Thành Trung, Nguyễn Anh Minh, Đào Anh Quân, Nguyễn Hoàng Anh, Bùi Tùng Lâm  
> **Dataset:** Home Credit Default Risk (`application_train.csv` — `307,511` applications, `122` columns)

---

## 1. Context & Problem Framing

Retail lenders serving thin-file consumers face an asymmetric cost trade-off: approving an applicant who defaults incurs principal loss (`False Negative`), whereas flagging a creditworthy applicant triggers secondary manual verification cost (`False Positive`).

| Criterion | Specification |
| :--- | :--- |
| **Observation Unit** | One retail loan application (`SK_ID_CURR`). |
| **Decision Supported** | Pre-disbursement risk ranking and officer triage (fast-track low risk vs manual underwriting review for flagged risk). |
| **Prediction Timing** | Application submission time (`Application Time`), strictly before disbursement. |
| **Target & Problem Type** | Binary `TARGET ∈ {0, 1}` (`1`: payment difficulty / default — **8.07%** / `24,825` rows; `0`: repaid on time — **91.93%** / `282,686` rows; imbalance **11.4 : 1**). |
| **Positive Class** | `TARGET = 1` (Default), reflecting principal-loss dominance over secondary review cost. |
| **Primary Metrics** | `ROC-AUC` (global ranking discrimination) & `PR-AUC` (minority-class enrichment), paired with `F2-Score` ($\beta=2$, weighting Recall 4x higher than Precision) & `Recall` at operating cutoffs. |
| **Deployment Boundary** | Human-in-the-loop decision-support only; Precision (~17.6% at cutoff `0.50`) makes fully automated rejection unacceptable. |

---

## 2. Dataset, Feature Selection, Data Quality & Leakage Audit

Auditing `application_train.csv` (`307,511` rows x `122` columns) established:
- **Primary key & duplicates:** `SK_ID_CURR` is 100% unique with `0` exact duplicate rows (`outputs/tables/data_dictionary.csv`).
- **Systemic anomalies:** `DAYS_EMPLOYED == 365243` appears in `55,374` records (`18.01%`, encoding pensioners/unemployed) and `CODE_GENDER == 'XNA'` occurs in `4` records.
- **No invalid negatives:** `0` non-positive `AMT_CREDIT`, `0` non-positive `AMT_INCOME_TOTAL`, and `0` non-negative `DAYS_BIRTH` values exist in the historical file; zero-safe division guards future inference payloads against `0` denominators and `np.inf`.

### Feature Selection & Anti-Leakage Rationale (`122` -> `28` Features)
From `122` raw attributes, `28` modeling inputs (`19` numeric including `DAYS_EMPLOYED_ANOM` + `9` categorical) were selected while keeping all `307,511` rows intact:
1. **Excluded ID & Target:** `SK_ID_CURR` and `TARGET` are enforced out of `X` via `validate_no_leakage_columns()`.
2. **Excluded ultra-sparse building metadata & redundant flags:** `47` property-valuation metrics with `47%–70%` missingness, `OWN_CAR_AGE` (`65.99%` missing), binary `FLAG_DOCUMENT_*` paperwork indicators, and `REGION_RATING_CLIENT` (redundant with `REGION_RATING_CLIENT_W_CITY`, $r = 0.9508$).
3. **Train-only collinearity screening (`collinearity_audit_train.csv`):** Computed strictly on `X_train` (`215,257` rows) at $|r| \ge 0.90$. Only `AMT_CREDIT` vs `AMT_GOODS_PRICE` ($r = 0.987$) crossed `0.90`; both are retained intentionally because the loan-to-goods margin carries credit signal for tree splits while `LogisticRegression` uses L2 regularization (`C=1.0`).
4. **Row-wise leak-free engineering:** Negative day counts converted to `AGE_YEARS` and `EMPLOYED_YEARS`; `DAYS_EMPLOYED == 365243` preserved via explicit `DAYS_EMPLOYED_ANOM` binary flag before setting sentinel days to `NaN`; financial burden ratios `PAYMENT_RATE`, `INCOME_CREDIT_PERC`, `ANNUITY_INCOME_PERC` computed via zero-safe `_safe_divide()`.

---

## 3. EDA Insights Tied to Modeling

![EDA Distributions](../outputs/figures/eda_distributions.png)

1. **Extreme class imbalance (`8.07%` defaults):** Motivates stratified splitting, `class_weight='balanced'`, and tracking `PR-AUC` + `F2-Score` rather than naive `Accuracy`.
2. **External scores dominate linear separability:** `EXT_SOURCE_2` and `EXT_SOURCE_3` exhibit substantially lower values among defaults, motivating explicit missingness indicators (`EXT_SOURCE_1` missing `56.38%`, `EXT_SOURCE_3` missing `19.83%`).
3. **Structural difference in `365243` sentinel records:** Grouping `DAYS_EMPLOYED == 365243` as an explicit `DAYS_EMPLOYED_ANOM` feature prevents median employment-length imputation from discarding retiree/non-employed segment risk differences.

---

## 4. Leak-Free Splitting & Scikit-Learn Pipeline

All transformations occur **after** a `70 / 15 / 15` stratified split (`outputs/tables/data_split_summary.csv`):
- **Train:** `215,257` rows (`17,377` defaults, `8.073%`)
- **Validation:** `46,127` rows (`3,724` defaults, `8.073%`)
- **Blind Test:** `46,127` rows (`3,724` defaults, `8.073%`)

Every model wraps an isolated `ColumnTransformer` (`src/pipeline_builder.py`):
- **Numeric branch (`19` features):** `SimpleImputer(strategy='median', add_indicator=True)` -> `StandardScaler()`. Preserves missingness flags (`EXT_SOURCE_1`, `EXT_SOURCE_3`, `EMPLOYED_YEARS`, etc.) rather than erasing MNAR signals.
- **Categorical branch (`9` features):** `SimpleImputer(strategy='constant', fill_value='Missing')` -> `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`. Avoids silently mislabeling `31.35%` missing `OCCUPATION_TYPE` rows or `'XNA'` gender rows as the modal class.
- **Post-transform assertion:** `validate_preprocessed_matrix()` confirms `83` output features with zero `NaN` and zero `Inf`.

---

## 5. Model Benchmarking & Hyperparameter Sensitivity

From `outputs/tables/model_comparison.csv` on the `70/15/15` Validation split:

| Model | Preprocessing | Train ROC-AUC | Val ROC-AUC | Val PR-AUC | Val F2 | Val Recall | Val Prec | Val Acc | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | Median+Ind + Z \| OHE(Missing) | 0.8027 | **0.7611** | **0.2495** | **0.4208** | 0.6662 | 0.1701 | 0.7107 | 11.80 |
| Logistic Regression | Median+Ind + Z + L2 \| OHE(Missing) | 0.7473 | 0.7471 | 0.2295 | 0.4083 | **0.6770** | 0.1578 | 0.6822 | 4.30 |
| Random Forest | Median+Ind + Z \| OHE(Missing) | 0.8304 | 0.7463 | 0.2299 | 0.4108 | 0.6380 | 0.1694 | 0.7183 | 6.23 |
| Baseline (DummyClassifier) | Median+Ind + Z \| OHE(Missing) | 0.5000 | 0.5000 | 0.0807 | 0.0000 | 0.0000 | 0.0000 | 0.9193 | 1.10 |

- **`DummyClassifier` exposes the Accuracy paradox:** Predicting majority class `0` everywhere scores `91.93%` Accuracy while catching `0%` of defaults (`ROC-AUC = 0.5000`, `PR-AUC = 0.0807`).
- **`HistGradientBoosting` leads across ranking and cost-weighted classification:** Outperforms Logistic Regression (`+0.0140` Val ROC-AUC) and Random Forest (`+0.0148` Val ROC-AUC, while halving the Train-Val gap `0.0417` vs `0.0841`).

### Hyperparameter Sensitivity (`outputs/tables/hyperparameter_tuning.csv`)

| Configuration | lr | max_leaf | max_depth | min_leaf | max_iter | Train AUC | Val AUC | PR-AUC | Gap | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Config 1: Over-regularized | 0.03 | 15 | 5 | 60 | 100 | 0.7536 | 0.7445 | 0.2265 | 0.0091 | 9.10 |
| Config 2: Default Depth Balanced | 0.10 | 31 | None | 20 | 100 | 0.7975 | 0.7601 | 0.2491 | 0.0374 | 10.19 |
| **Config 3: Balanced Optimal (Selected)** | **0.08** | **31** | **8** | **30** | **150** | **0.8027** | **0.7611** | **0.2495** | **0.0417** | **10.60** |
| Config 4: High Capacity / Overfit Risk | 0.18 | 63 | None | 15 | 180 | 0.8162 | 0.7575 | 0.2440 | 0.0586 | 8.81 |

### Supplementary Sensitivity Experiments (`scripts/run_experiments_extra.py`)
- **Split-ratio stability (`split_sensitivity.csv`):** `60/20/20` (`Val 0.7613` / `Test 0.7656`), `70/15/15` (`Val 0.7611` / `Test 0.7664`), and `80/10/10` (`Val 0.7644` / `Test 0.7686`) confirm stable generalization independent of split size.
- **Imbalance strategy (`imbalance_strategies.csv`):** Unweighted HGB at threshold `0.50` collapses to `1.85%` Recall (`F2=0.0230`). Either `class_weight='balanced'` (`th=0.50`, `Recall=66.62%`, `F2=0.4208`) or unweighted probability calibration with threshold tuning (`th=0.07`, `Val PR-AUC=0.2513`, `Recall=71.03%`, `F2=0.4231`) solves minority-class recall.

---

## 6. Threshold Optimization, Blind Test Evaluation & Error Forensics

Sweeping Validation thresholds from `0.10` to `0.90` (`outputs/tables/threshold_tuning_table.csv`):
- **Primary $F_2$ Optimum:** `0.50` (`F2 = 0.4208`, `Recall = 66.62%`, `Precision = 17.01%`).
- **Balanced $F_1$ Reference:** `0.68` (`F1 = 0.3101`, `Precision = 25.74%`, `Recall = 38.99%`).

Unsealing the independent **Blind Test Set (`46,127` rows)** with the Validation-selected `0.50` operating point (`outputs/tables/test_evaluation_summary.csv`):
- **Test ROC-AUC:** **`0.7664`** (`PR-AUC = 0.2510`) — consistent with Validation `0.7611`, confirming zero data leakage.
- **Test Screening (`th=0.50`):** **Recall = `68.15%`** (`2,538 / 3,724` defaults detected), **Precision = `17.62%`**, **`F1 = 0.2801`**, **`F2 = 0.4332`**, Accuracy = `71.71%`.

### Error Cohort Profile at Threshold `0.50` (`outputs/tables/error_analysis_cohort_profile.csv`)

| Cohort | Count | Share (%) | Mean Age | Income Mean / Median | Credit Mean / Median | Mean `EXT_2` / `EXT_3` | `EXT_3` Missing (%) | `EXT_1` Missing (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP** (Default Caught) | 2,538 | 5.50% | 38.80 | 159,126 / 135,000 | 522,544 / 467,462 | 0.345 / 0.312 | 23.68% | 60.84% |
| **TN** (Repaid Cleared) | 30,541 | 66.21% | 46.09 | 173,576 / 157,500 | 629,565 / 531,707 | 0.575 / 0.580 | 17.76% | 54.45% |
| **FP** (False Alarm) | 11,862 | 25.72% | 39.37 | 156,443 / 135,000 | 532,705 / 454,500 | 0.390 / 0.358 | 24.24% | 60.29% |
| **FN** (Missed Default) | 1,186 | 2.57% | 45.58 | 166,194 / 146,250 | 604,638 / 532,899 | 0.549 / 0.540 | 19.56% | 55.48% |

![Error Forensics](../outputs/figures/error_analysis_distributions.png)

- **False Positives (`11,862` rows):** Younger applicants (`39.37` yrs) with weaker or missing external bureau scores (`EXT_3` mean `0.358`, `24.24%` missing `EXT_3`) that still managed repayment — requiring officer document verification rather than automated rejection.
- **False Negatives (`1,186` rows):** Older applicants (`45.58` yrs) with clean application-time bureau history (`EXT_2` mean `0.549`, `EXT_3` mean `0.540`), whose post-application shocks or prior internal delinquencies cannot be seen from `application_train.csv` alone.

---

## 7. Limitations & Testable Improvements

1. **Single static table scope:** Only `application_train.csv` is modeled; behavioral tables (`bureau.csv`, `bureau_balance.csv`, `installments_payments.csv`) remain unjoined.
2. **Un-calibrated probabilities under `class_weight='balanced'`:** Flagged cohorts have `17.62%` Precision, restricting the model to underwriting triage.
3. **Next testable hypotheses:**
   - Join relational delinquency aggregations from `bureau.csv` and `installments_payments.csv` and verify delta in Test PR-AUC & FN rate.
   - Train unweighted HGB + isotonic/Platt probability calibration (`CalibratedClassifierCV`) to compare expected-loss cutoff calibration against `class_weight='balanced'`.
   - Monitor covariate shift via Population Stability Index (`PSI`) on `EXT_SOURCE_2`, `EXT_SOURCE_3`, and missingness rates across time.

---

## 8. Team Contribution (Group 9)

| Member | Primary Role | Core Responsibilities |
| :--- | :--- | :--- |
| **Nguyễn Thành Trung** | Lead Data Scientist / Architecture | Pipeline architecture, leak-free split & feature validation, HGB tuning & permutation analysis |
| **Nguyễn Anh Minh** | MLOps & Engineering | `ColumnTransformer` preprocessing, `MissingIndicator` handling, CLI & Pytest suite |
| **Đào Anh Quân** | Risk & Decision Analyst | Cost-aware $F_2$/$F_1$ threshold calibration and split/imbalance sensitivity runs |
| **Nguyễn Hoàng Anh** | Data & Error Forensics | Quality audit, train-only collinearity screening, and FP/FN cohort analysis |
| **Bùi Tùng Lâm** | Evaluation & Documentation | Blind Test verification, reproducible chart auditing, `README.md` & technical report |
