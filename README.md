# PPA.MP03_Group9 — Credit Default Risk ML Pipeline (Home Credit)

> **Course:** Machine Learning (`PPA.MP03`) — FPT Software Academy (`HN26_CPL_FU.AI_01`)  
> **Team:** Group 9 (`Nguyễn Thành Trung`, `Nguyễn Anh Minh`, `Đào Anh Quân`, `Nguyễn Hoàng Anh`, `Bùi Tùng Lâm`)  
> **Dataset:** [Home Credit Default Risk (`application_train.csv`)](https://www.kaggle.com/c/home-credit-default-risk) — `307,511` loan applications, `122` raw attributes (`8.07%` default rate)  
> **Reproducibility & Testing:** Leak-free `70/15/15` stratified split before fitting, `ColumnTransformer` pipeline, `10/10` unit & integration tests passing with zero warnings (`pytest -v -W error`)

---

## 1. Problem Framing & Design Principles

| Criterion | Specification |
| :--- | :--- |
| **Observation Unit** | Single loan application row (`SK_ID_CURR`). |
| **Decision Supported** | Pre-disbursement risk ranking and underwriting triage. |
| **Prediction Timing** | At loan application submission (`Application Time`), zero post-loan features. |
| **Target (`TARGET`)** | Binary `{0, 1}` — `1`: payment difficulty / default (**8.07%**, `24,825` rows); `0`: repaid on time (**91.93%**, `282,686` rows). |
| **Primary Metrics** | `ROC-AUC` & `PR-AUC` (full-range risk ranking), paired with `F2-Score` ($\beta=2$, weighting FN loss 4x over FP review) and `Recall`. |
| **Operating Policy** | **Human-in-the-Loop Decision Support:** Assists credit officers with risk tiering; never performs fully automated rejection without human review. |

---

## 2. Empirical Results Summary

### 2.1. Development Comparison (`70/15/15` Split — `215,257` Train / `46,127` Validation)

| Model | Preprocessing | Train ROC-AUC | Val ROC-AUC | Val PR-AUC | Val F2 | Val Recall | Val Precision | Val Accuracy | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Winner)** | Median+Ind + Z \| OHE(Missing) | 0.8027 | **0.7611** | **0.2495** | **0.4208** | 0.6662 | 0.1701 | 0.7107 | 11.80 |
| Logistic Regression | Median+Ind + Z + L2 \| OHE(Missing) | 0.7473 | 0.7471 | 0.2295 | 0.4083 | **0.6770** | 0.1578 | 0.6822 | 4.30 |
| Random Forest | Median+Ind + Z \| OHE(Missing) | 0.8304 | 0.7463 | 0.2299 | 0.4108 | 0.6380 | 0.1694 | 0.7183 | 6.23 |
| Baseline (DummyClassifier) | Median+Ind + Z \| OHE(Missing) | 0.5000 | 0.5000 | 0.0807 | 0.0000 | 0.0000 | 0.0000 | 0.9193 | 1.10 |

- **`DummyClassifier` demonstrates the imbalance trap:** `91.93%` Accuracy with `0%` default detection (`Recall = 0.0000`, `ROC-AUC = 0.5000`).
- **`HistGradientBoosting` balances discrimination and generalization:** Beats Logistic Regression and Random Forest on both `Val ROC-AUC` (`0.7611`) and `Val PR-AUC` (`0.2495`), while halving the Random Forest train-val overfitting gap (`0.0417` vs `0.0841`).
- **HGB 4-config sensitivity (`outputs/tables/hyperparameter_tuning.csv`):** Config 3 (`lr=0.08, max_leaf_nodes=31, max_depth=8, min_samples_leaf=30, max_iter=150`) achieves top Validation ROC-AUC (`0.7611`), outperforming both shallow regularization (`0.7445`) and deep overfitting (`0.7575`, gap `0.0586`).

### 2.2. Blind Test Evaluation (`46,127` Independent Applications)

- **Blind Test ROC-AUC:** **`0.7664`** | **Blind Test PR-AUC:** **`0.2510`** (consistent with Validation `0.7611`, confirming zero preprocessing leakage).
- **Cost-Aware Operating Cutoff ($F_2$ Optimum = `0.50`):** **Recall = `68.15%`** (`2,538 / 3,724` defaults captured), **Precision = `17.62%`**, **F1 = `0.2801`**, **F2 = `0.4332`**, Accuracy = `71.71%`.

| ROC & PR Validation Curves | Threshold Tuning ($F_2$ vs $F_1$) | Error Cohort Forensics (Test) |
| :---: | :---: | :---: |
| ![ROC Curves](outputs/figures/roc_curves.png) | ![Threshold Tuning](outputs/figures/threshold_tuning.png) | ![Error Forensics](outputs/figures/error_analysis_distributions.png) |

> Full methodology, collinearity diagnostics, split/imbalance sensitivity tables, and FP/FN cohort analysis are documented in [docs/REPORT.md](docs/REPORT.md).

---

## 3. Repository Structure

```text
PPA.MP03_Group9/
├── data/
│   ├── raw/.gitkeep                        # Place Kaggle application_train.csv here locally (gitignored >100 MB)
│   └── processed/.gitkeep
├── docs/
│   └── REPORT.md                           # Full 8-section ML technical report
├── notebooks/
│   └── ml_pipeline.ipynb                   # End-to-end DRY notebook (auto-switches to isolated DEMO_MODE on fresh clone)
├── outputs/
│   ├── figures/                            # 9 reproducible 300-DPI PNG charts (EDA, ROC, PR, CM, HGB Sweep, Threshold, Permutation, Test CM, Errors)
│   ├── models/.gitkeep                     # Trained best_pipeline.joblib saved locally (gitignored)
│   ├── tables/                             # 12 CSV outputs generated cleanly by main.py & extra experiments
│   └── pytest_results.txt                  # Sanitized pytest execution log (10/10 PASSED)
├── scripts/
│   └── run_experiments_extra.py            # Split-ratio sensitivity (60/20/20, 70/15/15, 80/10/10) & imbalance strategy study
├── src/
│   ├── __init__.py
│   ├── data_loader.py                      # Quality audit, zero-safe engineering, leakage & train-only collinearity checks, synthetic demo generator
│   ├── data_splitter.py                    # Stratified Train/Val/Test split (70/15/15) before fitting
│   ├── pipeline_builder.py                 # ColumnTransformer (Median+MissingIndicator+Z | Constant('Missing')+OHE) & shape/finite checks
│   ├── model_trainer.py                    # Baseline + 3 distinct ML families + 4-config HGB sensitivity sweep
│   ├── evaluator.py                        # Train/Val comparison, F2/F1 threshold tuning, single blind Test evaluation
│   ├── error_analyzer.py                   # TP/TN/FP/FN cohort stats (Mean, Median, EXT missing%) & Matplotlib boxplots
│   └── visualizer.py                       # EDA, ROC/PR, Val/Test Confusion Matrices, HGB Sweep, Threshold & Permutation Importance plots
├── tests/
│   └── test_pipeline.py                    # 10/10 unit & integration tests across all modules & CLI
├── .gitignore
├── LICENSE                                 # MIT License
├── main.py                                 # Master CLI runner (--data-path, --output-dir, --demo, --skip-tuning)
├── pytest.ini
└── requirements.txt
```

---

## 4. Quick Start & Reproduction

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Automated Test Suite (`10/10 PASSED`)
```bash
pytest -v -W error
```

### Step 3A: Immediate Fresh-Clone Smoke Run (No Kaggle CSV Needed)
Runs the complete end-to-end pipeline on a 1,500-row schema-compatible synthetic dataset and isolates outputs into `outputs/demo/` (without touching committed full-dataset results):
```bash
python main.py --demo
```

### Step 3B: Full Real-Dataset Reproduction (`307,511` Rows)
Download `application_train.csv` from Kaggle (`home-credit-default-risk`) into `data/raw/application_train.csv` (using Kaggle CLI or manual download):
```bash
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw/
# Unzip if downloaded as .zip, then run:
python main.py
python scripts/run_experiments_extra.py
```

### Step 4: Interactive Notebook
```bash
jupyter notebook notebooks/ml_pipeline.ipynb
```

---

## 5. Team Allocation (Group 9)

| Member | Role | Focus Areas |
| :--- | :--- | :--- |
| **Nguyễn Thành Trung** | Lead Data Scientist / Architecture | Pipeline design, leakage & collinearity controls, HGB tuning & permutation analysis |
| **Nguyễn Anh Minh** | MLOps & Engineering | `ColumnTransformer` + `MissingIndicator`, CLI `--demo`, Pytest suite & reproducibility |
| **Đào Anh Quân** | Risk & Decision Analyst | Cost-aware $F_2$/$F_1$ thresholding and split/imbalance sensitivity studies |
| **Nguyễn Hoàng Anh** | Data & Error Forensics | Quality audit, financial ratios & zero-safe guards, FP/FN cohort investigation |
| **Bùi Tùng Lâm** | Evaluation & Documentation | Blind Test verification, 300-DPI chart validation, `README.md` & `docs/REPORT.md` |

---

## 6. Data Attribution & License

- **Dataset Source:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle competition dataset; excluded from Git tracking via `.gitignore` due to GitHub's 100 MB file limit).
- **Code License:** Released under the [MIT License](LICENSE).
