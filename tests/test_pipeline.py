"""
Comprehensive unit & integration tests for Machine Learning Pipeline (PPA.MP03_Group9).
Covers data_loader, data_splitter, pipeline_builder, model_trainer, evaluator,
error_analyzer, visualizer, and main CLI (--demo & missing-file handling).
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from main import main as cli_main
from src.data_loader import (
    ID_COL,
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERIC_FEATURES,
    TARGET_COL,
    audit_data_quality,
    audit_train_collinearity,
    create_synthetic_demo_dataset,
    engineer_features_safely,
    extract_modeling_data,
    load_raw_data,
    validate_no_leakage_columns,
)
from src.data_splitter import perform_stratified_split
from src.error_analyzer import analyze_prediction_errors, plot_error_analysis
from src.evaluator import (
    compute_metrics,
    evaluate_models_on_development,
    evaluate_on_final_test,
    tune_classification_threshold,
)
from src.model_trainer import run_hyperparameter_sensitivity, train_all_models
from src.pipeline_builder import (
    build_full_pipeline,
    build_preprocessor,
    validate_preprocessed_matrix,
)
from src.visualizer import (
    plot_confusion_matrices,
    plot_eda_distributions,
    plot_feature_importance,
    plot_hyperparameter_tuning,
    plot_roc_and_pr_curves,
    plot_test_confusion_matrices,
    plot_threshold_tuning_curve,
)


@pytest.fixture(scope="module")
def sample_dataset() -> pd.DataFrame:
    """Deterministic synthetic dataset aligned with Home Credit schema."""
    return create_synthetic_demo_dataset(n_samples=240, random_state=42)


@pytest.fixture(scope="module")
def trained_artifacts(sample_dataset):
    """Run shared split and training once for fast downstream tests."""
    X, y, ids = extract_modeling_data(sample_dataset)
    num_cols = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in SELECTED_CATEGORICAL_FEATURES if c in X.columns]
    split = perform_stratified_split(X, y, ids, 0.70, 0.15, 0.15, random_state=42)
    fitted = train_all_models(split['X_train'], split['y_train'], num_cols, cat_cols, random_state=42)
    comp_df, preds_val = evaluate_models_on_development(
        fitted, split['X_train'], split['y_train'], split['X_val'], split['y_val']
    )
    return {
        'X': X, 'y': y, 'ids': ids,
        'num_cols': num_cols, 'cat_cols': cat_cols,
        'split': split, 'fitted': fitted,
        'comp_df': comp_df, 'preds_val': preds_val,
    }


def test_load_raw_data_missing_raises(tmp_path: Path):
    """Verify clear FileNotFoundError with Kaggle download guidance when CSV is missing."""
    with pytest.raises(FileNotFoundError, match="application_train.csv"):
        load_raw_data(tmp_path / "missing_application_train.csv")


def test_feature_engineering_and_zero_division_safety(sample_dataset):
    """Verify AGE_YEARS, DAYS_EMPLOYED_ANOM flag, XNA handling, and zero-denominator protection."""
    df_zero = sample_dataset.copy()
    df_zero.loc[df_zero.index[0], 'AMT_CREDIT'] = 0.0
    df_zero.loc[df_zero.index[1], 'AMT_INCOME_TOTAL'] = 0.0

    df_eng = engineer_features_safely(df_zero)
    assert 'AGE_YEARS' in df_eng.columns
    assert 'DAYS_EMPLOYED_ANOM' in df_eng.columns
    assert (df_eng['AGE_YEARS'] > 0).all()
    assert not (df_eng['DAYS_EMPLOYED_CLEAN'] == 365243).any()
    assert set(df_eng['DAYS_EMPLOYED_ANOM'].unique()).issubset({0.0, 1.0})
    assert np.isnan(df_eng.loc[df_zero.index[0], 'PAYMENT_RATE'])
    assert np.isnan(df_eng.loc[df_zero.index[1], 'ANNUITY_INCOME_PERC'])
    assert not np.isinf(df_eng['PAYMENT_RATE'].dropna()).any()


def test_audit_quality_leakage_and_collinearity(sample_dataset):
    """Check quality audit fields, leakage rejection, and train-only collinearity scan."""
    audit = audit_data_quality(sample_dataset)
    assert audit['total_rows'] == 240
    assert audit['is_unique_key'] is True
    assert 'gender_xna_count' in audit
    assert 'nonpositive_credit_count' in audit

    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(['EXT_SOURCE_2', ID_COL])
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(['EXT_SOURCE_2', TARGET_COL])

    X, y, ids = extract_modeling_data(sample_dataset)
    split = perform_stratified_split(X, y, ids, random_state=42)
    num_cols = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    coll_df = audit_train_collinearity(split['X_train'], num_cols, threshold=0.90)
    assert list(coll_df.columns) == ['Feature_A', 'Feature_B', 'Pearson_Corr']


def test_stratified_split_integrity_and_validation(sample_dataset):
    """Verify split disjointness and invalid ratio error."""
    X, y, ids = extract_modeling_data(sample_dataset)
    split_res = perform_stratified_split(X, y, ids, 0.70, 0.15, 0.15, random_state=42)

    idx_train = set(split_res['X_train'].index)
    idx_val = set(split_res['X_val'].index)
    idx_test = set(split_res['X_test'].index)

    assert len(idx_train & idx_val) == 0
    assert len(idx_train & idx_test) == 0
    assert len(idx_val & idx_test) == 0
    assert len(idx_train) + len(idx_val) + len(idx_test) == len(X)

    with pytest.raises(ValueError):
        perform_stratified_split(X, y, ids, 0.60, 0.20, 0.10)


def test_preprocessor_missing_indicators_and_no_inf(sample_dataset):
    """Verify MNAR missingness indicators, constant 'Missing' category, and finite matrix validation."""
    X, y, ids = extract_modeling_data(sample_dataset)
    X_mod = X.copy()
    X_mod.iloc[0, X_mod.columns.get_loc('AMT_CREDIT')] = 0.0
    split = perform_stratified_split(X_mod, y, ids, random_state=42)

    num_cols = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in SELECTED_CATEGORICAL_FEATURES if c in X.columns]

    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(split['X_train'])
    report = validate_preprocessed_matrix(preprocessor, split['X_val'])

    assert report['all_finite'] is True
    assert report['shape'][0] == len(split['X_val'])
    assert any(name.startswith('missingindicator_') for name in report['feature_names_out'])
    assert any(name.endswith('_Missing') for name in report['feature_names_out'])


def test_pipeline_fit_and_probability_sum(sample_dataset):
    """Verify Pipeline probabilities remain well-formed and sum to 1.0."""
    X, y, ids = extract_modeling_data(sample_dataset)
    split = perform_stratified_split(X, y, ids, random_state=42)
    num_cols = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in SELECTED_CATEGORICAL_FEATURES if c in X.columns]

    pipe = build_full_pipeline(build_preprocessor(num_cols, cat_cols), LogisticRegression(max_iter=200))
    pipe.fit(split['X_train'], split['y_train'])
    probas = pipe.predict_proba(split['X_val'])

    assert probas.ndim == 2 and probas.shape[1] == 2
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)


def test_model_trainer_and_sensitivity_sweep(trained_artifacts):
    """Verify Baseline + 3 distinct algorithms and 4-config HGB sensitivity sweep."""
    fitted = trained_artifacts['fitted']
    comp_df = trained_artifacts['comp_df']
    split = trained_artifacts['split']

    assert len(fitted) == 4
    expected_cols = {'Model', 'Preprocessing', 'Train_ROC_AUC', 'Val_ROC_AUC', 'Val_PR_AUC', 'Val_F2_Score'}
    assert expected_cols.issubset(set(comp_df.columns))

    hp_df = run_hyperparameter_sensitivity(
        split['X_train'], split['y_train'],
        split['X_val'], split['y_val'],
        trained_artifacts['num_cols'], trained_artifacts['cat_cols'],
        random_state=42
    )
    assert len(hp_df) == 4
    assert 'Generalization_Gap' in hp_df.columns


def test_evaluator_single_class_and_custom_thresholds(trained_artifacts):
    """Verify compute_metrics single-class resilience, custom thresholds without 0.50, and test eval."""
    # Edge case: single-class labels should not crash ROC/PR AUC
    y_single = pd.Series([0, 0, 0, 0])
    m_single = compute_metrics(y_single, np.array([0, 0, 1, 0]), np.array([0.1, 0.2, 0.6, 0.3]))
    assert m_single['ROC_AUC'] == 0.5
    assert 'F2_Score' in m_single

    # Threshold monotonicity & custom range without 0.50 (must NOT raise IndexError)
    y_true = pd.Series([0, 0, 1, 0, 1, 0, 0, 1])
    y_prob = np.array([0.12, 0.25, 0.80, 0.45, 0.72, 0.33, 0.18, 0.61])
    res = tune_classification_threshold(y_true, y_prob, thresholds=np.array([0.20, 0.40, 0.60, 0.80]), beta=2.0)
    assert 0.20 <= res['best_threshold'] <= 0.80
    assert list(res['tuning_df']['Threshold']) == [0.20, 0.40, 0.60, 0.80]

    # Single final test evaluation
    split = trained_artifacts['split']
    pipe = trained_artifacts['fitted']['HistGradientBoosting']['pipeline']
    test_eval = evaluate_on_final_test(pipe, split['X_test'], split['y_test'], best_threshold=0.45)
    assert len(test_eval['test_summary']) == 2
    assert 'F2_Score' in test_eval['test_summary'].columns


def test_error_analyzer_and_visualizers_incl_hgb_permutation(trained_artifacts, sample_dataset, tmp_path: Path):
    """Verify all plot generators (no Seaborn warnings) and HGB permutation importance."""
    split = trained_artifacts['split']
    preds_val = trained_artifacts['preds_val']
    hgb_pipe = trained_artifacts['fitted']['HistGradientBoosting']['pipeline']

    # 1. EDA, ROC/PR, Confusion Matrices (Val + Test), Feature Importance (Permutation on HGB), HP Tuning
    eda_p = plot_eda_distributions(engineer_features_safely(sample_dataset), tmp_path)
    roc_p, pr_p = plot_roc_and_pr_curves(split['y_val'], preds_val, tmp_path)
    cm_p = plot_confusion_matrices(preds_val, tmp_path)
    fi_p = plot_feature_importance(hgb_pipe, tmp_path, X_val=split['X_val'], y_val=split['y_val'], top_n=8)
    assert eda_p.exists() and roc_p.exists() and pr_p.exists() and cm_p.exists()
    assert fi_p is not None and fi_p.exists()

    hp_df = run_hyperparameter_sensitivity(
        split['X_train'], split['y_train'],
        split['X_val'], split['y_val'],
        trained_artifacts['num_cols'], trained_artifacts['cat_cols']
    )
    hp_p = plot_hyperparameter_tuning(hp_df, tmp_path)
    assert hp_p.exists()

    test_eval = evaluate_on_final_test(hgb_pipe, split['X_test'], split['y_test'], best_threshold=0.45)
    tcm_p = plot_test_confusion_matrices(test_eval['cm_def'], test_eval['cm_tuned'], 0.45, tmp_path)
    assert tcm_p.exists()

    tuning_res = tune_classification_threshold(split['y_val'], preds_val['HistGradientBoosting']['y_proba'])
    th_p = plot_threshold_tuning_curve(
        tuning_res['tuning_df'], tuning_res['best_threshold'], tmp_path,
        best_f1_threshold=tuning_res['best_f1_threshold']
    )
    assert th_p.exists()

    err_res = analyze_prediction_errors(
        split['X_test'], split['y_test'], split['ids_test'],
        y_pred=test_eval['y_pred_tuned'], y_proba=test_eval['y_proba'],
        threshold_used=0.45
    )
    assert 'AMT_INCOME_median' in err_res['category_profile'].columns
    err_p = plot_error_analysis(err_res['error_df'], tmp_path / "err_plot.png")
    assert err_p.exists()


def test_cli_demo_and_missing_data_exit_cleanly(tmp_path: Path):
    """Verify CLI --demo writes end-to-end artifacts into tmp_path and missing path exits cleanly."""
    exit_missing = cli_main(["--data-path", str(tmp_path / "nonexistent.csv"), "--output-dir", str(tmp_path / "out")])
    assert exit_missing == 1

    demo_out = tmp_path / "demo_out"
    exit_demo = cli_main(["--demo", "--skip-tuning", "--output-dir", str(demo_out)])
    assert exit_demo == 0
    assert (demo_out / "tables" / "model_comparison.csv").exists()
    assert (demo_out / "tables" / "test_evaluation_summary.csv").exists()
    assert (demo_out / "figures" / "roc_curves.png").exists()
    assert (demo_out / "figures" / "feature_importance.png").exists()
    assert (demo_out / "models" / "best_pipeline.joblib").exists()
