"""
Master Pipeline Runner for Machine Learning Mini-Project (PPA.MP03)
Course: Machine Learning / Python Programming for AI
Group: Group 9
Project: Credit Default Risk Prediction Pipeline
Dataset: Home Credit Default Risk (application_train.csv)
"""

import argparse
import sys
from pathlib import Path

# Ensure UTF-8 stdout/stderr on Windows without failing on redirected streams
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "raw" / "application_train.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

from src.data_loader import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERIC_FEATURES,
    audit_data_quality,
    audit_train_collinearity,
    create_synthetic_demo_dataset,
    engineer_features_safely,
    extract_modeling_data,
    load_raw_data,
)
from src.data_splitter import perform_stratified_split
from src.error_analyzer import analyze_prediction_errors, plot_error_analysis
from src.evaluator import (
    evaluate_models_on_development,
    evaluate_on_final_test,
    tune_classification_threshold,
)
from src.model_trainer import run_hyperparameter_sensitivity, train_all_models
from src.pipeline_builder import validate_preprocessed_matrix
from src.visualizer import (
    plot_confusion_matrices,
    plot_eda_distributions,
    plot_feature_importance,
    plot_hyperparameter_tuning,
    plot_roc_and_pr_curves,
    plot_test_confusion_matrices,
    plot_threshold_tuning_curve,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PPA.MP03_Group9 — End-to-End Credit Default Risk ML Pipeline"
    )
    parser.add_argument(
        "--data-path", type=Path, default=DEFAULT_DATA_PATH,
        help="Path to raw application_train.csv (default: data/raw/application_train.csv)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (defaults to outputs/, or outputs/demo/ when --demo is set)"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run end-to-end pipeline on a synthetic Home-Credit-compatible sample dataset (outputs to outputs/demo/)"
    )
    parser.add_argument(
        "--skip-tuning", action="store_true",
        help="Skip 4-config HGB sensitivity sweep for faster smoke runs"
    )
    return parser.parse_args(argv)


def run_ml_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    demo: bool = False,
    skip_tuning: bool = False
) -> None:
    fig_dir = output_dir / "figures"
    tab_dir = output_dir / "tables"
    mod_dir = output_dir / "models"
    for d in (fig_dir, tab_dir, mod_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  PPA.MP03_Group9 - MACHINE LEARNING PIPELINE: CREDIT DEFAULT RISK PREDICTION  ")
    print("=" * 80)

    # 1. Ingestion & Quality Audit
    print("\n--- STAGE 1: DATA INGESTION & QUALITY AUDIT ---")
    if demo:
        print("[MODE] Running in synthetic DEMO mode (1,500 stratified-signal samples).")
        df_raw = create_synthetic_demo_dataset(n_samples=1500, random_state=42)
    else:
        df_raw = load_raw_data(data_path)

    audit_res = audit_data_quality(df_raw)
    print(f"  * Rows: {audit_res['total_rows']:,} | Columns: {audit_res['total_cols']}")
    print(f"  * Unique SK_ID_CURR: {audit_res['is_unique_key']} | Exact duplicates: {audit_res['exact_duplicates']}")
    print(f"  * Default Rate (TARGET=1): {audit_res['pos_rate']:.2f}% (Imbalance {audit_res['imbalance_ratio']:.1f} : 1)")
    print(
        f"  * Anomalies: DAYS_EMPLOYED==365243 -> {audit_res['anomaly_365243_count']:,} | "
        f"CODE_GENDER=='XNA' -> {audit_res['gender_xna_count']:,}"
    )

    data_dict = pd.DataFrame({
        'Feature': df_raw.columns,
        'Dtype': df_raw.dtypes.astype(str),
        'Null_Count': df_raw.isnull().sum().values,
        'Null_Percentage_%': np.round((df_raw.isnull().sum().values / len(df_raw)) * 100, 2)
    })
    data_dict.to_csv(tab_dir / "data_dictionary.csv", index=False, encoding='utf-8-sig')

    # Generate EDA Chart cleanly from row-wise engineered values
    df_eng = engineer_features_safely(df_raw)
    plot_eda_distributions(df_eng, fig_dir)

    # 2. Leak-free Feature Extraction
    print("\n--- STAGE 2: FEATURE MATRIX EXTRACTION & LEAKAGE CONTROL ---")
    X, y, ids = extract_modeling_data(df_raw)
    num_feats = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    cat_feats = [c for c in SELECTED_CATEGORICAL_FEATURES if c in X.columns]

    # 3. Stratified Split BEFORE any data-dependent fitting
    print("\n--- STAGE 3: STRATIFIED SPLIT (70 / 15 / 15) ---")
    split_data = perform_stratified_split(X, y, ids, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42)
    split_data['summary_table'].to_csv(tab_dir / "data_split_summary.csv", index=False, encoding='utf-8-sig')

    X_train, y_train = split_data['X_train'], split_data['y_train']
    X_val, y_val = split_data['X_val'], split_data['y_val']
    X_test, y_test, ids_test = split_data['X_test'], split_data['y_test'], split_data['ids_test']

    collinearity_df = audit_train_collinearity(X_train, num_feats, threshold=0.90)
    collinearity_df.to_csv(tab_dir / "collinearity_audit_train.csv", index=False, encoding='utf-8-sig')
    print(f"  * Train-only high collinearity pairs (|r| >= 0.90): {len(collinearity_df)}")

    # 4. Candidate Training & Hyperparameter Sensitivity
    print("\n--- STAGE 4: MODEL TRAINING (BASELINE + 3 ML FAMILIES) ---")
    fitted_models = train_all_models(X_train, y_train, num_feats, cat_feats, random_state=42)

    if not skip_tuning:
        hp_df = run_hyperparameter_sensitivity(X_train, y_train, X_val, y_val, num_feats, cat_feats, random_state=42)
        hp_df.to_csv(tab_dir / "hyperparameter_tuning.csv", index=False, encoding='utf-8-sig')
        plot_hyperparameter_tuning(hp_df, fig_dir)

    # 5. Development Evaluation (Train + Val)
    print("\n--- STAGE 5: DEVELOPMENT EVALUATION & MODEL SELECTION ---")
    comparison_df, predictions_val = evaluate_models_on_development(fitted_models, X_train, y_train, X_val, y_val)
    comparison_df.to_csv(tab_dir / "model_comparison.csv", index=False, encoding='utf-8-sig')
    print(f"\n[MODEL COMPARISON]\n{comparison_df.to_string(index=False)}")

    plot_roc_and_pr_curves(y_val, predictions_val, fig_dir)
    plot_confusion_matrices(predictions_val, fig_dir)

    # 6. Select Winner, Verify Preprocessor & Tune Cost-Aware Threshold (F2)
    print("\n--- STAGE 6: COST-AWARE THRESHOLD TUNING (F2 FOR CREDIT RISK) ---")
    best_model_name = str(comparison_df.iloc[0]['Model'])
    best_pipeline = fitted_models[best_model_name]['pipeline']
    prep_check = validate_preprocessed_matrix(best_pipeline.named_steps['preprocessor'], X_val.iloc[:min(500, len(X_val))])
    print(f"  * Winning model: {best_model_name} | Output features: {prep_check['n_output_features']} | All finite: {prep_check['all_finite']}")

    best_val_proba = predictions_val[best_model_name]['y_proba']
    tuning_res = tune_classification_threshold(y_val, best_val_proba, beta=2.0)
    tuning_res['tuning_df'].to_csv(tab_dir / "threshold_tuning_table.csv", index=False, encoding='utf-8-sig')
    plot_threshold_tuning_curve(
        tuning_res['tuning_df'],
        tuning_res['best_threshold'],
        fig_dir,
        best_f1_threshold=tuning_res['best_f1_threshold'],
    )

    plot_feature_importance(best_pipeline, fig_dir, X_val=X_val, y_val=y_val)
    joblib.dump(best_pipeline, mod_dir / "best_pipeline.joblib")

    # 7. Final Single Blind Test Evaluation
    print("\n--- STAGE 7: FINAL BLIND TEST EVALUATION ---")
    test_eval = evaluate_on_final_test(best_pipeline, X_test, y_test, best_threshold=tuning_res['best_threshold'])
    test_eval['test_summary'].to_csv(tab_dir / "test_evaluation_summary.csv", index=False, encoding='utf-8-sig')
    plot_test_confusion_matrices(test_eval['cm_def'], test_eval['cm_tuned'], tuning_res['best_threshold'], fig_dir)

    # 8. Error Forensics on Unseen Test Set
    print("\n--- STAGE 8: ERROR FORENSICS (FP & FN ON ORIGINAL FEATURES) ---")
    error_res = analyze_prediction_errors(
        X_test, y_test, ids_test,
        y_pred=test_eval['y_pred_tuned'],
        y_proba=test_eval['y_proba'],
        threshold_used=tuning_res['best_threshold']
    )
    error_res['category_profile'].to_csv(tab_dir / "error_analysis_cohort_profile.csv", encoding='utf-8-sig')
    error_res['sample_fp'].to_csv(tab_dir / "error_samples_false_positive.csv", index=False, encoding='utf-8-sig')
    error_res['sample_fn'].to_csv(tab_dir / "error_samples_false_negative.csv", index=False, encoding='utf-8-sig')
    plot_error_analysis(error_res['error_df'], fig_dir / "error_analysis_distributions.png")

    try:
        rel_out = output_dir.relative_to(BASE_DIR).as_posix()
    except ValueError:
        rel_out = output_dir.name
    print("\nPipeline completed successfully! Artifacts written to:", rel_out)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = (BASE_DIR / "outputs" / "demo") if args.demo else DEFAULT_OUTPUT_DIR
    try:
        run_ml_pipeline(
            data_path=args.data_path,
            output_dir=out_dir,
            demo=args.demo,
            skip_tuning=args.skip_tuning,
        )
        return 0
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
