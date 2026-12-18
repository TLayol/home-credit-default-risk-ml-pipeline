"""
Extra Sensitivity Experiments (Reproducible Supplement):
1. Data split ratio sensitivity (60/20/20 vs 70/15/15 vs 80/10/10).
2. Class imbalance handling strategies (Unweighted vs Balanced Weight vs Cost-Aware Thresholding).
"""

import argparse
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERIC_FEATURES,
    create_synthetic_demo_dataset,
    extract_modeling_data,
    load_raw_data,
)
from src.data_splitter import perform_stratified_split
from src.model_trainer import BEST_HGB_PARAMS
from src.pipeline_builder import build_full_pipeline, build_preprocessor


def run_split_sensitivity(X, y, ids, num_cols, cat_cols, random_state: int = 42) -> pd.DataFrame:
    """Compare HistGradientBoosting generalization across 60/20/20, 70/15/15, and 80/10/10 splits."""
    ratios = [(0.60, 0.20, 0.20), (0.70, 0.15, 0.15), (0.80, 0.10, 0.10)]
    rows = []
    for tr, va, te in ratios:
        split = perform_stratified_split(X, y, ids, train_size=tr, val_size=va, test_size=te, random_state=random_state)
        clf = HistGradientBoostingClassifier(**BEST_HGB_PARAMS, random_state=random_state)
        pipe = build_full_pipeline(build_preprocessor(num_cols, cat_cols), clf)
        pipe.fit(split['X_train'], split['y_train'])

        tr_p = pipe.predict_proba(split['X_train'])[:, 1]
        va_p = pipe.predict_proba(split['X_val'])[:, 1]
        te_p = pipe.predict_proba(split['X_test'])[:, 1]

        tr_auc = float(roc_auc_score(split['y_train'], tr_p))
        va_auc = float(roc_auc_score(split['y_val'], va_p))
        te_auc = float(roc_auc_score(split['y_test'], te_p))

        rows.append({
            'Split_Ratio': f"{int(tr * 100)}/{int(va * 100)}/{int(te * 100)}",
            'Train_Samples': len(split['X_train']),
            'Val_Samples': len(split['X_val']),
            'Test_Samples': len(split['X_test']),
            'Train_ROC_AUC': round(tr_auc, 4),
            'Val_ROC_AUC': round(va_auc, 4),
            'Test_ROC_AUC': round(te_auc, 4),
            'Val_PR_AUC': round(float(average_precision_score(split['y_val'], va_p)), 4),
            'Gap_Train_Val': round(tr_auc - va_auc, 4),
        })
    return pd.DataFrame(rows)


def run_imbalance_comparison(X_train, y_train, X_val, y_val, num_cols, cat_cols, random_state: int = 42) -> pd.DataFrame:
    """Compare Unweighted, class_weight='balanced', Recall-matched, and F2-optimal thresholding."""
    base_params = {k: v for k, v in BEST_HGB_PARAMS.items() if k != 'class_weight'}

    p_unweighted = build_full_pipeline(
        build_preprocessor(num_cols, cat_cols),
        HistGradientBoostingClassifier(**base_params, class_weight=None, random_state=random_state),
    )
    p_unweighted.fit(X_train, y_train)
    prob_unw = p_unweighted.predict_proba(X_val)[:, 1]
    pred_unw_def = (prob_unw >= 0.50).astype(int)

    p_balanced = build_full_pipeline(
        build_preprocessor(num_cols, cat_cols),
        HistGradientBoostingClassifier(**base_params, class_weight='balanced', random_state=random_state),
    )
    p_balanced.fit(X_train, y_train)
    prob_bal = p_balanced.predict_proba(X_val)[:, 1]
    pred_bal_def = (prob_bal >= 0.50).astype(int)
    balanced_recall = recall_score(y_val, pred_bal_def, zero_division=0)

    ths = np.round(np.linspace(0.05, 0.50, 91), 3)
    best_th_rec = float(min(ths, key=lambda t: abs(recall_score(y_val, (prob_unw >= t).astype(int), zero_division=0) - balanced_recall)))
    best_th_f2 = float(max(ths, key=lambda t: fbeta_score(y_val, (prob_unw >= t).astype(int), beta=2.0, zero_division=0)))

    pred_unw_rec = (prob_unw >= best_th_rec).astype(int)
    pred_unw_f2 = (prob_unw >= best_th_f2).astype(int)

    strategies = [
        ('1. Unweighted (th=0.50)', y_val, pred_unw_def, prob_unw),
        ('2. class_weight="balanced" (th=0.50)', y_val, pred_bal_def, prob_bal),
        (f'3. Unweighted + Recall-Matched (th={best_th_rec:.2f})', y_val, pred_unw_rec, prob_unw),
        (f'4. Unweighted + Optimal F2 (th={best_th_f2:.2f})', y_val, pred_unw_f2, prob_unw),
    ]

    rows = []
    for name, yt, yp, prob in strategies:
        rows.append({
            'Strategy': name,
            'Val_ROC_AUC': round(float(roc_auc_score(yt, prob)), 4),
            'Val_PR_AUC': round(float(average_precision_score(yt, prob)), 4),
            'Val_Recall': round(float(recall_score(yt, yp, zero_division=0)), 4),
            'Val_Precision': round(float(precision_score(yt, yp, zero_division=0)), 4),
            'Val_F1': round(float(f1_score(yt, yp, zero_division=0)), 4),
            'Val_F2': round(float(fbeta_score(yt, yp, beta=2.0, zero_division=0)), 4),
            'Val_Accuracy': round(float(accuracy_score(yt, yp)), 4),
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run extra split-sensitivity and imbalance experiments")
    parser.add_argument("--data-path", type=Path, default=BASE_DIR / "data" / "raw" / "application_train.csv")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Run on synthetic demo data (outputs to outputs/demo/tables/)")
    args = parser.parse_args(argv)

    tab_dir = (args.output_dir or (BASE_DIR / "outputs" / ("demo" if args.demo else ""))) / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    try:
        df = create_synthetic_demo_dataset(1500, 42) if args.demo else load_raw_data(args.data_path)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    X, y, ids = extract_modeling_data(df)
    num_cols = [c for c in SELECTED_NUMERIC_FEATURES if c in X.columns]
    cat_cols = [c for c in SELECTED_CATEGORICAL_FEATURES if c in X.columns]

    print("\n=== EXPERIMENT 1: DATA SPLIT RATIO SENSITIVITY ===")
    split_df = run_split_sensitivity(X, y, ids, num_cols, cat_cols)
    split_df.to_csv(tab_dir / "split_sensitivity.csv", index=False, encoding='utf-8-sig')
    print(split_df.to_string(index=False))

    split_70 = perform_stratified_split(X, y, ids, 0.70, 0.15, 0.15, random_state=42)
    print("\n=== EXPERIMENT 2: CLASS IMBALANCE STRATEGIES (70/15/15 VALIDATION) ===")
    imb_df = run_imbalance_comparison(
        split_70['X_train'], split_70['y_train'],
        split_70['X_val'], split_70['y_val'],
        num_cols, cat_cols,
    )
    imb_df.to_csv(tab_dir / "imbalance_strategies.csv", index=False, encoding='utf-8-sig')
    print(imb_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
