"""
Module: evaluator.py
Description: Model evaluation, Train/Val comparison, cost-aware threshold tuning (F2 & F1),
and single-use blind Test evaluation.
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.6 (Primary metrics, Train/Val comparison, Threshold tuning, Test evaluation).
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Calculate classification metrics including F2-Score (FN-weighted) and ROC/PR AUC."""
    metrics: Dict[str, float] = {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'Recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'F1_Score': float(f1_score(y_true, y_pred, zero_division=0)),
        'F2_Score': float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
    }
    prevalence = float(np.mean(y_true)) if len(y_true) > 0 else 0.0
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            metrics['ROC_AUC'] = float(roc_auc_score(y_true, y_proba))
            metrics['PR_AUC'] = float(average_precision_score(y_true, y_proba))
        except ValueError:
            metrics['ROC_AUC'] = 0.5
            metrics['PR_AUC'] = prevalence
    else:
        metrics['ROC_AUC'] = 0.5
        metrics['PR_AUC'] = prevalence

    return {k: round(v, 4) for k, v in metrics.items()}


def evaluate_models_on_development(
    fitted_pipelines: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compare all candidate models on BOTH Train and Validation sets (Spec Section 4.6)
    before ever touching the blind Test set.
    """
    results = []
    predictions_val: Dict[str, Any] = {}

    print("\n[EVALUATOR] Evaluating candidate models on Train and Validation sets:")
    for name, item in fitted_pipelines.items():
        pipeline = item['pipeline']
        train_time = item['train_time_sec']
        prep_note = item.get('preprocessing', 'ColumnTransformer')

        has_proba = hasattr(pipeline, "predict_proba")
        y_train_pred = pipeline.predict(X_train)
        y_train_proba = pipeline.predict_proba(X_train)[:, 1] if has_proba else None
        train_m = compute_metrics(y_train, y_train_pred, y_train_proba)

        y_val_pred = pipeline.predict(X_val)
        y_val_proba = pipeline.predict_proba(X_val)[:, 1] if has_proba else None
        val_m = compute_metrics(y_val, y_val_pred, y_val_proba)

        predictions_val[name] = {
            'y_pred': y_val_pred,
            'y_proba': y_val_proba,
            'conf_matrix': confusion_matrix(y_val, y_val_pred)
        }

        results.append({
            'Model': name,
            'Preprocessing': prep_note,
            'Train_ROC_AUC': train_m['ROC_AUC'],
            'Train_PR_AUC': train_m['PR_AUC'],
            'Train_Recall': train_m['Recall'],
            'Train_F1_Score': train_m['F1_Score'],
            'Val_ROC_AUC': val_m['ROC_AUC'],
            'Val_PR_AUC': val_m['PR_AUC'],
            'Val_F2_Score': val_m['F2_Score'],
            'Val_F1_Score': val_m['F1_Score'],
            'Val_Precision': val_m['Precision'],
            'Val_Recall': val_m['Recall'],
            'Val_Accuracy': val_m['Accuracy'],
            'Train_Time_s': train_time
        })

        print(
            f"  * {name:28s} | Val ROC-AUC: {val_m['ROC_AUC']:.4f} | "
            f"Val PR-AUC: {val_m['PR_AUC']:.4f} | Val Recall: {val_m['Recall']:.4f} | "
            f"Val F2: {val_m['F2_Score']:.4f}"
        )

    comparison_df = pd.DataFrame(results).sort_values(by='Val_ROC_AUC', ascending=False).reset_index(drop=True)
    return comparison_df, predictions_val


def tune_classification_threshold(
    y_true: pd.Series,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    beta: float = 2.0
) -> Dict[str, Any]:
    """
    Sweep probability thresholds on Validation set.
    Primary operating threshold maximizes F-beta (default beta=2.0 -> FN >> FP for default risk);
    also reports balanced F1-optimal threshold for reference.
    """
    if thresholds is None:
        thresh_grid = np.round(np.arange(0.10, 0.91, 0.02), 2)
    else:
        thresh_grid = np.round(np.asarray(thresholds, dtype=float), 4)

    if len(thresh_grid) == 0:
        raise ValueError("thresholds array must not be empty.")

    tuning_records = []
    best_fbeta = -1.0
    best_fbeta_thresh = float(thresh_grid[0])
    best_f1 = -1.0
    best_f1_thresh = float(thresh_grid[0])
    best_metrics = None

    beta_sq = beta ** 2
    for th in thresh_grid:
        preds = (y_proba >= th).astype(int)
        p = float(precision_score(y_true, preds, zero_division=0))
        r = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        denom = beta_sq * p + r
        fbeta = float((1.0 + beta_sq) * p * r / denom) if denom > 0 else 0.0
        acc = float(accuracy_score(y_true, preds))

        record = {
            'Threshold': round(float(th), 4),
            'Precision': round(p, 4),
            'Recall': round(r, 4),
            'F1_Score': round(f1, 4),
            'F2_Score': round(fbeta, 4),
            'Accuracy': round(acc, 4),
        }
        tuning_records.append(record)

        if fbeta > best_fbeta:
            best_fbeta = fbeta
            best_fbeta_thresh = float(th)
            best_metrics = record
        if f1 > best_f1:
            best_f1 = f1
            best_f1_thresh = float(th)

    tuning_df = pd.DataFrame(tuning_records)
    print(f"\n[EVALUATOR] Validation threshold sweep ({float(thresh_grid.min()):.2f}..{float(thresh_grid.max()):.2f}):")
    if 0.50 in tuning_df['Threshold'].values:
        row_def = tuning_df.loc[tuning_df['Threshold'] == 0.50].iloc[0]
        print(
            f"  * Default threshold 0.50 -> F2={row_def['F2_Score']:.4f} | "
            f"F1={row_def['F1_Score']:.4f} | Recall={row_def['Recall']:.4f}"
        )
    print(
        f"  * Cost-aware F{beta:.0f} optimum {best_fbeta_thresh:.2f} -> F2={best_fbeta:.4f} | "
        f"Recall={best_metrics['Recall']:.4f} | Precision={best_metrics['Precision']:.4f}"
    )
    print(f"  * Balanced F1 optimum {best_f1_thresh:.2f} -> F1={best_f1:.4f}")

    return {
        'best_threshold': round(best_fbeta_thresh, 4),
        'best_fbeta': round(best_fbeta, 4),
        'best_f1_threshold': round(best_f1_thresh, 4),
        'best_f1': round(best_f1, 4),
        'tuning_df': tuning_df,
        'best_metrics': best_metrics
    }


def evaluate_on_final_test(
    best_pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_threshold: float = 0.50
) -> Dict[str, Any]:
    """Perform single final evaluation on unseen Test set using default 0.50 and tuned threshold."""
    print("\n[EVALUATOR] FINAL INDEPENDENT EVALUATION ON BLIND TEST SET:")
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    y_pred_def = (y_proba >= 0.50).astype(int)
    m_def = compute_metrics(y_test, y_pred_def, y_proba)
    cm_def = confusion_matrix(y_test, y_pred_def)

    y_pred_tuned = (y_proba >= best_threshold).astype(int)
    m_tuned = compute_metrics(y_test, y_pred_tuned, y_proba)
    cm_tuned = confusion_matrix(y_test, y_pred_tuned)

    test_summary = pd.DataFrame([
        {'Evaluation': 'Test Set (Threshold 0.50 Default)', **m_def},
        {'Evaluation': f'Test Set (Threshold {best_threshold:.2f} F2-Tuned)', **m_tuned}
    ])

    print(f"  * Test ROC-AUC: {m_def['ROC_AUC']:.4f} | Test PR-AUC: {m_def['PR_AUC']:.4f}")
    print(f"  * Default 0.50: Recall={m_def['Recall']:.4f} | Precision={m_def['Precision']:.4f} | F2={m_def['F2_Score']:.4f}")
    print(f"  * Tuned {best_threshold:.2f}:   Recall={m_tuned['Recall']:.4f} | Precision={m_tuned['Precision']:.4f} | F2={m_tuned['F2_Score']:.4f}")

    return {
        'test_summary': test_summary,
        'y_proba': y_proba,
        'y_pred_def': y_pred_def,
        'y_pred_tuned': y_pred_tuned,
        'cm_def': cm_def,
        'cm_tuned': cm_tuned
    }
