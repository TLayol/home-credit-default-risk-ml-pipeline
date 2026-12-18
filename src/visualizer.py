"""
Module: visualizer.py
Description: Generates reproducible 300-DPI evaluation charts (EDA, ROC/PR, Confusion Matrices,
Hyperparameter Sensitivity, Threshold Tuning, and Permutation Feature Importance).
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.6, 4.7, 5, 6.2.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#b0bec5'


def plot_eda_distributions(df_eng: pd.DataFrame, out_dir: Path) -> Path:
    """Generate key EDA visualizations linked directly to modeling decisions."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

    # 1. Target Imbalance
    counts = df_eng['TARGET'].value_counts().sort_index()
    labels = [f'Repaid (0)\n{counts.get(0, 0):,}', f'Default (1)\n{counts.get(1, 0):,}']
    axes[0, 0].bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=['#1565c0', '#c62828'], alpha=0.85)
    axes[0, 0].set_title('Target Class Imbalance (TARGET)', fontsize=11, fontweight='bold', color='#1b365d')
    axes[0, 0].set_ylabel('Applications')
    axes[0, 0].grid(axis='y', linestyle=':', alpha=0.6)

    # 2. EXT_SOURCE_2 by Target
    for val, lbl, col in [(0, 'Repaid (0)', '#1565c0'), (1, 'Default (1)', '#c62828')]:
        subset = df_eng.loc[df_eng['TARGET'] == val, 'EXT_SOURCE_2'].dropna() if 'EXT_SOURCE_2' in df_eng.columns else pd.Series(dtype=float)
        if not subset.empty:
            axes[0, 1].hist(subset, bins=30, density=True, alpha=0.45, color=col, label=lbl)
    axes[0, 1].set_title('EXT_SOURCE_2 Density by Class', fontsize=11, fontweight='bold', color='#1b365d')
    axes[0, 1].set_xlabel('EXT_SOURCE_2')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle=':', alpha=0.6)

    # 3. AGE_YEARS by Target
    for val, lbl, col in [(0, 'Repaid (0)', '#2e7d32'), (1, 'Default (1)', '#ef6c00')]:
        subset = df_eng.loc[df_eng['TARGET'] == val, 'AGE_YEARS'].dropna() if 'AGE_YEARS' in df_eng.columns else pd.Series(dtype=float)
        if not subset.empty:
            axes[1, 0].hist(subset, bins=28, density=True, alpha=0.45, color=col, label=lbl)
    axes[1, 0].set_title('Applicant Age Distribution (AGE_YEARS)', fontsize=11, fontweight='bold', color='#1b365d')
    axes[1, 0].set_xlabel('Age (Years)')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle=':', alpha=0.6)

    # 4. Default rate by DAYS_EMPLOYED_ANOM flag (Retirees/Unemployed 365243 sentinel vs Employed)
    if 'DAYS_EMPLOYED_ANOM' in df_eng.columns:
        anom_rates = df_eng.groupby('DAYS_EMPLOYED_ANOM')['TARGET'].mean() * 100
        x_lbls = ['Employed Record (0)' if k == 0 else '365243 Sentinel (1)' for k in anom_rates.index]
        axes[1, 1].bar(x_lbls, anom_rates.values, color=['#1565c0', '#00897b'], alpha=0.85)
        axes[1, 1].set_title('Default Rate: Employed vs 365243 Sentinel', fontsize=11, fontweight='bold', color='#1b365d')
        axes[1, 1].set_ylabel('Default Rate (%)')
        axes[1, 1].grid(axis='y', linestyle=':', alpha=0.6)

    fig.suptitle('Exploratory Data Analysis: Target Imbalance & Primary Risk Drivers', fontsize=13, fontweight='bold', color='#1b365d')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    eda_path = out_dir / 'eda_distributions.png'
    fig.savefig(eda_path, bbox_inches='tight')
    plt.close(fig)
    return eda_path


def plot_roc_and_pr_curves(
    y_val: pd.Series,
    predictions_val: Dict[str, Any],
    out_dir: Path
) -> Tuple[Path, Path]:
    """Plot ROC and Precision-Recall curves comparing all candidate models on Validation."""
    colors = {
        'Baseline (DummyClassifier)': '#757575',
        'Logistic Regression': '#1565c0',
        'Random Forest': '#2e7d32',
        'HistGradientBoosting': '#c62828'
    }

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    for name, data in predictions_val.items():
        proba = data['y_proba']
        if proba is not None and len(np.unique(y_val)) > 1:
            fpr, tpr, _ = roc_curve(y_val, proba)
            ax.plot(fpr, tpr, label=name, color=colors.get(name, '#333'), linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Chance (AUC=0.50)')
    ax.set_title('ROC Curves Comparison (Validation Set)', fontsize=12, fontweight='bold', pad=12, color='#1b365d')
    ax.set_xlabel('False Positive Rate', fontsize=10, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=10, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right', frameon=True)
    fig.tight_layout()
    roc_path = out_dir / 'roc_curves.png'
    fig.savefig(roc_path, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    for name, data in predictions_val.items():
        proba = data['y_proba']
        if proba is not None and len(np.unique(y_val)) > 1:
            prec, rec, _ = precision_recall_curve(y_val, proba)
            ax.plot(rec, prec, label=name, color=colors.get(name, '#333'), linewidth=2)
    no_skill = float(y_val.mean())
    ax.axhline(no_skill, color='k', linestyle='--', alpha=0.5, label=f'Baseline Rate ({no_skill * 100:.1f}%)')
    ax.set_title('Precision-Recall Curves on Imbalanced Data (Validation)', fontsize=12, fontweight='bold', pad=12, color='#1b365d')
    ax.set_xlabel('Recall (Default Detection Rate)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=10, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', frameon=True)
    fig.tight_layout()
    pr_path = out_dir / 'pr_curves.png'
    fig.savefig(pr_path, bbox_inches='tight')
    plt.close(fig)

    return roc_path, pr_path


def plot_confusion_matrices(
    predictions_val: Dict[str, Any],
    out_dir: Path
) -> Path:
    """Plot 2x2 grid of Validation confusion matrices across all candidate models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    axes_flat = axes.flatten()

    for i, (name, data) in enumerate(predictions_val.items()):
        if i >= len(axes_flat):
            break
        cm = data['conf_matrix']
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Repaid (0)', 'Default (1)'],
            yticklabels=['Repaid (0)', 'Default (1)'],
            ax=axes_flat[i], annot_kws={'size': 11, 'weight': 'bold'}
        )
        axes_flat[i].set_title(f'Confusion Matrix: {name}', fontsize=11, fontweight='bold', color='#1b365d')
        axes_flat[i].set_xlabel('Predicted', fontsize=10)
        axes_flat[i].set_ylabel('Actual', fontsize=10)

    fig.suptitle('Validation Confusion Matrices across Candidate Algorithms', fontsize=13, fontweight='bold', color='#1b365d')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    cm_path = out_dir / 'confusion_matrices.png'
    fig.savefig(cm_path, bbox_inches='tight')
    plt.close(fig)
    return cm_path


def plot_test_confusion_matrices(
    cm_def: np.ndarray,
    cm_tuned: np.ndarray,
    best_threshold: float,
    out_dir: Path
) -> Path:
    """Plot blind Test Set confusion matrices comparing default 0.50 and F2-tuned thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    panels = [
        (cm_def, 'Blind Test (Default Threshold = 0.50)', 'Blues'),
        (cm_tuned, f'Blind Test (F2-Optimal Threshold = {best_threshold:.2f})', 'Oranges')
    ]
    for ax, (cm, title, cmap) in zip(axes, panels):
        sns.heatmap(
            cm, annot=True, fmt='d', cmap=cmap, cbar=False,
            xticklabels=['Repaid (0)', 'Default (1)'],
            yticklabels=['Repaid (0)', 'Default (1)'],
            ax=ax, annot_kws={'size': 12, 'weight': 'bold'}
        )
        ax.set_title(title, fontsize=11, fontweight='bold', color='#1b365d')
        ax.set_xlabel('Predicted', fontsize=10)
        ax.set_ylabel('Actual', fontsize=10)

    fig.suptitle('Blind Test Confusion Matrices: Default vs Cost-Aware Threshold', fontsize=13, fontweight='bold', color='#1b365d')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    test_cm_path = out_dir / 'test_confusion_matrices.png'
    fig.savefig(test_cm_path, bbox_inches='tight')
    plt.close(fig)
    return test_cm_path


def plot_hyperparameter_tuning(tuning_df: pd.DataFrame, out_dir: Path) -> Path:
    """Visualize HGB Train vs Validation ROC-AUC and Generalization Gap across configurations."""
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=300)
    x = np.arange(len(tuning_df))
    labels = [c.split(':')[0] for c in tuning_df['Config']]

    ax1.plot(x, tuning_df['Train_ROC_AUC'], marker='o', linewidth=2.2, color='#1565c0', label='Train ROC-AUC')
    ax1.plot(x, tuning_df['Val_ROC_AUC'], marker='s', linewidth=2.2, color='#c62828', label='Validation ROC-AUC')
    ax1.set_ylabel('ROC-AUC', fontsize=10, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.grid(True, linestyle=':', alpha=0.6)

    ax2 = ax1.twinx()
    ax2.bar(x, tuning_df['Generalization_Gap'], width=0.35, alpha=0.25, color='#ef6c00', label='Generalization Gap')
    ax2.set_ylabel('Generalization Gap (Train - Val)', fontsize=10, fontweight='bold', color='#e65100')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=True)
    ax1.set_title('HistGradientBoosting Hyperparameter Sensitivity: Bias vs Variance Trade-off', fontsize=12, fontweight='bold', pad=12, color='#1b365d')

    fig.tight_layout()
    hp_path = out_dir / 'hyperparameter_tuning.png'
    fig.savefig(hp_path, bbox_inches='tight')
    plt.close(fig)
    return hp_path


def plot_threshold_tuning_curve(
    tuning_df: pd.DataFrame,
    best_threshold: float,
    out_dir: Path,
    best_f1_threshold: Optional[float] = None
) -> Path:
    """Plot F2, F1, Precision, and Recall across classification thresholds."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    if 'F2_Score' in tuning_df.columns:
        ax.plot(tuning_df['Threshold'], tuning_df['F2_Score'], label='F2-Score (FN-weighted)', color='#e65100', linewidth=2.5)
    ax.plot(tuning_df['Threshold'], tuning_df['F1_Score'], label='F1-Score (Balanced)', color='#1b365d', linewidth=2)
    ax.plot(tuning_df['Threshold'], tuning_df['Recall'], label='Recall (Default Capture)', color='#c62828', linewidth=2, linestyle='--')
    ax.plot(tuning_df['Threshold'], tuning_df['Precision'], label='Precision', color='#2e7d32', linewidth=2, linestyle='-.')

    ax.axvline(0.50, color='#757575', linestyle=':', label='Default Threshold (0.50)')
    ax.axvline(best_threshold, color='#e65100', linestyle='-', linewidth=2, label=f'Primary F2 Optimum ({best_threshold:.2f})')
    if best_f1_threshold is not None and not np.isclose(best_f1_threshold, best_threshold):
        ax.axvline(best_f1_threshold, color='#1b365d', linestyle=':', linewidth=1.6, label=f'F1 Optimum ({best_f1_threshold:.2f})')

    ax.set_title('Decision Threshold Optimization (Validation Set)', fontsize=12, fontweight='bold', pad=12, color='#1b365d')
    ax.set_xlabel('Classification Probability Threshold', fontsize=10, fontweight='bold')
    ax.set_ylabel('Metric Value', fontsize=10, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='center right', frameon=True)
    fig.tight_layout()
    th_path = out_dir / 'threshold_tuning.png'
    fig.savefig(th_path, bbox_inches='tight')
    plt.close(fig)
    return th_path


def plot_feature_importance(
    best_pipeline: Any,
    out_dir: Path,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    top_n: int = 15,
    random_state: int = 42
) -> Optional[Path]:
    """
    Plot top-N feature importances.
    Uses permutation importance on Validation data when the winning estimator lacks
    native .feature_importances_ or .coef_ (such as HistGradientBoostingClassifier).
    """
    preprocessor = best_pipeline.named_steps['preprocessor']
    classifier = best_pipeline.named_steps['classifier']
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
        names = [f.replace('num__', '').replace('cat__', '') for f in feature_names]
        title = f'Top {top_n} Feature Importances ({type(classifier).__name__})'
        x_label = 'Relative Gini/Split Importance'
    elif hasattr(classifier, 'coef_'):
        importances = np.abs(classifier.coef_[0])
        names = [f.replace('num__', '').replace('cat__', '') for f in feature_names]
        title = f'Top {top_n} Absolute Coefficients ({type(classifier).__name__})'
        x_label = '|Coefficient|'
    elif X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
        max_rows = 8000
        if len(X_val) > max_rows:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(len(X_val), size=max_rows, replace=False)
            X_eval = X_val.iloc[idx]
            y_eval = y_val.iloc[idx]
        else:
            X_eval = X_val
            y_eval = y_val
        perm = permutation_importance(
            best_pipeline, X_eval, y_eval,
            scoring='roc_auc', n_repeats=5, random_state=random_state
        )
        importances = perm.importances_mean
        names = list(X_val.columns)
        title = f'Top {top_n} Permutation Importances on Validation (ROC-AUC Drop)'
        x_label = 'Mean ROC-AUC Drop When Permuted'
    else:
        return None

    feat_df = pd.DataFrame({
        'Feature': names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.barh(feat_df['Feature'], feat_df['Importance'], color='#1565c0', alpha=0.85, edgecolor='black', linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=12, color='#1b365d')
    ax.set_xlabel(x_label, fontsize=10, fontweight='bold')
    ax.grid(axis='x', linestyle=':', alpha=0.6)
    fig.tight_layout()
    fi_path = out_dir / 'feature_importance.png'
    fig.savefig(fi_path, bbox_inches='tight')
    plt.close(fig)
    return fi_path
