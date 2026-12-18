"""
Module: error_analyzer.py
Description: Quantitative and qualitative error analysis of False Positives (FP) and False Negatives (FN).
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.7 (Error analysis on original data, FP/FN cohorts, missingness inspection).
"""

from pathlib import Path
from typing import Any, Dict, Optional
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def analyze_prediction_errors(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ids_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    n_samples_inspect: int = 5,
    threshold_used: Optional[float] = None
) -> Dict[str, Any]:
    """
    Analyze TP, TN, FP, and FN cohorts on unscaled original features:
    - Reports count, Mean & Median for skewed monetary amounts, and missingness rates of EXT_SOURCE_1/3.
    - Extracts extreme FP and FN case studies by predicted default probability.
    """
    error_df = X_test.copy()
    error_df['SK_ID_CURR'] = ids_test.values
    error_df['Actual_TARGET'] = y_test.values
    error_df['Predicted_TARGET'] = y_pred
    error_df['Default_Probability'] = np.round(y_proba, 4)

    conditions = [
        (error_df['Actual_TARGET'] == 1) & (error_df['Predicted_TARGET'] == 1),
        (error_df['Actual_TARGET'] == 0) & (error_df['Predicted_TARGET'] == 0),
        (error_df['Actual_TARGET'] == 0) & (error_df['Predicted_TARGET'] == 1),
        (error_df['Actual_TARGET'] == 1) & (error_df['Predicted_TARGET'] == 0)
    ]
    choices = ['True Positive (TP)', 'True Negative (TN)', 'False Positive (FP)', 'False Negative (FN)']
    error_df['Prediction_Category'] = np.select(conditions, choices, default='Unknown')

    fp_df = error_df[error_df['Prediction_Category'] == 'False Positive (FP)'].sort_values(
        by='Default_Probability', ascending=False
    )
    fn_df = error_df[error_df['Prediction_Category'] == 'False Negative (FN)'].sort_values(
        by='Default_Probability', ascending=True
    )

    key_features = ['AGE_YEARS', 'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'PAYMENT_RATE']
    available_keys = [c for c in key_features if c in error_df.columns]

    rows = []
    for cat in choices:
        sub = error_df[error_df['Prediction_Category'] == cat]
        if sub.empty:
            continue
        rec: Dict[str, Any] = {
            'Prediction_Category': cat,
            'Threshold_Used': threshold_used if threshold_used is not None else np.nan,
            'Count': int(len(sub)),
            'Share_%': round(len(sub) / len(error_df) * 100, 2),
        }
        if 'AGE_YEARS' in sub.columns:
            rec['AGE_YEARS_mean'] = round(float(sub['AGE_YEARS'].mean()), 2)
        if 'AMT_INCOME_TOTAL' in sub.columns:
            rec['AMT_INCOME_mean'] = round(float(sub['AMT_INCOME_TOTAL'].mean()), 1)
            rec['AMT_INCOME_median'] = round(float(sub['AMT_INCOME_TOTAL'].median()), 1)
        if 'AMT_CREDIT' in sub.columns:
            rec['AMT_CREDIT_mean'] = round(float(sub['AMT_CREDIT'].mean()), 1)
            rec['AMT_CREDIT_median'] = round(float(sub['AMT_CREDIT'].median()), 1)
        if 'EXT_SOURCE_2' in sub.columns:
            rec['EXT_SOURCE_2_mean'] = round(float(sub['EXT_SOURCE_2'].mean()), 3)
        if 'EXT_SOURCE_3' in sub.columns:
            rec['EXT_SOURCE_3_mean'] = round(float(sub['EXT_SOURCE_3'].mean()), 3)
            rec['EXT_SOURCE_3_Missing_%'] = round(float(sub['EXT_SOURCE_3'].isna().mean() * 100), 2)
        if 'EXT_SOURCE_1' in sub.columns:
            rec['EXT_SOURCE_1_Missing_%'] = round(float(sub['EXT_SOURCE_1'].isna().mean() * 100), 2)
        if 'PAYMENT_RATE' in sub.columns:
            rec['PAYMENT_RATE_mean'] = round(float(sub['PAYMENT_RATE'].mean()), 4)
        rows.append(rec)

    category_profile = pd.DataFrame(rows).set_index('Prediction_Category')
    print("\n[ERROR ANALYZER] Cohort profile across TP / TN / FP / FN:")
    print(category_profile)

    base_cols = ['SK_ID_CURR', 'Actual_TARGET', 'Predicted_TARGET', 'Default_Probability']
    sample_fp = fp_df.head(n_samples_inspect)[base_cols + available_keys]
    sample_fn = fn_df.head(n_samples_inspect)[base_cols + available_keys]

    return {
        'error_df': error_df,
        'category_profile': category_profile,
        'sample_fp': sample_fp,
        'sample_fn': sample_fn,
        'fp_count': len(fp_df),
        'fn_count': len(fn_df)
    }


def _draw_colored_boxplot(
    ax: plt.Axes,
    error_df: pd.DataFrame,
    value_col: str,
    order: list,
    palette: Dict[str, str],
    title: str
) -> None:
    """Draw Matplotlib boxplot cleanly compatible across Matplotlib 3.7+ and 3.11+ without Seaborn vert warning."""
    groups = [error_df.loc[error_df['Prediction_Category'] == cat, value_col].dropna().to_numpy() for cat in order]
    non_empty = [(cat, arr) for cat, arr in zip(order, groups) if len(arr) > 0]
    if not non_empty:
        return
    lbls = [c for c, _ in non_empty]
    data_arrays = [a for _, a in non_empty]

    mpl_ver = tuple(int(p) for p in matplotlib.__version__.split('.')[:2])
    bp_kwargs = {'tick_labels': lbls} if mpl_ver >= (3, 9) else {'labels': lbls}
    bp = ax.boxplot(data_arrays, patch_artist=True, widths=0.55, **bp_kwargs)
    for patch, cat in zip(bp['boxes'], lbls):
        patch.set_facecolor(palette.get(cat, '#90caf9'))
        patch.set_alpha(0.75)
        patch.set_edgecolor('#263238')
    for median in bp['medians']:
        median.set_color('#111111')
        median.set_linewidth(1.8)
    ax.set_title(title, fontsize=11, fontweight='bold', color='#1b365d')
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', linestyle=':', alpha=0.5)


def plot_error_analysis(
    error_df: pd.DataFrame,
    output_path: Path
) -> Path:
    """Plot clean boxplots contrasting TP, TN, FP, FN cohorts with zero deprecation warnings."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300)

    palette = {
        'True Negative (TN)': '#2e7d32',
        'True Positive (TP)': '#1565c0',
        'False Positive (FP)': '#ef6c00',
        'False Negative (FN)': '#c62828'
    }
    order = [
        c for c in ['True Negative (TN)', 'True Positive (TP)', 'False Positive (FP)', 'False Negative (FN)']
        if c in error_df['Prediction_Category'].unique()
    ]

    if 'AGE_YEARS' in error_df.columns:
        _draw_colored_boxplot(axes[0], error_df, 'AGE_YEARS', order, palette, 'Age Distribution (AGE_YEARS)')

    if 'EXT_SOURCE_2' in error_df.columns:
        _draw_colored_boxplot(axes[1], error_df, 'EXT_SOURCE_2', order, palette, 'External Credit Score (EXT_SOURCE_2)')

    _draw_colored_boxplot(axes[2], error_df, 'Default_Probability', order, palette, 'Predicted Default Probability')

    fig.suptitle('Error Cohort Forensics: TP vs TN vs FP vs FN', fontsize=13, fontweight='bold', color='#1b365d')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    print(f"[ERROR ANALYZER] Saved error forensics plot: {output_path.parent.name}/{output_path.name}")
    return output_path
