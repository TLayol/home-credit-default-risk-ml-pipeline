"""
Module: data_splitter.py
Description: Stratified splitting of dataset into Train / Validation / Test sets.
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.3 (Splitting before preprocessing, stratified, no data leakage).
"""

from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def perform_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    ids: pd.Series,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Split dataset into Stratified Train, Validation, and Test sets BEFORE any preprocessing.
    Preserves target prevalence strictly across all three splits.
    """
    if min(train_size, val_size, test_size) <= 0 or not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("Split proportions must all be > 0 and sum to 1.0.")

    temp_ratio = val_size + test_size
    X_train, X_temp, y_train, y_temp, ids_train, ids_temp = train_test_split(
        X, y, ids,
        test_size=temp_ratio,
        stratify=y,
        random_state=random_state
    )

    val_share_of_temp = val_size / temp_ratio
    X_val, X_test, y_val, y_test, ids_val, ids_test = train_test_split(
        X_temp, y_temp, ids_temp,
        test_size=(1.0 - val_share_of_temp),
        stratify=y_temp,
        random_state=random_state
    )

    split_summary = pd.DataFrame([
        {
            'Split': 'Train Set (Development)',
            'Samples': len(X_train),
            'Percentage_%': round(len(X_train) / len(X) * 100, 2),
            'Positive_Count (TARGET=1)': int(y_train.sum()),
            'Negative_Count (TARGET=0)': int((y_train == 0).sum()),
            'Positive_Rate_%': round(float(y_train.mean() * 100), 3)
        },
        {
            'Split': 'Validation Set (Tuning & Selection)',
            'Samples': len(X_val),
            'Percentage_%': round(len(X_val) / len(X) * 100, 2),
            'Positive_Count (TARGET=1)': int(y_val.sum()),
            'Negative_Count (TARGET=0)': int((y_val == 0).sum()),
            'Positive_Rate_%': round(float(y_val.mean() * 100), 3)
        },
        {
            'Split': 'Test Set (Final Blind Evaluation)',
            'Samples': len(X_test),
            'Percentage_%': round(len(X_test) / len(X) * 100, 2),
            'Positive_Count (TARGET=1)': int(y_test.sum()),
            'Negative_Count (TARGET=0)': int((y_test == 0).sum()),
            'Positive_Rate_%': round(float(y_test.mean() * 100), 3)
        }
    ])

    print("[DATA SPLITTER] Stratified split completed:")
    for _, row in split_summary.iterrows():
        print(f"  * {row['Split']}: {row['Samples']:,} rows ({row['Percentage_%']}%) | Default rate: {row['Positive_Rate_%']}%")

    return {
        'X_train': X_train, 'y_train': y_train, 'ids_train': ids_train,
        'X_val': X_val, 'y_val': y_val, 'ids_val': ids_val,
        'X_test': X_test, 'y_test': y_test, 'ids_test': ids_test,
        'summary_table': split_summary
    }
