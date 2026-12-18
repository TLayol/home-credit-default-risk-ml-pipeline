"""
Module: model_trainer.py
Description: Training Baseline, three distinct ML algorithms, and reproducible HGB sensitivity sweep.
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.5 (Baseline + >=3 distinct ML algorithms) & reproducible hyperparameter comparison.
"""

import time
from typing import Any, Dict, List
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from src.pipeline_builder import build_full_pipeline, build_preprocessor

# Canonical winning configuration shared by candidate training and hyperparameter sensitivity table
BEST_HGB_PARAMS = {
    'max_iter': 150,
    'learning_rate': 0.08,
    'max_depth': 8,
    'max_leaf_nodes': 31,
    'min_samples_leaf': 30,
    'class_weight': 'balanced',
}

MODEL_PREPROCESSING_NOTES = {
    'Baseline (DummyClassifier)': 'Median+MissingInd + Z-Scale | OHE(Missing)',
    'Logistic Regression': 'Median+MissingInd + Z-Scale + L2(C=1.0) | OHE(Missing)',
    'Random Forest': 'Median+MissingInd + Z-Scale | OHE(Missing)',
    'HistGradientBoosting': 'Median+MissingInd + Z-Scale | OHE(Missing)',
}


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Define Baseline (DummyClassifier) and 3 distinct ML families (Linear, Bagging, Boosting)."""
    return {
        'Baseline (DummyClassifier)': DummyClassifier(
            strategy='most_frequent'
        ),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            C=1.0,
            random_state=random_state,
            solver='lbfgs'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=25,
            class_weight='balanced',
            n_jobs=-1,
            random_state=random_state
        ),
        'HistGradientBoosting': HistGradientBoostingClassifier(
            **BEST_HGB_PARAMS,
            random_state=random_state
        )
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
    random_state: int = 42
) -> Dict[str, Dict[str, Any]]:
    """Train all candidate Pipelines strictly on X_train and y_train."""
    candidates = get_candidate_models(random_state=random_state)
    fitted_pipelines: Dict[str, Dict[str, Any]] = {}

    print("\n[MODEL TRAINER] Training Baseline and 3 distinct ML algorithms:")
    for model_name, estimator in candidates.items():
        print(f"  --> Fitting {model_name} ...", end=" ", flush=True)
        preprocessor = build_preprocessor(numeric_features, categorical_features)
        pipeline = build_full_pipeline(preprocessor, estimator)

        start_time = time.time()
        pipeline.fit(X_train, y_train)
        elapsed_time = time.time() - start_time

        fitted_pipelines[model_name] = {
            'pipeline': pipeline,
            'train_time_sec': round(elapsed_time, 2),
            'preprocessing': MODEL_PREPROCESSING_NOTES.get(model_name, 'ColumnTransformer'),
        }
        print(f"done ({elapsed_time:.2f}s).")

    return fitted_pipelines


def run_hyperparameter_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    numeric_features: List[str],
    categorical_features: List[str],
    random_state: int = 42
) -> pd.DataFrame:
    """
    Sweep 4 HistGradientBoosting configurations from under-parameterized to deep/overfit
    using the exact same Preprocessing pipeline. Config 3 matches BEST_HGB_PARAMS identically.
    """
    configs = [
        {
            'Config': 'Config 1: Over-regularized / Shallow',
            'learning_rate': 0.03,
            'max_leaf_nodes': 15,
            'max_depth': 5,
            'min_samples_leaf': 60,
            'max_iter': 100,
        },
        {
            'Config': 'Config 2: Default Depth Balanced',
            'learning_rate': 0.10,
            'max_leaf_nodes': 31,
            'max_depth': None,
            'min_samples_leaf': 20,
            'max_iter': 100,
        },
        {
            'Config': 'Config 3: Balanced Optimal (Selected)',
            'learning_rate': BEST_HGB_PARAMS['learning_rate'],
            'max_leaf_nodes': BEST_HGB_PARAMS['max_leaf_nodes'],
            'max_depth': BEST_HGB_PARAMS['max_depth'],
            'min_samples_leaf': BEST_HGB_PARAMS['min_samples_leaf'],
            'max_iter': BEST_HGB_PARAMS['max_iter'],
        },
        {
            'Config': 'Config 4: High Capacity / Overfit Risk',
            'learning_rate': 0.18,
            'max_leaf_nodes': 63,
            'max_depth': None,
            'min_samples_leaf': 15,
            'max_iter': 180,
        },
    ]

    print("\n[MODEL TRAINER] Running HistGradientBoosting hyperparameter sensitivity sweep:")
    records = []
    for cfg in configs:
        clf = HistGradientBoostingClassifier(
            learning_rate=cfg['learning_rate'],
            max_leaf_nodes=cfg['max_leaf_nodes'],
            max_depth=cfg['max_depth'],
            min_samples_leaf=cfg['min_samples_leaf'],
            max_iter=cfg['max_iter'],
            class_weight='balanced',
            random_state=random_state,
        )
        pipe = build_full_pipeline(build_preprocessor(numeric_features, categorical_features), clf)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 2)

        tr_proba = pipe.predict_proba(X_train)[:, 1]
        va_proba = pipe.predict_proba(X_val)[:, 1]
        tr_auc = float(roc_auc_score(y_train, tr_proba))
        va_auc = float(roc_auc_score(y_val, va_proba))
        va_pr = float(average_precision_score(y_val, va_proba))
        gap = round(tr_auc - va_auc, 4)

        records.append({
            'Config': cfg['Config'],
            'Learning_Rate': cfg['learning_rate'],
            'Max_Leaves': cfg['max_leaf_nodes'],
            'Max_Depth': str(cfg['max_depth']) if cfg['max_depth'] is not None else 'None',
            'Min_Samples_Leaf': cfg['min_samples_leaf'],
            'Max_Iter': cfg['max_iter'],
            'Train_ROC_AUC': round(tr_auc, 4),
            'Val_ROC_AUC': round(va_auc, 4),
            'Val_PR_AUC': round(va_pr, 4),
            'Generalization_Gap': gap,
            'Train_Time_s': elapsed,
        })
        print(f"  * {cfg['Config']:40s} | Val AUC={va_auc:.4f} | Gap={gap:.4f} ({elapsed:.2f}s)")

    return pd.DataFrame(records)
