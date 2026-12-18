"""
Module: pipeline_builder.py
Description: Scikit-learn ColumnTransformer and Pipeline construction without data leakage.
Course: Machine Learning Mini-Project (PPA.MP03)
Requirement: Section 4.4 (Reusable ML Pipeline, ColumnTransformer, fit strictly on train, post-transform check).
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str]
) -> ColumnTransformer:
    """
    Build reusable Scikit-learn ColumnTransformer:
    - Numeric: Median imputation with explicit MNAR missingness indicators + StandardScaler.
    - Categorical: Constant 'Missing' imputation (avoids distorting unemployed/unknown groups)
      + OneHotEncoder(handle_unknown='ignore', sparse_output=False).
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )
    return preprocessor


def build_full_pipeline(
    preprocessor: ColumnTransformer,
    estimator: BaseEstimator
) -> Pipeline:
    """Assemble preprocessing ColumnTransformer and estimator into one Pipeline."""
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', estimator)
    ])


def validate_preprocessed_matrix(
    preprocessor: ColumnTransformer,
    X_sample: pd.DataFrame
) -> Dict[str, Any]:
    """Verify post-preprocessing output shape, feature names, zero NaNs, and zero Inf."""
    X_trans = preprocessor.transform(X_sample)
    feature_names = list(preprocessor.get_feature_names_out())
    has_nan = bool(np.isnan(X_trans).any())
    has_inf = bool(np.isinf(X_trans).any())
    if has_nan or has_inf:
        raise ValueError(f"Preprocessed matrix invalid: has_nan={has_nan}, has_inf={has_inf}")
    if X_trans.shape[1] != len(feature_names):
        raise ValueError("Mismatch between transformed column count and feature_names_out length.")
    return {
        'shape': X_trans.shape,
        'n_output_features': len(feature_names),
        'feature_names_out': feature_names,
        'all_finite': True,
    }
