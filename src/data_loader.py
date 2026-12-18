"""
Module: data_loader.py
Description: Data ingestion, quality audit, leakage checking, collinearity audit,
and safe row-wise feature engineering for Home Credit Default Risk.
Course: Machine Learning Mini-Project (PPA.MP03)
Dataset: Home Credit Default Risk (application_train.csv)
"""

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple
import numpy as np
import pandas as pd

# Selected from 122 raw columns by excluding ID/metadata/document flags, >45%-missing
# building-assessment columns, and the redundant REGION_RATING_CLIENT (r=0.9508 with W_CITY).
SELECTED_NUMERIC_FEATURES = [
    'EXT_SOURCE_1',
    'EXT_SOURCE_2',
    'EXT_SOURCE_3',
    'AGE_YEARS',
    'EMPLOYED_YEARS',
    'DAYS_EMPLOYED_ANOM',
    'AMT_INCOME_TOTAL',
    'AMT_CREDIT',
    'AMT_ANNUITY',
    'AMT_GOODS_PRICE',
    'PAYMENT_RATE',
    'INCOME_CREDIT_PERC',
    'ANNUITY_INCOME_PERC',
    'DAYS_REGISTRATION',
    'DAYS_ID_PUBLISH',
    'DAYS_LAST_PHONE_CHANGE',
    'REGION_RATING_CLIENT_W_CITY',
    'DEF_30_CNT_SOCIAL_CIRCLE',
    'DEF_60_CNT_SOCIAL_CIRCLE',
]

SELECTED_CATEGORICAL_FEATURES = [
    'CODE_GENDER',
    'NAME_CONTRACT_TYPE',
    'FLAG_OWN_CAR',
    'FLAG_OWN_REALTY',
    'NAME_INCOME_TYPE',
    'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS',
    'NAME_HOUSING_TYPE',
    'OCCUPATION_TYPE',
]

TARGET_COL = 'TARGET'
ID_COL = 'SK_ID_CURR'
FORBIDDEN_LEAKAGE_COLUMNS = {TARGET_COL, ID_COL}


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide numerator by denominator safely, turning zero/negative denominators into NaN."""
    valid_denom = denominator.where(denominator > 0, np.nan)
    ratio = numerator / valid_denom
    return ratio.replace([np.inf, -np.inf], np.nan)


def load_raw_data(data_path: Path) -> pd.DataFrame:
    """Load raw dataset from CSV with explicit path verification."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {data_path}. "
            "Download 'application_train.csv' from Kaggle (home-credit-default-risk) "
            "into data/raw/, or run `python main.py --demo` for synthetic smoke execution."
        )
    print(f"[DATA LOADER] Loading dataset from: {data_path.name} ...")
    df = pd.read_csv(data_path)
    print(f"[DATA LOADER] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns.")
    return df


def create_synthetic_demo_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic Home-Credit-compatible DataFrame for CI, tests, and fresh-clone demos."""
    rng = np.random.default_rng(random_state)
    ext_1 = rng.choice([np.nan, 0.25, 0.50, 0.78], size=n_samples, p=[0.45, 0.20, 0.20, 0.15])
    ext_2 = rng.uniform(0.05, 0.88, size=n_samples)
    ext_3 = rng.choice([np.nan, 0.22, 0.52, 0.76], size=n_samples, p=[0.20, 0.25, 0.30, 0.25])
    days_birth = rng.integers(-25000, -7800, size=n_samples)
    days_employed = rng.choice(
        [-4200, -1800, -600, 365243], size=n_samples, p=[0.25, 0.30, 0.27, 0.18]
    )
    amt_income = rng.lognormal(mean=11.9, sigma=0.45, size=n_samples)
    amt_credit = rng.lognormal(mean=13.1, sigma=0.50, size=n_samples)
    amt_annuity = amt_credit * rng.uniform(0.035, 0.085, size=n_samples)
    amt_goods = amt_credit * rng.uniform(0.85, 1.0, size=n_samples)

    # Risk logit aligned with domain drivers so models beat Dummy baseline cleanly
    ext3_filled = np.where(np.isnan(ext_3), 0.30, ext_3)
    age_years = -days_birth / 365.25
    pay_rate = amt_annuity / amt_credit
    logit = -2.45 - 4.2 * (ext_2 - 0.50) - 3.2 * (ext3_filled - 0.50) - 0.05 * (age_years - 40.0) + 18.0 * (pay_rate - 0.055)
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, np.clip(prob, 0.01, 0.92)).astype(int)

    df = pd.DataFrame({
        ID_COL: np.arange(100000, 100000 + n_samples),
        TARGET_COL: target,
        'DAYS_BIRTH': days_birth,
        'DAYS_EMPLOYED': days_employed,
        'AMT_INCOME_TOTAL': np.round(amt_income, 2),
        'AMT_CREDIT': np.round(amt_credit, 2),
        'AMT_ANNUITY': np.round(amt_annuity, 2),
        'AMT_GOODS_PRICE': np.round(amt_goods, 2),
        'EXT_SOURCE_1': ext_1,
        'EXT_SOURCE_2': ext_2,
        'EXT_SOURCE_3': ext_3,
        'DAYS_REGISTRATION': rng.integers(-12000, -100, size=n_samples).astype(float),
        'DAYS_ID_PUBLISH': rng.integers(-6000, -10, size=n_samples),
        'DAYS_LAST_PHONE_CHANGE': rng.integers(-3000, 0, size=n_samples).astype(float),
        'REGION_RATING_CLIENT_W_CITY': rng.choice([1, 2, 3], size=n_samples, p=[0.12, 0.74, 0.14]),
        'DEF_30_CNT_SOCIAL_CIRCLE': rng.choice([0.0, 1.0, 2.0, np.nan], size=n_samples, p=[0.86, 0.09, 0.03, 0.02]),
        'DEF_60_CNT_SOCIAL_CIRCLE': rng.choice([0.0, 1.0, np.nan], size=n_samples, p=[0.90, 0.08, 0.02]),
        'CODE_GENDER': rng.choice(['F', 'M', 'XNA'], size=n_samples, p=[0.65, 0.34, 0.01]),
        'NAME_CONTRACT_TYPE': rng.choice(['Cash loans', 'Revolving loans'], size=n_samples, p=[0.90, 0.10]),
        'FLAG_OWN_CAR': rng.choice(['N', 'Y'], size=n_samples, p=[0.66, 0.34]),
        'FLAG_OWN_REALTY': rng.choice(['Y', 'N'], size=n_samples, p=[0.69, 0.31]),
        'NAME_INCOME_TYPE': rng.choice(
            ['Working', 'Commercial associate', 'Pensioner', 'State servant'],
            size=n_samples, p=[0.52, 0.23, 0.18, 0.07]
        ),
        'NAME_EDUCATION_TYPE': rng.choice(
            ['Secondary / secondary special', 'Higher education', 'Incomplete higher'],
            size=n_samples, p=[0.71, 0.25, 0.04]
        ),
        'NAME_FAMILY_STATUS': rng.choice(['Married', 'Single / not married', 'Civil marriage'], size=n_samples),
        'NAME_HOUSING_TYPE': rng.choice(['House / apartment', 'With parents', 'Municipal apartment'], size=n_samples),
        'OCCUPATION_TYPE': rng.choice([None, 'Laborers', 'Sales staff', 'Core staff', 'Managers'], size=n_samples, p=[0.31, 0.22, 0.18, 0.15, 0.14]),
    })
    return df


def audit_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit schema integrity, target imbalance, duplicates, and domain anomalies."""
    total_rows, total_cols = df.shape
    exact_duplicates = int(df.duplicated().sum())
    is_unique_key = bool(df[ID_COL].is_unique) if ID_COL in df.columns else False

    target_counts = df[TARGET_COL].value_counts().to_dict() if TARGET_COL in df.columns else {}
    pos_count = int(target_counts.get(1, 0))
    neg_count = int(target_counts.get(0, 0))
    imbalance_ratio = (neg_count / pos_count) if pos_count > 0 else 0.0
    pos_rate = (pos_count / total_rows) * 100 if total_rows > 0 else 0.0

    missing_summary = df.isnull().sum()
    missing_cols_count = int((missing_summary > 0).sum())

    anomaly_365243_count = int((df['DAYS_EMPLOYED'] == 365243).sum()) if 'DAYS_EMPLOYED' in df.columns else 0
    gender_xna_count = int((df['CODE_GENDER'] == 'XNA').sum()) if 'CODE_GENDER' in df.columns else 0
    nonpositive_credit_count = int((df['AMT_CREDIT'] <= 0).sum()) if 'AMT_CREDIT' in df.columns else 0
    nonpositive_income_count = int((df['AMT_INCOME_TOTAL'] <= 0).sum()) if 'AMT_INCOME_TOTAL' in df.columns else 0
    positive_days_birth_count = int((df['DAYS_BIRTH'] >= 0).sum()) if 'DAYS_BIRTH' in df.columns else 0

    return {
        'total_rows': int(total_rows),
        'total_cols': int(total_cols),
        'exact_duplicates': exact_duplicates,
        'is_unique_key': is_unique_key,
        'pos_count': pos_count,
        'neg_count': neg_count,
        'pos_rate': round(pos_rate, 4),
        'imbalance_ratio': round(imbalance_ratio, 2),
        'missing_cols_count': missing_cols_count,
        'anomaly_365243_count': anomaly_365243_count,
        'gender_xna_count': gender_xna_count,
        'nonpositive_credit_count': nonpositive_credit_count,
        'nonpositive_income_count': nonpositive_income_count,
        'positive_days_birth_count': positive_days_birth_count,
    }


def validate_no_leakage_columns(
    feature_cols: Sequence[str],
    target_col: str = TARGET_COL,
    id_col: str = ID_COL
) -> None:
    """Ensure identifier and target columns are absent from model inputs."""
    forbidden = {target_col, id_col}
    leaked = [c for c in feature_cols if c in forbidden]
    if leaked:
        raise ValueError(f"Leakage detected: forbidden columns in feature matrix X: {leaked}")


def audit_train_collinearity(
    X_train: pd.DataFrame,
    numeric_features: Sequence[str],
    threshold: float = 0.90
) -> pd.DataFrame:
    """Check high-correlation numeric pairs strictly on X_train to prevent test leakage."""
    cols = [c for c in numeric_features if c in X_train.columns]
    if len(cols) < 2:
        return pd.DataFrame(columns=['Feature_A', 'Feature_B', 'Pearson_Corr'])
    corr_matrix = X_train[cols].corr().abs()
    records = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.notna(val) and val >= threshold:
                records.append({
                    'Feature_A': cols[i],
                    'Feature_B': cols[j],
                    'Pearson_Corr': round(float(val), 4),
                })
    return pd.DataFrame(records, columns=['Feature_A', 'Feature_B', 'Pearson_Corr'])


def engineer_features_safely(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform leak-free row-wise feature transformations:
    - Flag DAYS_EMPLOYED == 365243 via DAYS_EMPLOYED_ANOM before converting 365243 to NaN.
    - Convert negative day offsets to positive years (AGE_YEARS, EMPLOYED_YEARS).
    - Compute financial ratios using zero-safe division to guarantee finite inputs.
    - Map 'XNA' in CODE_GENDER to NaN so the constant categorical imputer assigns 'Missing' explicitly.
    """
    df_clean = df.copy()

    if 'DAYS_EMPLOYED' in df_clean.columns:
        df_clean['DAYS_EMPLOYED_ANOM'] = (df_clean['DAYS_EMPLOYED'] == 365243).astype(float)
        df_clean['DAYS_EMPLOYED_CLEAN'] = df_clean['DAYS_EMPLOYED'].replace({365243: np.nan})
        df_clean['EMPLOYED_YEARS'] = -df_clean['DAYS_EMPLOYED_CLEAN'] / 365.25

    if 'DAYS_BIRTH' in df_clean.columns:
        df_clean['AGE_YEARS'] = -df_clean['DAYS_BIRTH'] / 365.25

    if 'AMT_ANNUITY' in df_clean.columns and 'AMT_CREDIT' in df_clean.columns:
        df_clean['PAYMENT_RATE'] = _safe_divide(df_clean['AMT_ANNUITY'], df_clean['AMT_CREDIT'])

    if 'AMT_INCOME_TOTAL' in df_clean.columns and 'AMT_CREDIT' in df_clean.columns:
        df_clean['INCOME_CREDIT_PERC'] = _safe_divide(df_clean['AMT_INCOME_TOTAL'], df_clean['AMT_CREDIT'])

    if 'AMT_ANNUITY' in df_clean.columns and 'AMT_INCOME_TOTAL' in df_clean.columns:
        df_clean['ANNUITY_INCOME_PERC'] = _safe_divide(df_clean['AMT_ANNUITY'], df_clean['AMT_INCOME_TOTAL'])

    if 'CODE_GENDER' in df_clean.columns:
        df_clean['CODE_GENDER'] = df_clean['CODE_GENDER'].replace({'XNA': np.nan})

    return df_clean


def extract_modeling_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Extract strictly valid feature matrix X, binary target y, and ID series."""
    df_eng = engineer_features_safely(df)

    available_numeric = [c for c in SELECTED_NUMERIC_FEATURES if c in df_eng.columns]
    available_categorical = [c for c in SELECTED_CATEGORICAL_FEATURES if c in df_eng.columns]
    feature_cols = available_numeric + available_categorical
    validate_no_leakage_columns(feature_cols)

    X = df_eng[feature_cols].copy()
    y = df_eng[TARGET_COL].astype(int).copy()
    ids = df_eng[ID_COL].copy()

    print(
        f"[DATA LOADER] Extracted matrix X: {X.shape[0]:,} samples x {X.shape[1]} features "
        f"({len(available_numeric)} numeric, {len(available_categorical)} categorical)."
    )
    print(f"[DATA LOADER] Target y: {len(y):,} samples (Positive rate: {y.mean() * 100:.2f}%).")
    return X, y, ids
