"""
features.py — Feature engineering pipeline.

Responsibilities:
  - Encode categorical columns
  - Compute derived numeric features
  - Scale numeric features with StandardScaler
  - Apply SMOTE to handle class imbalance
  - Expose a single build_feature_matrix() entry point
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


# ─── Individual Transformations ──────────────────────────────────────────────

def encode_transaction_type(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    One-hot encode the 'type' column using the types defined in config.

    Args:
        df: Raw or partially processed DataFrame with a 'type' column.
        config: Loaded config dict with ``features.transaction_types``.

    Returns:
        DataFrame with 'type' dropped and binary dummy columns added
        (e.g., ``type_PAYMENT``, ``type_TRANSFER``, …).
    """
    tx_types = config["features"]["transaction_types"]
    dummies = pd.get_dummies(df["type"], prefix="type")
    # Ensure all expected columns exist (handles unseen categories at inference)
    for t in tx_types:
        col = f"type_{t}"
        if col not in dummies.columns:
            dummies[col] = 0
    dummies = dummies[[f"type_{t}" for t in tx_types]]
    df = df.drop(columns=["type"])
    df = pd.concat([df, dummies], axis=1)
    return df


def compute_balance_delta(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived balance features that are strong fraud signals.

    New columns:
      - ``balance_delta``: newbalanceOrig - oldbalanceOrg  (negative = money left)
      - ``amount_to_balance_ratio``: amount / (oldbalanceOrg + 1)  (drain ratio)

    Args:
        df: DataFrame with ``oldbalanceOrg``, ``newbalanceOrig``, ``amount``.

    Returns:
        DataFrame with additional derived columns.
    """
    df = df.copy()
    df["balance_delta"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
    df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: list,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Fit a StandardScaler on training data and transform both splits.

    Args:
        X_train: Training feature DataFrame.
        X_test: Test feature DataFrame.
        numeric_cols: Columns to scale.

    Returns:
        Tuple of (scaled X_train, scaled X_test, fitted scaler).
    """
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return X_train, X_test, scaler


def apply_smote(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Over-sample the minority (fraud) class with SMOTE.

    Args:
        X: Feature DataFrame (training split only).
        y: Target Series.
        random_state: Reproducibility seed.

    Returns:
        Resampled (X, y) with balanced class distribution.
    """
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)
    print(
        f"[features] SMOTE — before: {y.value_counts().to_dict()} "
        f"| after: {pd.Series(y_res).value_counts().to_dict()}"
    )
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)


# ─── End-to-End Pipeline ─────────────────────────────────────────────────────

def build_feature_matrix(
    df: pd.DataFrame,
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """
    Full feature engineering pipeline.

    Steps:
      1. Drop non-feature columns (timestamp, isFraud)
      2. Compute derived balance features
      3. One-hot encode transaction type
      4. Train/test split
      5. Scale numeric columns
      6. Optionally apply SMOTE to training set

    Args:
        df: Raw or partly processed DataFrame.
        config: Loaded config dict.

    Returns:
        (X_train, X_test, y_train, y_test, fitted_scaler)
    """
    target = config["features"]["target"]
    numeric_cols = config["features"]["numeric_cols"]
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    use_smote = config["features"]["apply_smote"]

    # Step 1 — derive features
    df = compute_balance_delta(df)

    # Step 2 — encode type
    df = encode_transaction_type(df, config)

    # Step 3 — drop non-feature columns
    drop_cols = [col for col in ["timestamp", "step"] if col in df.columns]
    df = df.drop(columns=drop_cols)

    # Step 4 — separate target
    X = df.drop(columns=[target])
    y = df[target]

    print(f"[features] Feature matrix shape: {X.shape} | Fraud rate: {y.mean():.2%}")

    # Step 5 — split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Step 6 — scale
    existing_numeric = [c for c in numeric_cols if c in X_train.columns]
    X_train, X_test, scaler = scale_features(X_train, X_test, existing_numeric)

    # Step 7 — SMOTE (training only)
    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train, random_state=random_state)

    return X_train, X_test, y_train, y_test, scaler
