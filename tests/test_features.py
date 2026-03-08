"""
tests/test_features.py — Unit tests for src/features.py

Run: pytest tests/test_features.py -v
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

# Allow tests to import from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import (
    encode_transaction_type,
    compute_balance_delta,
    apply_smote,
    build_feature_matrix,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def minimal_config():
    """Minimal config dict sufficient for feature tests."""
    return {
        "features": {
            "target": "isFraud",
            "numeric_cols": ["amount", "oldbalanceOrg", "newbalanceOrig", "balance_delta", "amount_to_balance_ratio"],
            "categorical_cols": ["type"],
            "transaction_types": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
            "apply_smote": False,
        },
        "data": {
            "test_size": 0.2,
            "random_state": 42,
        },
    }


@pytest.fixture
def sample_df():
    """Small synthetic DataFrame for feature tests."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "type": np.random.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], size=n),
        "amount": np.random.uniform(10, 50_000, size=n).round(2),
        "oldbalanceOrg": np.random.uniform(0, 100_000, size=n).round(2),
        "newbalanceOrig": np.random.uniform(0, 100_000, size=n).round(2),
        "isFraud": np.random.choice([0, 1], size=n, p=[0.92, 0.08]),
    })


# ── Tests: encode_transaction_type ───────────────────────────────────────────

def test_encode_transaction_type_drops_type_col(sample_df, minimal_config):
    result = encode_transaction_type(sample_df.copy(), minimal_config)
    assert "type" not in result.columns


def test_encode_transaction_type_adds_all_dummies(sample_df, minimal_config):
    result = encode_transaction_type(sample_df.copy(), minimal_config)
    expected_cols = [f"type_{t}" for t in minimal_config["features"]["transaction_types"]]
    for col in expected_cols:
        assert col in result.columns, f"Missing dummy column: {col}"


def test_encode_transaction_type_binary_values(sample_df, minimal_config):
    result = encode_transaction_type(sample_df.copy(), minimal_config)
    dummy_cols = [c for c in result.columns if c.startswith("type_")]
    for col in dummy_cols:
        assert set(result[col].unique()).issubset({0, 1, True, False})


def test_encode_transaction_type_unseen_category(minimal_config):
    """Should still produce all expected columns even with unseen type."""
    df = pd.DataFrame({
        "type": ["UNKNOWN_TX"],
        "amount": [100.0],
        "oldbalanceOrg": [500.0],
        "newbalanceOrig": [400.0],
        "isFraud": [0],
    })
    result = encode_transaction_type(df, minimal_config)
    expected_cols = [f"type_{t}" for t in minimal_config["features"]["transaction_types"]]
    for col in expected_cols:
        assert col in result.columns


# ── Tests: compute_balance_delta ─────────────────────────────────────────────

def test_compute_balance_delta_adds_columns(sample_df):
    result = compute_balance_delta(sample_df.copy())
    assert "balance_delta" in result.columns
    assert "amount_to_balance_ratio" in result.columns


def test_compute_balance_delta_values(sample_df):
    result = compute_balance_delta(sample_df.copy())
    expected_delta = sample_df["newbalanceOrig"] - sample_df["oldbalanceOrg"]
    pd.testing.assert_series_equal(
        result["balance_delta"].reset_index(drop=True),
        expected_delta.reset_index(drop=True),
        check_names=False,
    )


def test_compute_balance_delta_ratio_non_negative(sample_df):
    result = compute_balance_delta(sample_df.copy())
    assert (result["amount_to_balance_ratio"] >= 0).all()


# ── Tests: apply_smote ───────────────────────────────────────────────────────

def test_apply_smote_balances_classes(sample_df, minimal_config):
    """After SMOTE the minority class should match the majority class count."""
    df = compute_balance_delta(sample_df.copy())
    df = encode_transaction_type(df, minimal_config)
    df = df.drop(columns=["timestamp"])
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    # Only run if there are both classes present
    if y.sum() == 0 or y.sum() == len(y):
        pytest.skip("Dataset has no minority class — SMOTE not applicable")

    X_res, y_res = apply_smote(X, y, random_state=42)
    counts = pd.Series(y_res).value_counts()
    assert counts[0] == counts[1], "Classes should be balanced after SMOTE"


# ── Tests: build_feature_matrix ──────────────────────────────────────────────

def test_build_feature_matrix_returns_five_values(sample_df, minimal_config):
    result = build_feature_matrix(sample_df.copy(), minimal_config)
    assert len(result) == 5


def test_build_feature_matrix_shapes(sample_df, minimal_config):
    X_train, X_test, y_train, y_test, scaler = build_feature_matrix(
        sample_df.copy(), minimal_config
    )
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(sample_df)


def test_build_feature_matrix_no_target_in_features(sample_df, minimal_config):
    X_train, X_test, y_train, y_test, scaler = build_feature_matrix(
        sample_df.copy(), minimal_config
    )
    assert "isFraud" not in X_train.columns
    assert "isFraud" not in X_test.columns


def test_build_feature_matrix_no_nulls(sample_df, minimal_config):
    X_train, X_test, y_train, y_test, scaler = build_feature_matrix(
        sample_df.copy(), minimal_config
    )
    assert not X_train.isnull().any().any(), "X_train should have no nulls"
    assert not X_test.isnull().any().any(), "X_test should have no nulls"
