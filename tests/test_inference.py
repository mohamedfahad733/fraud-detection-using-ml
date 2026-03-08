"""
tests/test_inference.py — Unit tests for src/inference.py

Tests use a lightweight mock model + scaler so no disk artifacts are needed.

Run: pytest tests/test_inference.py -v
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference import predict_transaction, predict_batch


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def minimal_config():
    return {
        "inference": {"fraud_threshold": 0.5},
        "features": {
            "numeric_cols": ["amount", "oldbalanceOrg", "newbalanceOrig", "balance_delta", "amount_to_balance_ratio"],
            "transaction_types": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
        },
    }


@pytest.fixture
def mock_model():
    """XGBClassifier-like mock that always returns a fixed probability."""
    model = MagicMock()
    # Return shape (1, 2) for predict_proba — probability of class 1 = 0.85 (fraud)
    model.predict_proba.return_value = np.array([[0.15, 0.85]])
    return model


@pytest.fixture
def mock_scaler():
    """StandardScaler-like mock that passes data through unchanged."""
    scaler = MagicMock()
    scaler.transform.side_effect = lambda X: X
    return scaler


@pytest.fixture
def sample_transaction():
    return {
        "type": "TRANSFER",
        "amount": 20_000.0,
        "oldbalanceOrg": 20_000.0,
        "newbalanceOrig": 0.0,
    }


@pytest.fixture
def sample_df():
    """Small batch DataFrame for batch prediction tests."""
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=5, freq="h"),
        "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
        "amount": [100.0, 5000.0, 3000.0, 200.0, 150.0],
        "oldbalanceOrg": [2000.0, 5000.0, 3000.0, 800.0, 0.0],
        "newbalanceOrig": [1900.0, 0.0, 0.0, 600.0, 150.0],
        "isFraud": [0, 1, 0, 0, 0],
    })


# ── Tests: predict_transaction ────────────────────────────────────────────────

def test_predict_transaction_returns_dict(sample_transaction, mock_model, mock_scaler, minimal_config):
    result = predict_transaction(sample_transaction, mock_model, mock_scaler, minimal_config)
    assert isinstance(result, dict)


def test_predict_transaction_has_required_keys(sample_transaction, mock_model, mock_scaler, minimal_config):
    result = predict_transaction(sample_transaction, mock_model, mock_scaler, minimal_config)
    for key in ("fraud_probability", "is_fraud", "label", "features_used"):
        assert key in result, f"Missing key: {key}"


def test_predict_transaction_probability_range(sample_transaction, mock_model, mock_scaler, minimal_config):
    result = predict_transaction(sample_transaction, mock_model, mock_scaler, minimal_config)
    assert 0.0 <= result["fraud_probability"] <= 1.0


def test_predict_transaction_fraud_label(sample_transaction, mock_model, mock_scaler, minimal_config):
    """Mock returns 0.85 probability, above 0.5 threshold → should be FRAUD."""
    result = predict_transaction(sample_transaction, mock_model, mock_scaler, minimal_config)
    assert result["is_fraud"] is True
    assert "FRAUD" in result["label"]


def test_predict_transaction_legit_label(sample_transaction, mock_scaler, minimal_config):
    """Mock returns 0.05 probability, below 0.5 threshold → should be Legit."""
    legit_model = MagicMock()
    legit_model.predict_proba.return_value = np.array([[0.95, 0.05]])
    result = predict_transaction(sample_transaction, legit_model, mock_scaler, minimal_config)
    assert result["is_fraud"] is False
    assert "Legit" in result["label"]


def test_predict_transaction_features_used_is_list(sample_transaction, mock_model, mock_scaler, minimal_config):
    result = predict_transaction(sample_transaction, mock_model, mock_scaler, minimal_config)
    assert isinstance(result["features_used"], list)
    assert len(result["features_used"]) > 0


def test_predict_transaction_custom_threshold(sample_transaction, mock_scaler, minimal_config):
    """With a very high threshold (0.99), a 0.85-prob transaction should be Legit."""
    high_threshold_config = {
        **minimal_config,
        "inference": {"fraud_threshold": 0.99},
    }
    high_prob_model = MagicMock()
    high_prob_model.predict_proba.return_value = np.array([[0.15, 0.85]])
    result = predict_transaction(sample_transaction, high_prob_model, mock_scaler, high_threshold_config)
    assert result["is_fraud"] is False


# ── Tests: predict_batch ──────────────────────────────────────────────────────

@pytest.fixture
def batch_mock_model():
    """Model that returns (n, 2) shaped predict_proba for n rows."""
    model = MagicMock()
    model.predict_proba.side_effect = lambda X: np.column_stack(
        [np.ones(len(X)) * 0.15, np.ones(len(X)) * 0.85]
    )
    return model


def test_predict_batch_returns_dataframe(sample_df, batch_mock_model, mock_scaler, minimal_config):
    result = predict_batch(sample_df, batch_mock_model, mock_scaler, minimal_config)
    assert isinstance(result, pd.DataFrame)


def test_predict_batch_same_row_count(sample_df, batch_mock_model, mock_scaler, minimal_config):
    result = predict_batch(sample_df, batch_mock_model, mock_scaler, minimal_config)
    assert len(result) == len(sample_df)


def test_predict_batch_has_output_columns(sample_df, batch_mock_model, mock_scaler, minimal_config):
    result = predict_batch(sample_df, batch_mock_model, mock_scaler, minimal_config)
    for col in ("fraud_probability", "is_fraud", "label"):
        assert col in result.columns, f"Missing output column: {col}"


def test_predict_batch_probabilities_in_range(sample_df, batch_mock_model, mock_scaler, minimal_config):
    result = predict_batch(sample_df, batch_mock_model, mock_scaler, minimal_config)
    assert result["fraud_probability"].between(0, 1).all()
