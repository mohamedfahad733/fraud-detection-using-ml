"""
inference.py — Load model artifacts and score live transactions.

Responsibilities:
  - Load serialized model + scaler from models/
  - Apply the same feature engineering pipeline used during training
  - Return a structured prediction dict with fraud probability + label

Usage:
    from src.inference import load_model, predict_transaction

    model, scaler = load_model(config)
    result = predict_transaction(tx, model, scaler, config)
"""

import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import compute_balance_delta, encode_transaction_type


# ─── Model Loading ───────────────────────────────────────────────────────────

def load_model(config: dict) -> Tuple[Any, Any]:
    """
    Load trained XGBClassifier and fitted StandardScaler from disk.

    Args:
        config: Loaded config dict with ``model.model_path`` and
                ``model.scaler_path``.

    Returns:
        Tuple of (model, scaler).

    Raises:
        FileNotFoundError: If model or scaler files do not exist.
    """
    model_path = Path(config["model"]["model_path"])
    scaler_path = Path(config["model"]["scaler_path"])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Run `python src/model_train.py` first."
        )
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler not found at '{scaler_path}'. "
            "Run `python src/model_train.py` first."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(f"[inference] Model loaded from '{model_path}'")
    return model, scaler


# ─── Single Transaction Scoring ──────────────────────────────────────────────

def predict_transaction(
    tx: Dict[str, Any],
    model,
    scaler,
    config: dict,
) -> Dict[str, Any]:
    """
    Score a single transaction through the full inference pipeline.

    Args:
        tx: Raw transaction dict with keys:
            ``type``, ``amount``, ``oldbalanceOrg``, ``newbalanceOrig``.
            (``timestamp`` is accepted but ignored at inference.)
        model: Fitted XGBClassifier.
        scaler: Fitted StandardScaler (must match training scaler).
        config: Loaded config dict.

    Returns:
        Dict with:
          - ``fraud_probability`` (float, 0–1)
          - ``is_fraud`` (bool)
          - ``label`` ("🚨 FRAUD" | "✅ Legit")
          - ``features_used`` (list of feature column names)
    """
    threshold = config["inference"]["fraud_threshold"]
    numeric_cols = config["features"]["numeric_cols"]

    # Build single-row DataFrame
    row = {
        "type": tx["type"],
        "amount": float(tx["amount"]),
        "oldbalanceOrg": float(tx["oldbalanceOrg"]),
        "newbalanceOrig": float(tx["newbalanceOrig"]),
    }
    df = pd.DataFrame([row])

    # Feature engineering (mirrors training pipeline)
    df = compute_balance_delta(df)
    df = encode_transaction_type(df, config)

    # Drop any unexpected columns
    expected_cols = [c for c in numeric_cols if c in df.columns] + [
        f"type_{t}" for t in config["features"]["transaction_types"]
    ]
    df = df[[c for c in expected_cols if c in df.columns]]

    # Scale numeric columns
    existing_numeric = [c for c in numeric_cols if c in df.columns]
    df[existing_numeric] = scaler.transform(df[existing_numeric])

    # Predict
    prob = float(model.predict_proba(df)[0, 1])
    is_fraud = prob >= threshold

    return {
        "fraud_probability": round(prob, 4),
        "is_fraud": is_fraud,
        "label": "🚨 FRAUD" if is_fraud else "✅ Legit",
        "features_used": list(df.columns),
    }


# ─── Batch Scoring ───────────────────────────────────────────────────────────

def predict_batch(
    df: pd.DataFrame,
    model,
    scaler,
    config: dict,
) -> pd.DataFrame:
    """
    Score a full DataFrame of transactions.

    Args:
        df: DataFrame with the same raw columns as single predictions.
        model: Fitted XGBClassifier.
        scaler: Fitted StandardScaler.
        config: Loaded config dict.

    Returns:
        Original DataFrame with added columns:
          ``fraud_probability``, ``is_fraud``, ``label``.
    """
    threshold = config["inference"]["fraud_threshold"]
    numeric_cols = config["features"]["numeric_cols"]

    df_feat = df.copy()

    # Feature engineering
    df_feat = compute_balance_delta(df_feat)
    df_feat = encode_transaction_type(df_feat, config)

    # Drop non-feature columns
    drop_cols = [c for c in ["timestamp", "isFraud", "step"] if c in df_feat.columns]
    df_feat = df_feat.drop(columns=drop_cols, errors="ignore")

    # Scale
    existing_numeric = [c for c in numeric_cols if c in df_feat.columns]
    df_feat[existing_numeric] = scaler.transform(df_feat[existing_numeric])

    # Predict
    probs = model.predict_proba(df_feat)[:, 1]
    preds = (probs >= threshold).astype(int)

    result = df.copy()
    result["fraud_probability"] = probs.round(4)
    result["is_fraud"] = preds.astype(bool)
    result["label"] = result["is_fraud"].map({True: "🚨 FRAUD", False: "✅ Legit"})

    return result
