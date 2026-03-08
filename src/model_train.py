"""
model_train.py — XGBoost training, evaluation, and model persistence.

Responsibilities:
  - Orchestrate the full training pipeline
  - Evaluate on test set (classification report, ROC-AUC)
  - Serialize model + scaler + eval artifacts to models/

Run directly:
    python src/model_train.py
"""

import sys
import pickle
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any

from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# Allow running from project root or src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_config, load_raw_data, save_processed
from src.features import build_feature_matrix


# ─── Model Training ──────────────────────────────────────────────────────────

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> XGBClassifier:
    """
    Train an XGBoost classifier with parameters from config.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        config: Loaded config dict with ``model.params``.

    Returns:
        Fitted XGBClassifier.
    """
    params = config["model"]["params"].copy()
    # XGBClassifier doesn't accept random_state; uses seed
    random_state = params.pop("random_state", 42)
    params["seed"] = random_state

    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    print(f"[model_train] Training complete — {len(X_train):,} samples")
    return model


# ─── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_model(
    model: XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict,
) -> Dict[str, Any]:
    """
    Evaluate model performance on the test set.

    Returns a dict containing:
      - report: classification report string
      - roc_auc: float ROC-AUC score
      - fpr, tpr, thresholds: for ROC curve plotting
      - confusion_matrix: 2×2 array
      - feature_names: list of feature names
      - feature_importances: array of importances
    """
    threshold = config["inference"]["fraud_threshold"]
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"])
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"[model_train] ROC-AUC: {auc:.4f}")
    print(report)
    print("=" * 60)

    return {
        "report": report,
        "roc_auc": auc,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "confusion_matrix": cm,
        "feature_names": list(X_test.columns),
        "feature_importances": model.feature_importances_,
    }


# ─── Model Persistence ───────────────────────────────────────────────────────

def save_model(
    model: XGBClassifier,
    scaler,
    eval_results: dict,
    config: dict,
) -> None:
    """
    Serialize model, scaler, and evaluation artifacts to disk.

    Args:
        model: Fitted XGBClassifier.
        scaler: Fitted StandardScaler.
        eval_results: Dict returned by evaluate_model().
        config: Loaded config dict with ``model.model_path``, etc.
    """
    models_dir = Path(config["model"]["model_path"]).parent
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, config["model"]["model_path"])
    joblib.dump(scaler, config["model"]["scaler_path"])
    joblib.dump(eval_results, config["model"]["eval_path"])

    print(f"[model_train] Model saved → {config['model']['model_path']}")
    print(f"[model_train] Scaler saved → {config['model']['scaler_path']}")
    print(f"[model_train] Eval saved   → {config['model']['eval_path']}")


# ─── Orchestrator ────────────────────────────────────────────────────────────

def run_training_pipeline(config_path: str = "config.yaml") -> None:
    """
    Full end-to-end training pipeline.

    1. Load config + raw data
    2. Build feature matrix (encoding, scaling, SMOTE)
    3. Train XGBoost
    4. Evaluate
    5. Save artifacts

    Args:
        config_path: Path to config.yaml (relative to project root).
    """
    print("\n🚀 Starting training pipeline...")

    config = load_config(config_path)
    df = load_raw_data(config)
    save_processed(df, config)

    X_train, X_test, y_train, y_test, scaler = build_feature_matrix(df, config)

    model = train_model(X_train, y_train, config)
    eval_results = evaluate_model(model, X_test, y_test, config)
    save_model(model, scaler, eval_results, config)

    print("\n✅ Training pipeline complete!\n")


if __name__ == "__main__":
    run_training_pipeline()
