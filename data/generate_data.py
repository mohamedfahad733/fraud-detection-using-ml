"""
generate_data.py — Synthetic fraud transaction dataset generator.

Generates a realistic 1,000-row transaction dataset with:
  - Columns: timestamp, type, amount, oldbalanceOrg, newbalanceOrig, isFraud
  - ~5–8% fraud rate (mirrors PaySim distribution)
  - Fraud patterns: large TRANSFER/CASH_OUT, full account drains

Usage:
    python data/generate_data.py
    python data/generate_data.py --rows 5000 --output data/raw/big_dataset.csv

Output: data/raw/synthetic_data.csv (configurable via config.yaml)
"""

import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# Allow import of config loader from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loader import load_config


def generate_synthetic_data(
    num_rows: int = 1000,
    output_path: str = "data/raw/synthetic_data.csv",
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic fraud transaction dataset.

    Args:
        num_rows: Total number of transaction rows to generate.
        output_path: Path to save the CSV (created if not exists).
        random_seed: NumPy random seed for reproducibility.

    Returns:
        Generated DataFrame.
    """
    rng = np.random.default_rng(random_seed)
    print(f"[generate_data] Generating {num_rows:,} transactions (seed={random_seed})...")

    # ── Timestamps ────────────────────────────────────────────
    end_dt = datetime(2026, 3, 1)
    start_dt = end_dt - timedelta(days=30)
    total_seconds = int((end_dt - start_dt).total_seconds())
    offsets = np.sort(rng.integers(0, total_seconds, size=num_rows))
    timestamps = [start_dt + timedelta(seconds=int(s)) for s in offsets]

    # ── Transaction Types (PaySim-like distribution) ──────────
    tx_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    type_probs = [0.34, 0.18, 0.35, 0.07, 0.06]
    types = rng.choice(tx_types, size=num_rows, p=type_probs)

    # ── Amounts (log-normal, capped) ──────────────────────────
    amounts = np.clip(
        np.round(rng.lognormal(mean=5.5, sigma=1.5, size=num_rows), 2),
        a_min=1.0,
        a_max=1_000_000.0,
    )

    # ── Balances ──────────────────────────────────────────────
    old_balance = np.round(rng.uniform(0, 200_000, size=num_rows), 2)
    new_balance = np.where(
        amounts <= old_balance,
        np.round(old_balance - amounts, 2),
        old_balance,  # insufficient funds — balance unchanged (legit)
    )

    # ── Fraud Labels ──────────────────────────────────────────
    # Target ~7% fraud rate (realistic for synthetic datasets)
    target_fraud_rate = 0.07
    target_fraud_count = int(num_rows * target_fraud_rate)
    is_fraud = np.zeros(num_rows, dtype=int)

    # Pattern-based fraud injection (high-confidence signals)
    pattern_candidates = []
    for i in range(num_rows):
        tx_type = types[i]
        amount = amounts[i]
        old_bal = old_balance[i]

        # Pattern 1 — TRANSFER or CASH_OUT with high drain ratio
        drain_ratio = amount / (old_bal + 1)
        if tx_type in ("TRANSFER", "CASH_OUT") and drain_ratio > 0.8:
            is_fraud[i] = 1
        # Pattern 2 — complete account drain
        elif old_bal > 0 and abs(amount - old_bal) < 0.01:
            is_fraud[i] = 1
        # Pattern 3 — TRANSFER leaving zero balance
        elif tx_type == "TRANSFER" and new_balance[i] < 1e-2 and old_bal > 100:
            is_fraud[i] = 1
        else:
            pattern_candidates.append(i)

    # Top-up: if pattern-based fraud is below target, randomly seed more
    current_fraud = int(is_fraud.sum())
    remaining_needed = max(0, target_fraud_count - current_fraud)
    if remaining_needed > 0 and len(pattern_candidates) > 0:
        extra_indices = rng.choice(
            pattern_candidates,
            size=min(remaining_needed, len(pattern_candidates)),
            replace=False,
        )
        is_fraud[extra_indices] = 1

    # Cap to target if pattern injection exceeded (clip to ~10% max)
    fraud_indices = np.where(is_fraud == 1)[0]
    if len(fraud_indices) > int(num_rows * 0.10):
        keep = rng.choice(fraud_indices, size=int(num_rows * 0.10), replace=False)
        is_fraud = np.zeros(num_rows, dtype=int)
        is_fraud[keep] = 1

    # ── Assemble DataFrame ────────────────────────────────────
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "type": types,
            "amount": amounts,
            "oldbalanceOrg": old_balance,
            "newbalanceOrig": new_balance,
            "isFraud": is_fraud,
        }
    )

    fraud_rate = is_fraud.mean() * 100
    print(f"[generate_data] Fraud rate: {fraud_rate:.1f}% ({is_fraud.sum()} fraudulent transactions)")

    # ── Save ──────────────────────────────────────────────────
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[generate_data] ✅ Saved to '{out_path}'")

    return df


# ─── CLI Entry Point ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic fraud data")
    parser.add_argument("--rows", type=int, default=None, help="Number of rows (overrides config)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path (overrides config)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config = load_config("config.yaml")
    num_rows = args.rows or 1000
    output_path = args.output or config["data"]["raw_path"]

    generate_synthetic_data(
        num_rows=num_rows,
        output_path=output_path,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
