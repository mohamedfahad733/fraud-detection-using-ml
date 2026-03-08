"""
data_loader.py — Connectors for loading raw data and configuration.

Responsibilities:
  - Load config.yaml
  - Read raw CSVs via pandas
  - Persist processed dataframes
"""

import os
import yaml
import pandas as pd
from pathlib import Path


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """
    Load and return the project-level YAML configuration.

    Args:
        config_path: Relative or absolute path to config.yaml.

    Returns:
        Parsed config as a nested dict.

    Raises:
        FileNotFoundError: If config file does not exist.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            "Make sure to run this from the project root."
        )
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# ─── Raw Data ─────────────────────────────────────────────────────────────────

def load_raw_data(config: dict) -> pd.DataFrame:
    """
    Load the raw transaction CSV into a DataFrame.

    Args:
        config: Loaded config dict containing ``data.raw_path``.

    Returns:
        Raw transactions DataFrame.

    Raises:
        FileNotFoundError: If the CSV does not exist.
    """
    raw_path = Path(config["data"]["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at '{raw_path}'. "
            "Run `python data/generate_data.py` first."
        )
    df = pd.read_csv(raw_path, parse_dates=["timestamp"], encoding="utf-8")
    print(f"[data_loader] Loaded {len(df):,} rows from '{raw_path}'")
    return df


# ─── Processed Data ───────────────────────────────────────────────────────────

def save_processed(df: pd.DataFrame, config: dict) -> None:
    """
    Persist a processed DataFrame to the configured processed path.

    Args:
        df: Processed DataFrame.
        config: Loaded config dict containing ``data.processed_path``.
    """
    processed_path = Path(config["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"[data_loader] Saved {len(df):,} processed rows to '{processed_path}'")


def load_processed_data(config: dict) -> pd.DataFrame:
    """
    Load the processed CSV into a DataFrame.

    Args:
        config: Loaded config dict containing ``data.processed_path``.

    Returns:
        Processed transactions DataFrame.
    """
    processed_path = Path(config["data"]["processed_path"])
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at '{processed_path}'. "
            "Run the training pipeline first."
        )
    df = pd.read_csv(processed_path, encoding="utf-8")
    print(f"[data_loader] Loaded {len(df):,} processed rows from '{processed_path}'")
    return df
