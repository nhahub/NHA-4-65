"""
loader.py
---------
Handles raw CSV ingestion, schema normalization, basic validation,
and log-transformation of amount columns.

All functions are pure (no side effects) and return a DataFrame.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── canonical column mapping ────────────────────────────────────────────────
RENAME_MAP = {
    "Timestamp":          "timestamp",
    "From Bank":          "from_bank",
    "Account":            "sender_account",
    "To Bank":            "to_bank",
    "Account.1":          "receiver_account",
    "Amount Received":    "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid":        "amount_paid",
    "Payment Currency":   "payment_currency",
    "Payment Format":     "payment_format",
    "Is Laundering":      "is_laundering",
}


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the IBM AMLworld HI-Small CSV and apply minimal schema fixes."""
    path = Path(path)
    logger.info("Loading raw data from %s", path)

    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d columns", len(df), df.shape[1])

    # ── rename columns ───────────────────────────────────────────────────────
    df = df.rename(columns=RENAME_MAP)

    # ── parse timestamp ──────────────────────────────────────────────────────
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # ── drop exact duplicates ────────────────────────────────────────────────
    n_before = len(df)
    df = df.drop_duplicates()
    dropped = n_before - len(df)
    if dropped:
        logger.warning("Dropped %d duplicate rows", dropped)

    # ── validate amounts ─────────────────────────────────────────────────────
    _validate_amounts(df)

    # ── log-transform amounts ─────────────────────────────────────────────────
    df["amount_paid_log"]     = np.log1p(df["amount_paid"])
    df["amount_received_log"] = np.log1p(df["amount_received"])
    df = df.drop(columns=["amount_paid", "amount_received"])

    logger.info(
        "Cleaned shape: %s  |  Fraud rate: %.4f%%",
        df.shape,
        df["is_laundering"].mean() * 100,
    )
    return df


def _validate_amounts(df: pd.DataFrame) -> None:
    """Raise or warn on suspicious amount values."""
    for col in ("amount_paid", "amount_received"):
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not found.")
        neg = (df[col] < 0).sum()
        if neg:
            raise ValueError(f"Column '{col}' contains {neg} negative values.")
        null = df[col].isnull().sum()
        if null:
            logger.warning("Column '%s' has %d null values.", col, null)


def load_processed(path: str | Path) -> pd.DataFrame:
    """Load a previously saved parquet file."""
    return pd.read_parquet(Path(path))
