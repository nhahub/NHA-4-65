"""
splitter.py
-----------
Two data-splitting strategies for AML transaction datasets:

  1. **Temporal split** (recommended for production realism)
     Splits by timestamp, respecting the causal ordering of transactions.
     The paper (Altman et al., NeurIPS 2023) uses a 60/20/20 temporal split.

  2. **Stratified random split** (baseline comparison)
     Shuffles transactions and stratifies on the label.

Design note
-----------
With only ~10 days of data in HI-Small, the temporal split means the
train set covers the first ~6 days and the test set the last ~2 days.
This is realistic for a fraud-scoring deployment but shrinks the rare
class's absolute count in test.  The module prints a diagnostic table
to make this trade-off transparent.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    *,
    label_col: str = "is_laundering",
    ts_col: str = "timestamp",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split transactions by timestamp (no data leakage for time-series).

    The validation and test windows are contiguous and immediately follow
    the training window, matching the deployment scenario where a bank
    scores unseen batches of transactions in chronological order.

    Returns
    -------
    train_df, val_df, test_df
    """
    df_sorted = df.sort_values(ts_col).reset_index(drop=True)
    n = len(df_sorted)

    t1_idx = int(n * train_ratio)
    t2_idx = int(n * (train_ratio + val_ratio))

    train_df = df_sorted.iloc[:t1_idx].copy()
    val_df   = df_sorted.iloc[t1_idx:t2_idx].copy()
    test_df  = df_sorted.iloc[t2_idx:].copy()

    _log_split_stats(train_df, val_df, test_df, label_col, "TEMPORAL")
    return train_df, val_df, test_df


def random_split(
    df: pd.DataFrame,
    train_ratio: float = 0.72,
    val_ratio: float = 0.08,
    *,
    label_col: str = "is_laundering",
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified random split — preserves fraud rate across all three sets.

    Useful for comparing to the original notebook baseline.
    """
    y = df[label_col]

    train_df, test_df = train_test_split(
        df, test_size=1 - train_ratio, random_state=random_seed, stratify=y
    )
    relative_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        test_df,
        test_size=1 - relative_val,
        random_state=random_seed,
        stratify=test_df[label_col],
    )

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    _log_split_stats(train_df, val_df, test_df, label_col, "RANDOM")
    return train_df, val_df, test_df


def _log_split_stats(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    label_col: str,
    strategy: str,
) -> None:
    total = len(train) + len(val) + len(test)
    header = f"{'Split':10s}  {'N':>10s}  {'%Total':>8s}  {'FraudRate':>10s}  {'#Fraud':>8s}"
    logger.info("─" * 60)
    logger.info("Split strategy: %s", strategy)
    logger.info(header)
    for name, df in [("Train", train), ("Val", val), ("Test", test)]:
        n       = len(df)
        pct     = 100 * n / total
        fr      = df[label_col].mean() * 100
        n_fraud = df[label_col].sum()
        logger.info(f"  {name:8s}  {n:>10,d}  {pct:>7.1f}%  {fr:>9.4f}%  {n_fraud:>8,d}")
    logger.info("─" * 60)
