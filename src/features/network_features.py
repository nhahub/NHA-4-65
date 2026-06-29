"""
network_features.py
-------------------
All transaction-network and entity features for MoniTrace.

Two transformers:
  EntityFeatureTransformer   — frequency and co-occurrence stats per account/bank
  NetworkFeatureTransformer  — graph-theoretic fan-in/out, pair counts, velocity

Both follow the same fit-on-train / transform-any-split contract so
no statistics from validation or test ever contaminate the training set.

Feature reference (confirmed from Kaggle training run, PR-AUC=0.479)
---------------------------------------------------------------------
Entity features  : sender_freq, receiver_freq, from_bank_freq, to_bank_freq,
                   bank_pair_freq, currency_mismatch
Network features : sender_fanout, receiver_fanin, sender_tx_count,
                   sender_avg_amount, sender_std_amount, receiver_tx_count,
                   receiver_avg_amount, pair_count, fanout_ratio, fanin_ratio,
                   amount_deviation, is_structured, sender_avg_daily_tx,
                   sender_max_daily_tx
Interaction flags: is_first_time_pair, cross_bank, amount_log_ratio,
                   is_business_hours, first_time_high_fanout,
                   first_time_large_amount, cross_boundary_amount,
                   high_deviation_first_time
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Entity Feature Transformer
# ─────────────────────────────────────────────────────────────────────────────

class EntityFeatureTransformer:
    """
    Frequency-based features per account/bank, fitted on training data only.

    Features added
    --------------
    sender_freq    — how often this sender appears in the training set
    receiver_freq  — how often this receiver appears
    from_bank_freq — transaction volume from this bank
    to_bank_freq   — transaction volume to this bank
    bank_pair_freq — transaction volume on this (from_bank, to_bank) pair
    currency_mismatch — payment_currency != receiving_currency  (no leakage:
                        stateless per-row computation)
    """

    def __init__(self) -> None:
        self._sender_freq:    pd.Series | None = None
        self._receiver_freq:  pd.Series | None = None
        self._from_bank_freq: pd.Series | None = None
        self._to_bank_freq:   pd.Series | None = None
        self._bank_pair_freq: pd.Series | None = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "EntityFeatureTransformer":
        logger.info("Fitting EntityFeatureTransformer on %d rows …", len(df))
        self._sender_freq    = df["sender_account"].value_counts()
        self._receiver_freq  = df["receiver_account"].value_counts()
        self._from_bank_freq = df["from_bank"].value_counts()
        self._to_bank_freq   = df["to_bank"].value_counts()
        pair_key             = df["from_bank"].astype(str) + "_" + df["to_bank"].astype(str)
        self._bank_pair_freq = pair_key.value_counts()
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")
        df = df.copy()
        df["sender_freq"]    = df["sender_account"].map(self._sender_freq).fillna(1)
        df["receiver_freq"]  = df["receiver_account"].map(self._receiver_freq).fillna(1)
        df["from_bank_freq"] = df["from_bank"].map(self._from_bank_freq).fillna(1)
        df["to_bank_freq"]   = df["to_bank"].map(self._to_bank_freq).fillna(1)
        pair_key             = df["from_bank"].astype(str) + "_" + df["to_bank"].astype(str)
        df["bank_pair_freq"] = pair_key.map(self._bank_pair_freq).fillna(1)
        if "payment_currency" in df.columns and "receiving_currency" in df.columns:
            df["currency_mismatch"] = (
                df["payment_currency"] != df["receiving_currency"]
            ).astype(np.int8)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ─────────────────────────────────────────────────────────────────────────────
# Network Feature Transformer
# ─────────────────────────────────────────────────────────────────────────────

class NetworkFeatureTransformer:
    """
    Graph-theoretic statistics fitted on training data.

    Usage
    -----
    >>> nft = NetworkFeatureTransformer()
    >>> train = nft.fit_transform(train_df)
    >>> val   = nft.transform(val_df)
    >>> test  = nft.transform(test_df)
    """

    def __init__(self) -> None:
        self._stats: dict = {}
        self._sender_daily: dict = {}
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "NetworkFeatureTransformer":
        logger.info("Fitting NetworkFeatureTransformer on %d rows …", len(df))
        self._stats        = _compute_stats(df)
        self._sender_daily = _compute_velocity(df)
        self._fitted       = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")
        df = _apply_features(df, self._stats, self._sender_daily)
        df = _add_flags(df)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ─────────────────────────────────────────────────────────────────────────────
# Stateless per-row flags
# ─────────────────────────────────────────────────────────────────────────────

def _add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Zero-leakage per-row flags and interaction features."""
    df = df.copy()

    if "from_bank" in df.columns and "to_bank" in df.columns:
        df["cross_bank"] = (df["from_bank"] != df["to_bank"]).astype(np.int8)

    if "amount_paid_log" in df.columns and "amount_received_log" in df.columns:
        df["amount_log_ratio"] = np.abs(
            df["amount_paid_log"] - df["amount_received_log"]
        ).astype(np.float32)

    if "hour" in df.columns and "day_of_week" in df.columns:
        df["is_business_hours"] = (
            (df["day_of_week"] < 5) & (df["hour"] >= 9) & (df["hour"] <= 17)
        ).astype(np.int8)

    if "is_first_time_pair" in df.columns:
        df["first_time_high_fanout"]    = (df["is_first_time_pair"] * df.get("sender_fanout", 1)).astype(np.float32)
        df["first_time_large_amount"]   = (df["is_first_time_pair"] * df["amount_paid_log"]).astype(np.float32)
        df["high_deviation_first_time"] = (df["is_first_time_pair"] * df.get("amount_deviation", 0)).astype(np.float32)

    if "cross_bank" in df.columns and "currency_mismatch" in df.columns:
        df["cross_boundary_amount"] = (
            df["cross_bank"].astype(float) *
            df["currency_mismatch"].astype(float) *
            df["amount_paid_log"]
        ).astype(np.float32)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Internals
# ─────────────────────────────────────────────────────────────────────────────

def _compute_velocity(df: pd.DataFrame) -> dict:
    daily = df.groupby(["sender_account", df["timestamp"].dt.date]).size()
    return {
        "sender_avg_daily_tx": daily.groupby("sender_account").mean(),
        "sender_max_daily_tx": daily.groupby("sender_account").max(),
    }


def _compute_stats(df: pd.DataFrame) -> dict:
    """
    Compute network statistics from training data.
    
    Includes cycle approximation via pair_counts for reverse-edge detection.
    """
    df = df.sort_values("timestamp")
    stats = {
        "sender_fanout":       df.groupby("sender_account")["receiver_account"].nunique(),
        "receiver_fanin":      df.groupby("receiver_account")["sender_account"].nunique(),
        "sender_tx_count":     df.groupby("sender_account")["amount_paid_log"].count(),
        "sender_avg_amount":   df.groupby("sender_account")["amount_paid_log"].mean(),
        "sender_std_amount":   df.groupby("sender_account")["amount_paid_log"].std().fillna(0),
        "receiver_tx_count":   df.groupby("receiver_account")["amount_received_log"].count(),
        "receiver_avg_amount": df.groupby("receiver_account")["amount_received_log"].mean(),
        "pair_count":          df.groupby(["sender_account", "receiver_account"]).size(),
    }
    
    # ── Cycle approximation: reverse edge counts ─────────────────────────────
    # A "cycle" in transaction graphs is when A→B and later B→A.
    # We precompute for each account, how many times they've received from
    # each sender (for the sender's perspective) and vice versa.
    # This is a lightweight O(N) approximation — no full graph traversal.
    
    # For each (sender, receiver) pair, count historical transactions
    pair_counts = df.groupby(["sender_account", "receiver_account"]).size()
    
    # Build reverse-edge lookup: for sender S talking to receiver R,
    # sender_reverse_edge_count = how many times R has sent to S historically
    # We need to look up pair_counts[(R, S)] for each (S, R) pair
    stats["pair_counts"] = pair_counts  # Store for reverse edge lookup
    
    return stats


def _apply_features(df: pd.DataFrame, stats: dict, daily: dict) -> pd.DataFrame:
    df = df.copy()

    df["sender_fanout"]       = df["sender_account"].map(stats["sender_fanout"]).fillna(1)
    df["receiver_fanin"]      = df["receiver_account"].map(stats["receiver_fanin"]).fillna(1)
    df["sender_tx_count"]     = df["sender_account"].map(stats["sender_tx_count"]).fillna(1)
    df["sender_avg_amount"]   = df["sender_account"].map(stats["sender_avg_amount"]).fillna(0)
    df["sender_std_amount"]   = df["sender_account"].map(stats["sender_std_amount"]).fillna(0)
    df["receiver_tx_count"]   = df["receiver_account"].map(stats["receiver_tx_count"]).fillna(1)
    df["receiver_avg_amount"] = df["receiver_account"].map(stats["receiver_avg_amount"]).fillna(0)

    pair_idx     = pd.MultiIndex.from_arrays([df["sender_account"], df["receiver_account"]])
    df["pair_count"]        = pair_idx.map(stats["pair_count"]).fillna(0).astype(float)
    df["is_first_time_pair"] = (df["pair_count"] == 0).astype(np.int8)

    df["sender_avg_daily_tx"] = df["sender_account"].map(daily["sender_avg_daily_tx"]).fillna(1)
    df["sender_max_daily_tx"] = df["sender_account"].map(daily["sender_max_daily_tx"]).fillna(1)

    df["fanout_ratio"]    = df["sender_fanout"]  / (df["sender_tx_count"]  + 1)
    df["fanin_ratio"]     = df["receiver_fanin"] / (df["receiver_tx_count"] + 1)
    df["amount_deviation"] = (
        np.abs(df["amount_paid_log"] - df["sender_avg_amount"])
        / (df["sender_std_amount"] + 1)
    )
    df["is_structured"] = (
        (df["amount_paid_log"] >= np.log1p(8_000)) &
        (df["amount_paid_log"] <  np.log1p(10_000))
    ).astype(np.int8)

    # ── Cycle approximation: reverse edge counts ─────────────────────────────
    # Lightweight O(N) cycle detection using precomputed pair counts.
    # sender_reverse_edge_count: how many times has the receiver previously
    # sent money to this sender? (i.e., reverse direction of current edge)
    # This captures "payback" patterns common in layering schemes.
    pair_counts = stats.get("pair_counts")
    if pair_counts is not None:
        # Build reverse pairs: (receiver, sender) -> count
        reverse_idx = pd.MultiIndex.from_arrays([df["receiver_account"], df["sender_account"]])
        df["sender_reverse_edge_count"] = (
            reverse_idx.map(pair_counts).fillna(0).astype(np.int32)
        )
        # receiver_reverse_edge_count: for transaction A→B, how many times has
        # A previously sent to B (forward pair repetition count)?
        # Different signal from sender_reverse_edge_count which measures B→A flow.
        forward_idx = pd.MultiIndex.from_arrays(
            [df["sender_account"], df["receiver_account"]]
        )
        df["receiver_reverse_edge_count"] = (
            forward_idx.map(pair_counts).fillna(0).astype(np.int32)
        )
    else:
        df["sender_reverse_edge_count"] = 0
        df["receiver_reverse_edge_count"] = 0

    return df
