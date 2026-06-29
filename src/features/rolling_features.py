"""
rolling_features.py
-------------------
Point-in-time correct rolling/velocity features for MoniTrace.

Why these features matter
--------------------------
Static network features (total historical fanout, lifetime pair count) cannot
detect *burst* behaviour — the defining AML signal where an account that was
quiet for months suddenly transfers large amounts to many new counterparties
over 24-72 hours.  Rolling windows capture exactly this: deviations from an
account's own baseline within a recent time horizon.

Fit / transform contract
------------------------
``RollingFeatureTransformer`` follows the same sklearn-style API as the other
MoniTrace transformers:

  rft = RollingFeatureTransformer()
  train = rft.fit_transform(train_df)   # fits on training history
  val   = rft.transform(val_df)         # prepends training context, slices back
  test  = rft.transform(test_df)        # same

Point-in-time correctness
--------------------------
For training rows, each row only sees transactions that occurred *before* it
(``closed='left'`` on the rolling window — current row excluded).

For val/test rows, the transformer prepends the full training history before
computing windows, so each val/test row correctly sees all training
transactions that precede it in time, plus any earlier rows in the same split.

Features produced (10+ per sender, 2 per receiver)
-------------------------------------------------
sender_tx_count_1h       : # transactions sent in last 1 hour
sender_tx_count_6h       : # transactions sent in last 6 hours
sender_tx_count_1d       : # transactions sent in last 1 day
sender_tx_count_3d       : # transactions sent in last 3 days
sender_amount_sum_1h     : total log-amount sent in last 1 hour
sender_amount_sum_6h     : total log-amount sent in last 6 hours
sender_amount_sum_1d     : total log-amount sent in last 1 day
sender_amount_sum_3d     : total log-amount sent in last 3 days
sender_unique_recv_1h    : unique receivers contacted in last 1 hour
sender_unique_recv_6h    : unique receivers contacted in last 6 hours
sender_unique_recv_1d    : unique receivers contacted in last 1 day
sender_unique_recv_3d    : unique receivers contacted in last 3 days
sender_tx_velocity_ratio : ratio of 1-day to 3-day tx count (burst indicator)
receiver_tx_count_1d     : # transactions received in last 1 day
receiver_amount_sum_1d   : total log-amount received in last 1 day
sender_time_since_last_tx: seconds since sender's previous transaction
first_time_to_hub        : first sender→hub transfer where hub is high fan-in
sender_recent_reciprocal_3d: count of recent reverse transactions in last 3 days
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Rolling windows expressed as pandas offset strings
WINDOWS = {"1h": "1h", "6h": "6h", "1d": "1D", "3d": "3D"}

# Columns required to compute rolling features
_REQUIRED = {"timestamp", "sender_account", "receiver_account", "amount_paid_log"}


class RollingFeatureTransformer:
    """
    Point-in-time correct rolling aggregations per sender / receiver account.

    Parameters
    ----------
    windows : dict[str, str]
        Mapping of feature-name suffix → pandas offset string.
        Default: {"1h": "1h", "6h": "6h", "1d": "1D", "3d": "3D"}.
    """

    def __init__(self, windows: dict[str, str] | None = None) -> None:
        self._windows: dict[str, str] = windows or dict(WINDOWS)
        self._train_history: pd.DataFrame | None = None  # stored at fit time
        self._fitted: bool = False

    # ── public API ────────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame) -> "RollingFeatureTransformer":
        """
        Store training-period transaction history.

        No statistics are computed here — point-in-time correctness requires
        the full sorted context at transform time.
        """
        _check_required(train_df)
        # Store only the columns needed for rolling computation to minimise
        # memory.  Keep is_laundering if present so transforms can strip it.
        keep = list(_REQUIRED) + (
            ["amount_received_log"] if "amount_received_log" in train_df.columns else []
        )
        self._train_history = (
            train_df[[c for c in keep if c in train_df.columns]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        self._fitted = True
        logger.info(
            "RollingFeatureTransformer fitted on %d training rows "
            "(oldest: %s  newest: %s).",
            len(self._train_history),
            self._train_history["timestamp"].min(),
            self._train_history["timestamp"].max(),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling features to *df*.

        For val/test data the training history is prepended so each row has
        access to all prior context — then the output is sliced back to the
        original rows.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")

        _check_required(df)

        is_train_call = _is_same_period(df, self._train_history)

        df_original = df.copy()

        if is_train_call:
            # For the training split, compute rolling directly. Each row only
            # sees strictly earlier rows (closed='left'), and we preserve the
            # original row order via the saved index column.
            combined = df.sort_values("timestamp").reset_index()
            n_context = 0
            original_index_col = "index"
        else:
            # For val/test: prepend training history as context. Preserve the
            # original row indices for the validation/test split so we can
            # return features aligned to the input DataFrame order.
            df = df.reset_index()
            df["_original_index"] = df["index"]
            keep = [c for c in self._train_history.columns if c in df.columns]
            context = self._train_history[keep].copy()
            context["_original_index"] = np.nan
            combined = (
                pd.concat([context, df], ignore_index=True)
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            n_context = len(context)
            original_index_col = "_original_index"

        feats = _compute_rolling(combined, self._windows, self._train_history)
        logger.info(
            "RollingFeatureTransformer: added %d rolling features to %d rows "
            "(context rows prepended: %d).",
            feats.shape[1],
            len(df_original),
            n_context,
        )

        if is_train_call:
            feats.index = combined[original_index_col]
        else:
            valid_rows = combined[original_index_col].notna()
            feats = feats.loc[valid_rows].copy()
            feats.index = combined.loc[valid_rows, original_index_col].astype(int)

        result = df_original.join(feats, how="left")
        return result

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


# ── private helpers ───────────────────────────────────────────────────────────


def _check_required(df: pd.DataFrame) -> None:
    missing = _REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"RollingFeatureTransformer requires columns {_REQUIRED}. "
            f"Missing: {missing}."
        )


def _is_same_period(df: pd.DataFrame, history: pd.DataFrame) -> bool:
    """Return True when df IS the training split (i.e. this is the train call).
    Uses size comparison to avoid timestamp-tie misclassification: when the
    last training row and first val row share the same timestamp, the old
    timestamp check incorrectly treated val as a training call, giving val
    zero context rows and wrong rolling features.
    """
    if history is None:
        return False
    return len(df) == len(history)


def _compute_rolling(
    combined: pd.DataFrame,
    windows: dict[str, str],
    train_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute all rolling features over a time-sorted DataFrame.

    Uses ``pandas.core.resample``-style groupby rolling with a time offset so
    the window is defined in wall-clock time, not row count.  ``closed='left'``
    excludes the current row (point-in-time correctness).

    Burst / structuring features added
    -----------------------------------
    sender_time_since_last_tx  : seconds since sender's previous transaction
                                 (0 for first-ever transaction)
    first_time_to_hub          : 1 if this is the sender's first interaction
                                 with a receiver that already has high fan-in
                                 (top 10% of receiver_fanin in training data)
    """
    combined = combined.sort_values("timestamp").copy()

    feature_frames: list[pd.DataFrame] = []

    # ── sender features ───────────────────────────────────────────────────────
    sender_feats = _rolling_sender_features(
        combined,
        "sender_account",
        "receiver_account",
        "timestamp",
        "amount_paid_log",
        windows,
    )
    feature_frames.append(sender_feats)

    # ── receiver features (1-day only — most operationally relevant) ──────────
    recv_feats = _rolling_receiver_features(
        combined,
        "receiver_account",
        "timestamp",
        "amount_paid_log",
    )
    feature_frames.append(recv_feats)

    all_feats = pd.concat(feature_frames, axis=1)

    # ── burst ratio: 1-day / 3-day tx count (using the largest short window) ─
    # The largest window in the config is now "3D" instead of "7D".
    # We use the 1D and 3D counts to compute a burst indicator.
    if "sender_tx_count_1d" in all_feats.columns and "sender_tx_count_3d" in all_feats.columns:
        all_feats["sender_tx_velocity_ratio"] = (
            all_feats["sender_tx_count_1d"]
            / (all_feats["sender_tx_count_3d"] + 1)
        ).astype(np.float32)

    # ── sender_time_since_last_tx ────────────────────────────────────────────
    all_feats["sender_time_since_last_tx"] = _time_since_last_per_account(
        combined, "sender_account", "timestamp"
    ).astype(np.float32)

    # ── first_time_to_hub ────────────────────────────────────────────────────
    # A "hub" is a receiver that appears in many transactions (top 10% by count).
    # Uses receiver transaction count as proxy since receiver_fanin is not
    # stored in _train_history. Vectorised — no iterrows.
    recv_counts = combined.groupby("receiver_account")["timestamp"].transform("count")
    hub_threshold = recv_counts.quantile(0.90)
    hub_condition = recv_counts >= hub_threshold
    all_feats["first_time_to_hub"] = _first_time_to_target_vectorised(
        combined,
        "sender_account",
        "receiver_account",
        condition=hub_condition,
    ).astype(np.int8)

    all_feats["sender_recent_reciprocal_3d"] = _reverse_edge_cycle_count(
        combined,
        "sender_account",
        "receiver_account",
        "timestamp",
        pd.Timedelta("3D"),
    ).astype(np.int32)

    return all_feats.fillna(0)


# ── vectorised rolling aggregation primitives ─────────────────────────────────


def _rolling_count_per_account(
    df: pd.DataFrame,
    account_col: str,
    ts_col: str,
    window: pd.Timedelta,
) -> pd.Series:
    """
    For each row i, count rows with the same account where
    ts_col in [ts[i] - window, ts[i]).  O(N log N) via searchsorted.
    """
    result = np.zeros(len(df), dtype=np.int32)

    for acct, grp in df.groupby(account_col, sort=False):
        idx = grp.index
        ts_grp = grp[ts_col].values
        # For each transaction in this account group, count earlier ones
        # within the window using searchsorted on the sorted group timestamps.
        sorted_ts = np.sort(ts_grp)
        lo_bound = ts_grp - np.timedelta64(int(window.total_seconds() * 1e9), "ns")
        lo_pos = np.searchsorted(sorted_ts, lo_bound, side="left")
        hi_pos = np.searchsorted(sorted_ts, ts_grp, side="left")  # exclude self
        result[idx] = hi_pos - lo_pos

    return pd.Series(result, index=df.index, name="count")


def _rolling_sum_per_account(
    df: pd.DataFrame,
    account_col: str,
    ts_col: str,
    value_col: str,
    window: pd.Timedelta,
) -> pd.Series:
    """Sum of *value_col* within the rolling window (excludes current row)."""
    result = np.zeros(len(df), dtype=np.float32)

    for acct, grp in df.groupby(account_col, sort=False):
        idx = grp.index
        ts_grp = grp[ts_col].values
        val_grp = grp[value_col].values

        sort_order = np.argsort(ts_grp)
        sorted_ts = ts_grp[sort_order]
        sorted_val = val_grp[sort_order]
        cumsum = np.concatenate([[0.0], np.cumsum(sorted_val)])

        lo_bound = ts_grp - np.timedelta64(int(window.total_seconds() * 1e9), "ns")
        lo_pos = np.searchsorted(sorted_ts, lo_bound, side="left")
        hi_pos = np.searchsorted(sorted_ts, ts_grp, side="left")
        result[idx] = cumsum[hi_pos] - cumsum[lo_pos]

    return pd.Series(result, index=df.index, name="sum")


def _rolling_nunique_per_account(
    df: pd.DataFrame,
    account_col: str,
    target_col: str,
    ts_col: str,
    window: pd.Timedelta,
) -> pd.Series:
    """
    Number of unique values in *target_col* within the rolling window
    (excludes current row).  Uses a sliding set — O(N log N) amortised.
    """
    result = np.zeros(len(df), dtype=np.int32)

    for acct, grp in df.groupby(account_col, sort=False):
        grp_sorted = grp.sort_values(ts_col)
        idx_sorted = grp_sorted.index.tolist()
        ts_arr = grp_sorted[ts_col].tolist()
        tgt_arr = grp_sorted[target_col].tolist()

        window_ns = int(window.total_seconds() * 1e9)
        left = 0
        window_set: dict = {}

        for right, (row_idx, ts_r, tgt_r) in enumerate(
            zip(idx_sorted, ts_arr, tgt_arr)
        ):
            # Evict rows that have fallen outside the left edge
            ts_r_ns = ts_r.value  # pandas Timestamp.value = ns since epoch
            while left < right:
                ts_l = ts_arr[left]
                if ts_r_ns - ts_l.value >= window_ns:
                    evict = tgt_arr[left]
                    window_set[evict] = window_set.get(evict, 0) - 1
                    if window_set[evict] == 0:
                        del window_set[evict]
                    left += 1
                else:
                    break
            # Count unique in window (left..right-1, exclude self)
            result[row_idx] = len(window_set)
            # Add current row to window for future rows
            window_set[tgt_r] = window_set.get(tgt_r, 0) + 1

    return pd.Series(result, index=df.index, name="nunique")


def _rolling_sender_features(
    df: pd.DataFrame,
    sender_col: str,
    receiver_col: str,
    ts_col: str,
    amount_col: str,
    windows: dict[str, str],
) -> pd.DataFrame:
    """Compute sender rolling counts, sums, and unique receiver counts efficiently."""
    result: dict[str, np.ndarray] = {}
    suffixes = list(windows.keys())
    tds = [pd.Timedelta(offset) for offset in windows.values()]
    window_ns = [int(td.total_seconds() * 1e9) for td in tds]

    for suffix in suffixes:
        result[f"sender_tx_count_{suffix}"] = np.zeros(len(df), dtype=np.int32)
        result[f"sender_amount_sum_{suffix}"] = np.zeros(len(df), dtype=np.float32)
        result[f"sender_unique_recv_{suffix}"] = np.zeros(len(df), dtype=np.int32)

    for acct, grp in df.groupby(sender_col, sort=False):
        idx = grp.index.to_numpy()
        ts_grp = grp[ts_col].to_numpy()
        amt_grp = grp[amount_col].to_numpy(dtype=np.float64)
        recv_grp = grp[receiver_col].to_numpy(dtype=object)

        sort_order = np.argsort(ts_grp)
        sorted_idx = idx[sort_order]
        sorted_ts = ts_grp[sort_order]
        sorted_amt = amt_grp[sort_order]
        sorted_recv = recv_grp[sort_order]

        cumsum_amt = np.concatenate([[0.0], np.cumsum(sorted_amt, dtype=np.float64)])
        hi_pos = np.arange(len(sorted_ts), dtype=np.int64)

        for suffix, td in zip(suffixes, tds):
            lo_bound = sorted_ts - td
            lo_pos = np.searchsorted(sorted_ts, lo_bound, side="left")
            counts = hi_pos - lo_pos
            sums = cumsum_amt[hi_pos] - cumsum_amt[lo_pos]
            result[f"sender_tx_count_{suffix}"][sorted_idx] = counts
            result[f"sender_amount_sum_{suffix}"][sorted_idx] = sums.astype(np.float32)

        sorted_ts_ns = sorted_ts.astype("datetime64[ns]").astype(np.int64)
        left = [0] * len(window_ns)
        histograms = [dict() for _ in window_ns]
        unique_counts = np.zeros((len(sorted_ts), len(window_ns)), dtype=np.int32)

        for right in range(len(sorted_ts)):
            right_ts = sorted_ts_ns[right]
            receiver = sorted_recv[right]

            for j, window_size in enumerate(window_ns):
                while left[j] < right and right_ts - sorted_ts_ns[left[j]] >= window_size:
                    old_receiver = sorted_recv[left[j]]
                    histograms[j][old_receiver] -= 1
                    if histograms[j][old_receiver] == 0:
                        del histograms[j][old_receiver]
                    left[j] += 1
                unique_counts[right, j] = len(histograms[j])

            for j in range(len(window_ns)):
                histograms[j][receiver] = histograms[j].get(receiver, 0) + 1

        for j, suffix in enumerate(suffixes):
            result[f"sender_unique_recv_{suffix}"][sorted_idx] = unique_counts[:, j]

    return pd.DataFrame(result, index=df.index)


def _rolling_receiver_features(
    df: pd.DataFrame,
    receiver_col: str,
    ts_col: str,
    amount_col: str,
) -> pd.DataFrame:
    """Compute receiver 1-day rolling count and amount sum."""
    result = {
        "receiver_tx_count_1d": np.zeros(len(df), dtype=np.int32),
        "receiver_amount_sum_1d": np.zeros(len(df), dtype=np.float32),
    }

    td = pd.Timedelta("1D")

    for acct, grp in df.groupby(receiver_col, sort=False):
        idx = grp.index.to_numpy()
        ts_grp = grp[ts_col].to_numpy()
        amt_grp = grp[amount_col].to_numpy(dtype=np.float64)

        sort_order = np.argsort(ts_grp)
        sorted_idx = idx[sort_order]
        sorted_ts = ts_grp[sort_order]
        sorted_amt = amt_grp[sort_order]

        lo_bound = sorted_ts - td
        lo_pos = np.searchsorted(sorted_ts, lo_bound, side="left")
        counts = np.arange(len(sorted_ts), dtype=np.int32) - lo_pos
        cumsum_amt = np.concatenate([[0.0], np.cumsum(sorted_amt, dtype=np.float64)])
        sums = cumsum_amt[np.arange(len(sorted_ts), dtype=np.int64)] - cumsum_amt[lo_pos]

        result["receiver_tx_count_1d"][sorted_idx] = counts
        result["receiver_amount_sum_1d"][sorted_idx] = sums.astype(np.float32)

    return pd.DataFrame(result, index=df.index)


def _time_since_last_per_account(
    df: pd.DataFrame,
    account_col: str,
    ts_col: str,
) -> pd.Series:
    """
    For each row, compute seconds since the same account's previous transaction.
    Returns 0 for the first transaction of each account.
    O(N log N) via groupby + diff.
    """
    result = np.zeros(len(df), dtype=np.float32)
    
    for acct, grp in df.groupby(account_col, sort=False):
        grp_sorted = grp.sort_values(ts_col)
        ts_values = grp_sorted[ts_col].values
        if len(ts_values) > 1:
            diffs = (ts_values[1:] - ts_values[:-1]).astype('timedelta64[s]').astype(np.float32)
            result[grp_sorted.index[1:]] = diffs
        # First transaction gets 0 (already initialized)
    
    return pd.Series(result, index=df.index, name="time_since_last_tx")


def _reverse_edge_cycle_count(
    df: pd.DataFrame,
    sender_col: str,
    receiver_col: str,
    ts_col: str,
    window: pd.Timedelta,
) -> pd.Series:
    """
    Approximate recent cycle participation via reverse-edge history.

    For each transaction, count prior transactions in the reverse direction
    (receiver -> sender) within the recent window. This is a lightweight,
    temporal approximation of short-cycle behavior without full graph traversal.
    """
    df = df.copy()
    df["_pair_key"] = (
        df[sender_col].astype(str) + "||" + df[receiver_col].astype(str)
    )
    df["_reverse_key"] = (
        df[receiver_col].astype(str) + "||" + df[sender_col].astype(str)
    )
    df["_ts"] = df[ts_col].values

    timestamps_by_pair: dict[str, np.ndarray] = {}
    for pair, grp in df.groupby("_pair_key", sort=False):
        timestamps_by_pair[pair] = np.sort(grp["_ts"].values)

    result = np.zeros(len(df), dtype=np.int32)
    window_ns = np.timedelta64(int(window.total_seconds() * 1e9), "ns")

    for idx, (rev_key, ts_value) in enumerate(zip(df["_reverse_key"].values, df["_ts"].values)):
        ts_arr = timestamps_by_pair.get(rev_key)
        if ts_arr is None:
            continue
        ts_value = np.datetime64(ts_value)
        lo = ts_value - window_ns
        result[idx] = np.searchsorted(ts_arr, ts_value, side="left") - np.searchsorted(ts_arr, lo, side="left")

    return pd.Series(result, index=df.index, name="sender_recent_reciprocal_3d")


def _first_time_to_target(
    df: pd.DataFrame,
    account_col: str,
    target_col: str,
    condition: pd.Series,
) -> pd.Series:
    # SUPERSEDED — _first_time_to_target_vectorised is the active implementation.
    """
    For each row, check if this is the account's first interaction with a target
    that satisfies the given condition (e.g., receiver_fanin >= 90th percentile).
    
    Returns 1 if:
    - The target satisfies the condition AND
    - This is the first time this account interacts with this specific target
    
    O(N) via groupby + cumcount.
    """
    result = np.zeros(len(df), dtype=np.int8)
    
    # Track seen (account, target) pairs
    seen_pairs = set()
    
    # Process in timestamp order for temporal correctness
    df_sorted = df.sort_values("timestamp")
    
    for _, row in df_sorted.iterrows():
        account = row[account_col]
        target = row[target_col]
        pair = (account, target)
        
        if condition.loc[row.name] and pair not in seen_pairs:
            result[row.name] = 1
            seen_pairs.add(pair)
    
    return pd.Series(result, index=df.index, name="first_time_to_target")


def _first_time_to_target_legacy(
    df: pd.DataFrame,
    account_col: str,
    target_col: str,
    condition: pd.Series,
) -> pd.Series:
    # SUPERSEDED — _first_time_to_target_vectorised is the active implementation.
    # [keep the entire original function body here, unchanged]
    result = np.zeros(len(df), dtype=np.int8)
    
    # Track seen (account, target) pairs
    seen_pairs = set()
    
    # Process in timestamp order for temporal correctness
    df_sorted = df.sort_values("timestamp")
    
    for _, row in df_sorted.iterrows():
        account = row[account_col]
        target = row[target_col]
        pair = (account, target)
        
        if condition.loc[row.name] and pair not in seen_pairs:
            result[row.name] = 1
            seen_pairs.add(pair)
    
    return pd.Series(result, index=df.index, name="first_time_to_target")


def _first_time_to_target_vectorised(
    df: pd.DataFrame,
    account_col: str,
    target_col: str,
    condition: pd.Series,
) -> pd.Series:
    """
    Vectorised replacement: 1 if this is the first time this account
    interacts with this target AND target satisfies the condition.
    O(N log N) via groupby cumcount — replaces the O(N) iterrows version.
    """
    result = np.zeros(len(df), dtype=np.int8)
    mask = condition.reindex(df.index, fill_value=False).values
    pair_key = df[account_col].astype(str) + "||" + df[target_col].astype(str)
    df_tmp = df.assign(_pair=pair_key).sort_values("timestamp")
    cumcount = df_tmp.groupby("_pair").cumcount().reindex(df.index)
    result[(mask) & (cumcount == 0)] = 1
    return pd.Series(result, index=df.index)
