"""
time_features.py
----------------
Temporal feature construction for AML transaction data.

All functions are stateless — they derive features purely from the
transaction's own timestamp.  No leakage risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """
    Add temporal features and their cyclical encodings to *df*.

    Features added
    --------------
    hour            : 0–23
    day_of_week     : 0=Mon … 6=Sun
    day_of_month    : 1–31
    is_weekend      : 1 if Sat/Sun
    hour_sin/cos    : cyclical hour encoding
    dow_sin/cos     : cyclical day-of-week encoding
    """
    ts = df[ts_col]

    df = df.copy()
    df["hour"]         = ts.dt.hour
    df["day_of_week"]  = ts.dt.dayofweek
    df["day_of_month"] = ts.dt.day
    df["is_weekend"]   = ts.dt.dayofweek.isin([5, 6]).astype(np.int8)

    # ── cyclical encoding keeps temporal continuity ──────────────────────────
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df
