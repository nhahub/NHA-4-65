"""
target_encoder.py
-----------------
Target (mean) encoding for categorical AML features.

Why this replaces LabelEncoder
-------------------------------
LabelEncoder assigns arbitrary integers (ACH=0, Bitcoin=1, Cash=2 …).
XGBoost then interprets these as ORDERED — "lower integer = more laundering" —
which is meaningless and inflates the feature's importance artificially.

Target encoding replaces each category with its smoothed fraud rate from the
training set.  ACH → 0.746, Bitcoin → 0.038, Wire → 0.000, etc.  This:
  1. Removes the false ordinal relationship.
  2. Converts the feature into a calibrated fraud-rate prior.
  3. Reduces feature importance to reflect GENUINE signal strength.

Laplace (additive) smoothing prevents overfitting to rare categories:
    encoded = (n_fraud_in_cat + α) / (n_total_in_cat + α/global_rate)

where α = smoothing_alpha (default 1.0).

Leakage safety: fit() is called on training data only.  transform() maps
unseen categories to the global mean fraud rate — safe, conservative fallback.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AMLTargetEncoder:
    """
    Target encoder with Laplace smoothing for AML categorical features.

    Parameters
    ----------
    cols : list[str]
        Categorical columns to encode.
    smoothing_alpha : float
        Laplace smoothing strength.  Larger = stronger shrinkage toward the
        global mean.  1.0 is a good default for AML fraud rates (~0.1%).
    suffix : str
        Appended to column names for the encoded output  (default "_te").
        Setting to "" replaces in-place.

    Usage
    -----
    >>> enc = AMLTargetEncoder(cols=["payment_format", "payment_currency"])
    >>> train = enc.fit_transform(train_df, label_col="is_laundering")
    >>> val   = enc.transform(val_df)
    >>> test  = enc.transform(test_df)
    """

    def __init__(
        self,
        cols: Sequence[str],
        smoothing_alpha: float = 1.0,
        suffix: str = "_te",
    ) -> None:
        self.cols = list(cols)
        self.smoothing_alpha = smoothing_alpha
        self.suffix = suffix
        self._encoding_maps: dict[str, dict] = {}
        self._global_rate: float = 0.0
        self._fitted = False

    # ── public API ─────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame, label_col: str = "is_laundering") -> "AMLTargetEncoder":
        """Compute smoothed target rates from training data."""
        y = df[label_col].astype(float)
        self._global_rate = float(y.mean())
        alpha = self.smoothing_alpha

        for col in self.cols:
            if col not in df.columns:
                logger.warning("Column '%s' not in DataFrame — skipping.", col)
                continue

            stats = df.groupby(col)[label_col].agg(["sum", "count"])
            stats.columns = ["n_fraud", "n_total"]

            # Laplace-smoothed rate
            stats["encoded"] = (
                (stats["n_fraud"] + alpha * self._global_rate)
                / (stats["n_total"] + alpha)
            )
            self._encoding_maps[col] = stats["encoded"].to_dict()

            logger.info(
                "Target encoding '%s': %d categories  global_rate=%.4f",
                col, len(stats), self._global_rate,
            )
            for cat, rate in sorted(
                stats["encoded"].items(), key=lambda x: -x[1]
            )[:5]:
                logger.debug("  %s → %.4f", cat, rate)

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted encoding to df.  Unknown categories → global rate."""
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")
        df = df.copy()
        for col in self.cols:
            if col not in df.columns or col not in self._encoding_maps:
                continue
            out_col = col + self.suffix if self.suffix else col
            df[out_col] = (
                df[col]
                .map(self._encoding_maps[col])
                .fillna(self._global_rate)      # unseen category → global rate
                .astype(np.float32)
            )
        return df

    def fit_transform(
        self, df: pd.DataFrame, label_col: str = "is_laundering"
    ) -> pd.DataFrame:
        return self.fit(df, label_col).transform(df)

    # ── introspection ──────────────────────────────────────────────────────────

    def encoding_table(self, col: str) -> pd.DataFrame:
        """Return a DataFrame of category → encoded rate for inspection."""
        if col not in self._encoding_maps:
            raise KeyError(f"'{col}' not encoded.  Available: {list(self._encoding_maps)}")
        return (
            pd.Series(self._encoding_maps[col], name="target_rate")
            .sort_values(ascending=False)
            .rename_axis(col)
            .reset_index()
        )
