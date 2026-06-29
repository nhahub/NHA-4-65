"""
anomaly_features.py
-------------------
Unsupervised anomaly score using Isolation Forest.

Fitted on ALL training transactions (confirmed approach from Kaggle run).
Output: anomaly_score — sklearn's decision_function value.
  Higher = more normal (closer to dense regions).
  Lower  = more anomalous (outlier).

Note on sign convention: sklearn's decision_function is higher=more-normal.
We preserve this convention here to match the Kaggle training notebook and
keep SHAP interpretation consistent (negative anomaly_score = suspicious).
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

# payment_format excluded — its clustering pattern reflects format distribution,
# not genuine behavioural anomalies.
ANOMALY_FEATURES = [
    "amount_paid_log",
    "amount_received_log",
    "sender_fanout",
    "receiver_fanin",
    "sender_tx_count",
    "receiver_tx_count",
    "fanout_ratio",
    "fanin_ratio",
    "sender_avg_daily_tx",
    "sender_max_daily_tx",
]


class AnomalyScorer:
    """
    IsolationForest wrapper.  Fitted on ALL training transactions.

    Parameters
    ----------
    n_estimators : int
    contamination : float
        Expected fraction of anomalies.  0.001 = 0.1% matches the dataset
        fraud rate, so the IF threshold roughly separates fraud from normal.
    features : list[str] | None
        Override ANOMALY_FEATURES for ablation studies.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.001,
        random_state: int = 42,
        n_jobs: int = -1,
        features: list[str] | None = None,
    ) -> None:
        self.features: list[str] = features or ANOMALY_FEATURES
        self._fitted_features: list[str] = []   # set by fit()
        self._iso = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "AnomalyScorer":
        """Fit on all training transactions (not filtered to normals)."""
        available = [f for f in self.features if f in train_df.columns]
        if len(available) < len(self.features):
            missing = set(self.features) - set(available)
            logger.warning("AnomalyScorer: missing features %s — using available subset", missing)
        self._fitted_features = available
        logger.info("Fitting IsolationForest on %d training rows …", len(train_df))
        self._iso.fit(train_df[self._fitted_features])
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add anomaly_score column (higher = more normal)."""
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")
        df = df.copy()
        df["anomaly_score"] = self._iso.decision_function(df[self._fitted_features])
        return df

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)

    def score_summary(self, df: pd.DataFrame, label_col: str = "is_laundering") -> None:
        """Print separation statistics for diagnostic purposes."""
        fraud  = df.loc[df[label_col] == 1, "anomaly_score"].mean()
        normal = df.loc[df[label_col] == 0, "anomaly_score"].mean()
        print(f"  Normal mean anomaly_score: {normal:.4f}")
        print(f"  Fraud  mean anomaly_score: {fraud:.4f}")
        print(f"  Separation (normal−fraud): {normal - fraud:.4f}  (want > 0)")
