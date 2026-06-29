"""
trainer.py
----------
XGBoost AML classifier for MoniTrace.

Design
------
- AMLTargetEncoder for categorical features (payment_format, payment_currency,
  receiving_currency) — replaces LabelEncoder to avoid false ordinal relationships.
- Validation threshold tuning is preferred over Platt calibration because
  AML focuses on PR-AUC + Recall, not perfectly calibrated probabilities.
- Stable feature column tracking: _train_feature_cols frozen at fit() time
  and used to reindex inference data — no silent column-order bugs.
- Optional scale_pos_weight tuning over a configurable candidate list.

Hyperparameters (tuned for recall/PR-AUC at 0.1% fraud)
---------------------------------------------------------
max_depth=8          — enough depth for the full feature interaction space
min_child_weight=10  — allows strong fraud leaf specialization
learning_rate=0.03   — matches strong Kaggle baseline
scale_pos_weight     — natural class ratio × recall_bias_multiplier, OR
                       tuned from candidates [1, 5, 10, 15, 25, 50]

scale_pos_weight tuning modes
------------------------------
- recall_bias_multiplier=1.0  → natural class ratio (balanced/F1-oriented)
- recall_bias_multiplier=1.5  → recommended for high-recall compliance mode
- recall_bias_multiplier=2.0  → aggressive compliance mode (max recall)
- scale_pos_weight_tuning=true → overrides recall_bias_multiplier; searches
  candidates on validation PR-AUC (paper-aligned approach)
"""

from __future__ import annotations

import logging
import pickle
import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)

# Raw columns always removed before building the feature matrix.
DROP_COLS = [
    "timestamp",
    "sender_account",
    "receiver_account",
    "from_bank",
    "to_bank",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "is_laundering",
]

# Categorical columns to target-encode (replaces LabelEncoder).
TARGET_ENCODE_COLS = ["payment_format", "payment_currency", "receiving_currency"]


class AMLTrainer:
    """
    Leakage-free XGBoost AML classifier.

    Parameters
    ----------
    params : dict, optional
        Hyperparameter overrides forwarded to XGBClassifier.

    recall_bias_multiplier : float
        Multiplies natural scale_pos_weight.

        1.0 → natural ratio (more precision-heavy, F1-oriented)
        1.5 → recommended balanced AML setup (high-recall compliance mode)
        2.0 → compliance-first deployments (maximum recall)

    scale_pos_weight_tuning : bool
        If True, search a small paper-aligned candidate set on validation PR-AUC
        rather than using the natural ratio × recall_bias_multiplier.

    scale_pos_weight_candidates : list[float] | None
        Candidate weights to search when tuning is enabled. This is a small,
        conservative range around the natural imbalance ratio.

    use_target_encoder : bool
        If True, use AMLTargetEncoder for categorical columns instead of
        LabelEncoder. Default: True (paper-aligned, avoids false ordinality).

    mlflow_experiment : str | None
        MLflow experiment name. None = skip tracking.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        recall_bias_multiplier: float = 1.0,
        scale_pos_weight_tuning: bool = False,
        scale_pos_weight_candidates: list[float] | None = None,
        use_target_encoder: bool = True,
        mlflow_experiment: str | None = None,
    ) -> None:
        self._params = params or {}
        self.recall_bias_multiplier = recall_bias_multiplier
        self.scale_pos_weight_tuning = scale_pos_weight_tuning
        self.scale_pos_weight_candidates = scale_pos_weight_candidates or [1, 5, 10, 15, 25, 50]
        self.use_target_encoder = use_target_encoder
        self.mlflow_experiment = mlflow_experiment

        self._target_encoder = None  # AMLTargetEncoder for categoricals
        self._model = None  # XGBClassifier

        self._train_feature_cols: list[str] = []

        self.train_time_s: float = 0.0
        self.infer_time_s: float = 0.0
        self.scale_pos_weight_used: float = 0.0
        self.best_val_pr_auc: float = 0.0

    @property
    def model_name(self) -> str:
        return "XGBoost AML Classifier"

    @property
    def model(self):
        return self._model

    # =========================================================
    # FIT
    # =========================================================

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        label_col: str = "is_laundering",
        objective: str = "binary:logistic",
    ) -> "AMLTrainer":
        from xgboost import XGBClassifier

        # Use shallow copies and avoid full deep copies to reduce peak memory use.
        train_df = train_df.copy(deep=False)
        val_df = val_df.copy(deep=False)

        # -----------------------------------------------------
        # Target Encoding for categorical columns
        # -----------------------------------------------------
        if self.use_target_encoder:
            from src.features.target_encoder import AMLTargetEncoder

            cols_to_encode = [c for c in TARGET_ENCODE_COLS if c in train_df.columns]
            if cols_to_encode:
                self._target_encoder = AMLTargetEncoder(
                    cols=cols_to_encode,
                    smoothing_alpha=1.0,
                    suffix="_te",
                )
                train_df = self._target_encoder.fit_transform(train_df, label_col)
                val_df = self._target_encoder.transform(val_df)
                logger.info(
                    "[AMLTrainer] Target-encoded %d categorical columns: %s",
                    len(cols_to_encode), cols_to_encode,
                )

        X_train, y_train = self._make_xy(train_df, label_col)
        X_val, y_val = self._make_xy(val_df, label_col)

        self._train_feature_cols = X_train.columns.tolist()

        # -----------------------------------------------------
        # scale_pos_weight
        # -----------------------------------------------------
        natural_spw = float((y_train == 0).sum()) / max(
            float((y_train == 1).sum()), 1.0
        )

        base_params: dict[str, Any] = dict(
            objective=objective,
            n_estimators=1000,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            gamma=1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="aucpr",
            tree_method="hist",
            early_stopping_rounds=100,
            random_state=42,
            verbosity=0,
        )

        if self.scale_pos_weight_tuning:
            spw, best_score = self._tune_scale_pos_weight(
                X_train,
                y_train,
                X_val,
                y_val,
                base_params,
            )
            self.scale_pos_weight_used = spw
            logger.info(
                "[XGBoost] natural_spw=%.1f | tuning_candidates=%s | selected_spw=%.1f | val_pr_auc=%.4f",
                natural_spw,
                self.scale_pos_weight_candidates,
                spw,
                best_score,
            )
        else:
            spw = natural_spw * self.recall_bias_multiplier
            self.scale_pos_weight_used = spw
            logger.info(
                "[XGBoost] natural_spw=%.1f | recall_bias=%.1f | used_spw=%.1f",
                natural_spw,
                self.recall_bias_multiplier,
                spw,
            )

        # -----------------------------------------------------
        # Strong baseline defaults
        # -----------------------------------------------------
        defaults: dict[str, Any] = dict(base_params, scale_pos_weight=spw)

        defaults.update(self._params)

        # -----------------------------------------------------
        # Train
        # -----------------------------------------------------
        t0 = time.perf_counter()

        self._model = XGBClassifier(**defaults)

        self._model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=50,
        )

        self.train_time_s = time.perf_counter() - t0
        self.best_val_pr_auc = self._model.best_score

        logger.info(
            "[XGBoost] best_iter=%d | val_PR-AUC=%.4f | time=%.1fs",
            self._model.best_iteration,
            self.best_val_pr_auc,
            self.train_time_s,
        )

        print(
            f"[XGBoost] best_iteration={self._model.best_iteration} | "
            f"val_PR-AUC={self.best_val_pr_auc:.4f} | "
            f"time={self.train_time_s:.1f}s"
        )

        self._log_to_mlflow(defaults, X_val, y_val)

        return self

    # =========================================================
    # PREDICT
    # =========================================================

    def predict_proba(self, df: pd.DataFrame):
        """
        Returns raw fraud probabilities from XGBoost.

        Threshold tuning should be done externally on validation set.
        """
        X = self._encode_and_align(df)
        self._ensure_model_param_compat()

        t0 = time.perf_counter()

        probs = self._model.predict_proba(X)[:, 1]

        self.infer_time_s = time.perf_counter() - t0

        return probs

    def predict_proba_raw(self, df: pd.DataFrame):
        """
        Alias kept for SHAP compatibility.
        """
        return self.predict_proba(df)

    def get_encoded_X(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return encoded + aligned feature matrix.
        Useful for SHAP / analysis / debugging.
        """
        return self._encode_and_align(df)

    # =========================================================
    # INTROSPECTION
    # =========================================================

    def feature_importance(self) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Call .fit() first.")

        return (
            pd.DataFrame(
                {
                    "feature": self._train_feature_cols,
                    "importance": self._model.feature_importances_,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def encoding_classes(self) -> dict[str, list]:
        """
        Return target encoding statistics for inspection.
        Returns dict of column -> sorted (category, rate) pairs.
        """
        if self._target_encoder is None:
            return {}
        result = {}
        for col in self._target_encoder.cols:
            if col in self._target_encoder._encoding_maps:
                enc_map = self._target_encoder._encoding_maps[col]
                result[col] = sorted(enc_map.items(), key=lambda x: -x[1])
        return result

    def _tune_scale_pos_weight(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        base_params: dict[str, Any],
    ) -> tuple[float, float]:
        """Search scale_pos_weight candidates on validation PR-AUC."""
        from xgboost import XGBClassifier

        best_score = -1.0
        best_spw = float(self.scale_pos_weight_candidates[0])
        for candidate in self.scale_pos_weight_candidates:
            model = XGBClassifier(**dict(base_params, scale_pos_weight=candidate))
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            val_prob = model.predict_proba(X_val)[:, 1]
            pr_auc = float(average_precision_score(y_val, val_prob))
            if pr_auc > best_score or (
                pr_auc == best_score and candidate < best_spw
            ):
                best_score = pr_auc
                best_spw = candidate

        return best_spw, best_score

    # =========================================================
    # SAVE / LOAD
    # =========================================================

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self._model,
                    "target_encoder": self._target_encoder,
                    "train_feature_cols": self._train_feature_cols,
                    "scale_pos_weight": self.scale_pos_weight_used,
                    "recall_bias": self.recall_bias_multiplier,
                    "use_target_encoder": self.use_target_encoder,
                    "scale_pos_weight_tuning": self.scale_pos_weight_tuning,
                    "scale_pos_weight_candidates": self.scale_pos_weight_candidates,
                    "params": self._params,
                },
                f,
            )

        logger.info(
            "Model saved → %s (%.1f KB)",
            path,
            path.stat().st_size / 1024,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AMLTrainer":
        with open(path, "rb") as f:
            state = pickle.load(f)

        trainer = cls(
            params=state.get("params", {}),
            recall_bias_multiplier=state.get("recall_bias", 1.0),
            scale_pos_weight_tuning=state.get("scale_pos_weight_tuning", False),
            scale_pos_weight_candidates=state.get("scale_pos_weight_candidates", None),
            use_target_encoder=state.get("use_target_encoder", True),
        )

        trainer._model = state["model"]
        trainer._target_encoder = state.get("target_encoder")
        trainer._train_feature_cols = state["train_feature_cols"]
        trainer.scale_pos_weight_used = state.get(
            "scale_pos_weight",
            0.0,
        )
        trainer._ensure_model_param_compat()

        logger.info("Model loaded ← %s", path)

        return trainer

    # =========================================================
    # PRIVATE HELPERS
    # =========================================================

    def _encode_and_align(self, df: pd.DataFrame) -> pd.DataFrame:
        # Avoid a deep copy here before feature alignment to keep memory usage low.
        if self._target_encoder is not None:
            df = self._target_encoder.transform(df)

        X, _ = self._make_xy(df, label_col=None)

        return X.reindex(
            columns=self._train_feature_cols,
            fill_value=0,
        )

    def _make_xy(
        self,
        df: pd.DataFrame,
        label_col: str | None,
    ):
        drop = [c for c in DROP_COLS if c in df.columns]

        # Extract y before dropping columns to avoid column reference issues.
        y = (
            df[label_col].copy()
            if label_col is not None and label_col in df.columns
            else None
        )

        # Drop columns using a view reference to minimize copies.
        X = df.drop(columns=drop) if drop else df

        return X, y

    def _log_to_mlflow(
        self,
        params: dict,
        X_val,
        y_val,
    ) -> None:
        if self.mlflow_experiment is None:
            return

        try:
            import mlflow
            import mlflow.xgboost
            from sklearn.metrics import average_precision_score

            mlflow.set_experiment(self.mlflow_experiment)

            with mlflow.start_run():
                loggable = {
                    k: v
                    for k, v in params.items()
                    if isinstance(v, (int, float, str, bool))
                }

                mlflow.log_params(loggable)

                mlflow.log_param(
                    "recall_bias_multiplier",
                    self.recall_bias_multiplier,
                )

                raw_prob = self._model.predict_proba(
                    X_val.reindex(
                        columns=self._train_feature_cols,
                        fill_value=0,
                    )
                )[:, 1]

                mlflow.log_metrics(
                    {
                        "val_pr_auc": round(
                            average_precision_score(y_val, raw_prob),
                            4,
                        ),
                        "train_time_s": round(self.train_time_s, 1),
                        "best_iteration": self._model.best_iteration,
                    }
                )

                mlflow.xgboost.log_model(
                    self._model,
                    "xgboost_model",
                )

        except ImportError:
            logger.debug("mlflow not installed — skipping.")

        except Exception as e:
            logger.warning("MLflow logging failed: %s", e)

    def _ensure_model_param_compat(self) -> None:
        """
        Patch missing estimator attributes required by older/newer xgboost wrappers.

        Some environments load a pickled XGBClassifier across major versions, where
        sklearn's get_params() expects attributes that are absent in the unpickled
        object (e.g., `use_label_encoder`). We set safe defaults when missing.
        """
        if self._model is None:
            return

        try:
            init_params = inspect.signature(self._model.__class__.__init__).parameters
        except (TypeError, ValueError):
            return

        for name, param in init_params.items():
            if name == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if hasattr(self._model, name):
                continue

            # Use declared constructor defaults whenever available. This prevents
            # sklearn.get_params() failures when loading pickles across versions.
            default_value = None if param.default is inspect.Parameter.empty else param.default
            setattr(self._model, name, default_value)

        # Keep explicit legacy behavior for older sklearn/xgboost combinations.
        if "use_label_encoder" in init_params and self._model.use_label_encoder is None:
            self._model.use_label_encoder = False