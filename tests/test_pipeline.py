"""
test_pipeline.py
----------------
Smoke tests for the MoniTrace XGBoost-only pipeline.

Run with:
    cd monitrace-aml
    python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest


# ── helpers ───────────────────────────────────────────────────────────────────

def make_mini_df(n: int = 1000, fraud_rate: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n * fraud_rate))
    timestamps = pd.date_range("2019-05-01", periods=n, freq="5min")
    labels = np.zeros(n, dtype=int)
    labels[:n_fraud] = 1
    rng.shuffle(labels)
    return pd.DataFrame({
        "timestamp":          timestamps,
        "from_bank":          rng.integers(1, 20, n),
        "sender_account":     [f"SA{i:05d}" for i in rng.integers(0, 200, n)],
        "to_bank":            rng.integers(1, 20, n),
        "receiver_account":   [f"RA{i:05d}" for i in rng.integers(0, 200, n)],
        "amount_paid_log":    rng.uniform(5, 15, n),
        "amount_received_log": rng.uniform(5, 15, n),
        "payment_format":     rng.choice(
            ["ACH","Wire","Cash","Cheque","Credit Card","Bitcoin","Reinvestment"], n),
        "payment_currency":   rng.choice(["USD","EUR","GBP"], n),
        "receiving_currency": rng.choice(["USD","EUR","GBP"], n),
        "is_laundering":      labels,
    })


def make_featured_df(n=800, seed=7):
    """
    Create a mini dataset with fitted transformers for fast API-contract tests.

    This function intentionally fits transformers (NetworkFeatureTransformer,
    AnomalyScorer) on the full pre-split dataset to enable quick unit tests
    of transformer APIs and data flow. It must NOT be used to test leakage
    correctness — those tests require proper temporal splits with fit on
    train only.
    """
    from src.features.time_features import add_time_features
    from src.features.network_features import NetworkFeatureTransformer
    from src.features.anomaly_features import AnomalyScorer
    df = make_mini_df(n=n, seed=seed)
    nft = NetworkFeatureTransformer()
    df  = nft.fit_transform(add_time_features(df))
    sc  = AnomalyScorer(n_estimators=10, random_state=0)
    df  = sc.fit_transform(df)
    return df, nft, sc


# ── splitter tests ────────────────────────────────────────────────────────────

class TestSplitter:
    def test_temporal_split_sizes(self):
        from src.data.splitter import temporal_split
        df = make_mini_df(1000)
        train, val, test = temporal_split(df, train_ratio=0.6, val_ratio=0.2)
        assert len(train) + len(val) + len(test) == len(df)

    def test_temporal_split_no_overlap(self):
        from src.data.splitter import temporal_split
        df = make_mini_df(1000)
        train, val, test = temporal_split(df)
        assert train["timestamp"].max() <= val["timestamp"].min()
        assert val["timestamp"].max() <= test["timestamp"].min()

    def test_random_split_fraud_rate(self):
        from src.data.splitter import random_split
        df = make_mini_df(2000, fraud_rate=0.05)
        train, val, test = random_split(df)
        assert len(train) + len(val) + len(test) == len(df)
        orig_rate = df["is_laundering"].mean()
        for split in (train, val, test):
            assert abs(split["is_laundering"].mean() - orig_rate) < 0.02


# ── time feature tests ────────────────────────────────────────────────────────

class TestTimeFeatures:
    def test_feature_names_added(self):
        from src.features.time_features import add_time_features
        out = add_time_features(make_mini_df(100))
        for f in ["hour","day_of_week","day_of_month","is_weekend",
                  "hour_sin","hour_cos","dow_sin","dow_cos"]:
            assert f in out.columns

    def test_cyclical_range(self):
        from src.features.time_features import add_time_features
        out = add_time_features(make_mini_df(100))
        assert out["hour_sin"].between(-1, 1).all()

    def test_is_weekend_binary(self):
        from src.features.time_features import add_time_features
        out = add_time_features(make_mini_df(200))
        assert set(out["is_weekend"].unique()).issubset({0, 1})


# ── network feature tests ─────────────────────────────────────────────────────

class TestNetworkFeatures:
    def test_columns_added(self):
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        df = add_time_features(make_mini_df(500))
        out = NetworkFeatureTransformer().fit_transform(df)
        for col in ["sender_fanout","receiver_fanin","pair_count",
                    "fanout_ratio","fanin_ratio","amount_deviation","is_structured"]:
            assert col in out.columns

    def test_no_negative_counts(self):
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        df = add_time_features(make_mini_df(300))
        out = NetworkFeatureTransformer().fit_transform(df)
        assert (out["sender_fanout"] >= 0).all()

    def test_unseen_accounts_get_defaults(self):
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        train = add_time_features(make_mini_df(400, seed=1))
        test  = add_time_features(make_mini_df(100, seed=99))
        test["sender_account"] = "NEW_SENDER"
        test["receiver_account"] = "NEW_RECEIVER"
        nft = NetworkFeatureTransformer()
        nft.fit(train)
        out = nft.transform(test)
        assert not out["sender_fanout"].isna().any()

    def test_requires_fit_before_transform(self):
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        with pytest.raises(RuntimeError):
            NetworkFeatureTransformer().transform(add_time_features(make_mini_df(100)))


# ── anomaly scorer tests ──────────────────────────────────────────────────────

class TestAnomalyScorer:
    def test_adds_anomaly_score(self):
        from src.features.anomaly_features import AnomalyScorer
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        df = NetworkFeatureTransformer().fit_transform(add_time_features(make_mini_df(400)))
        out = AnomalyScorer(n_estimators=10).fit_transform(df)
        assert "anomaly_score" in out.columns
        assert not out["anomaly_score"].isna().any()

    def test_requires_fit(self):
        from src.features.anomaly_features import AnomalyScorer
        from src.features.network_features import NetworkFeatureTransformer
        from src.features.time_features import add_time_features
        df = NetworkFeatureTransformer().fit_transform(add_time_features(make_mini_df(200)))
        with pytest.raises(RuntimeError):
            AnomalyScorer(n_estimators=10).transform(df)


# ── XGBoost trainer tests ─────────────────────────────────────────────────────

class TestAMLTrainer:
    @pytest.fixture(scope="class")
    def trained(self):
        from src.models.trainer import AMLTrainer
        from src.data.splitter import temporal_split
        df = make_featured_df(n=2000, seed=7)[0]
        train, val, test = temporal_split(df)
        trainer = AMLTrainer(params={"n_estimators": 50, "early_stopping_rounds": 10})
        trainer.fit(train, val)
        return trainer, test

    def test_model_name(self, trained):
        trainer, _ = trained
        assert "XGBoost" in trainer.model_name

    def test_predict_proba_shape(self, trained):
        trainer, test = trained
        assert len(trainer.predict_proba(test)) == len(test)

    def test_predict_proba_range(self, trained):
        trainer, test = trained
        probs = trainer.predict_proba(test)
        assert probs.min() >= 0.0 and probs.max() <= 1.0

    def test_feature_importance_df(self, trained):
        trainer, _ = trained
        fi = trainer.feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns and "importance" in fi.columns

    def test_train_time_recorded(self, trained):
        trainer, _ = trained
        assert trainer.train_time_s > 0

    def test_recall_bias_multiplier(self):
        from src.models.trainer import AMLTrainer
        from src.data.splitter import temporal_split
        df = make_featured_df(n=1000, seed=3)[0]
        train, val, _ = temporal_split(df)
        t = AMLTrainer(params={"n_estimators": 30, "early_stopping_rounds": 10},
                        recall_bias_multiplier=1.5,
                        scale_pos_weight_tuning=False)   # test specifically checks bias mode)
        t.fit(train, val)
        # biased model should have ~1.5x the natural SPW
        natural = (train["is_laundering"] == 0).sum() / max((train["is_laundering"] == 1).sum(), 1)
        assert abs(t.scale_pos_weight_used - natural * 1.5) < 1.0
    def test_target_encoder_keeps_encoded_columns(self):
        from src.models.trainer import AMLTrainer
        from src.data.splitter import temporal_split
        df = make_featured_df(n=1000, seed=3)[0]
        train, val, _ = temporal_split(df)
        t = AMLTrainer(
            params={"n_estimators": 30, "early_stopping_rounds": 10},
            use_target_encoder=True,
        )
        t.fit(train, val)
        encoded_train = t._target_encoder.transform(train)
        X_train, _ = t._make_xy(encoded_train, "is_laundering")
        assert "payment_format_te" in X_train.columns
        assert "payment_currency_te" in X_train.columns
        assert "receiving_currency_te" in X_train.columns

    def test_scale_pos_weight_tuning_uses_candidate_list(self):
        from src.models.trainer import AMLTrainer
        from src.data.splitter import temporal_split
        df = make_featured_df(n=800, seed=4)[0]
        train, val, _ = temporal_split(df)
        t = AMLTrainer(
            params={"n_estimators": 20, "early_stopping_rounds": 5},
            scale_pos_weight_tuning=True,
            scale_pos_weight_candidates=[1, 5, 10],
        )
        t.fit(train, val)
        assert t.scale_pos_weight_used in [1, 5, 10]

# ── evaluator tests ───────────────────────────────────────────────────────────

class TestEvaluator:
    def test_evaluate_returns_dict(self):
        from src.models.evaluator import evaluate
        y_true = np.array([0]*95 + [1]*5)
        y_prob = np.random.default_rng(42).random(100)
        r = evaluate(y_true, y_prob, print_report=False)
        for key in ["roc_auc","pr_auc","f1","precision","recall","threshold"]:
            assert key in r
        assert 0 <= r["roc_auc"] <= 1

    def test_validation_f1_operating_point(self):
        from src.models.evaluator import validation_f1_operating_point
        y_true = np.array([0]*80 + [1]*20)
        y_prob = np.random.default_rng(1).random(100)
        r = validation_f1_operating_point(y_true, y_prob, print_report=False)
        assert r["optimized_for"] == "f1"
        assert 0.0 <= r["threshold"] <= 1.0

    def test_threshold_sweep_returns_df(self):
        from src.models.evaluator import evaluate_threshold_sweep
        y_true = np.array([0]*90 + [1]*10)
        y_prob = np.random.default_rng(43).random(100)
        df = evaluate_threshold_sweep(y_true, y_prob, print_table=False)
        assert isinstance(df, pd.DataFrame)
        assert "threshold" in df.columns
        assert "interpretation" in df.columns
        assert "fraud_caught_pct" in df.columns

    def test_frozen_threshold_is_honored_when_optimization_disabled(self):
        from src.models.evaluator import evaluate_threshold_sweep, resolve_operating_threshold
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8])
        sweep = evaluate_threshold_sweep(y_true, y_prob, print_table=False, n_points=10)
        config = {"evaluation": {"optimize_threshold": False, "frozen_threshold": 0.4}}
        resolved = resolve_operating_threshold(sweep, config)
        assert resolved["threshold"] == pytest.approx(0.4)

    def test_percentile_tier_band_sizes_are_cumulative(self):
        from src.models.evaluator import assign_risk_tiers
        y_prob = np.linspace(0, 1, 100)
        tiers = assign_risk_tiers(y_prob, method="percentile", percentiles=[1, 5, 10])
        counts = pd.Series(tiers).value_counts()
        assert counts.get("Critical", 0) == 1
        assert counts.get("High", 0) == 4
        assert counts.get("Medium", 0) == 5


class TestIntegration:
    def test_end_to_end_mini_pipeline(self):
        from src.data.splitter import temporal_split
        from src.models.trainer import AMLTrainer
        from src.models.evaluator import evaluate

        df = make_featured_df(n=1200, seed=21)[0]
        train, val, test = temporal_split(df)

        trainer = AMLTrainer(
            params={"n_estimators": 40, "early_stopping_rounds": 10},
            recall_bias_multiplier=1.0,
        )
        trainer.fit(train, val)
        y_prob = trainer.predict_proba(test)
        metrics = evaluate(test["is_laundering"], y_prob, print_report=False)

        assert 0.0 <= metrics["pr_auc"] <= 1.0
        assert len(y_prob) == len(test)

    def test_save_load_prediction_parity(self, tmp_path):
        from src.data.splitter import temporal_split
        from src.models.trainer import AMLTrainer

        df = make_featured_df(n=1000, seed=22)[0]
        train, val, test = temporal_split(df)

        trainer = AMLTrainer(
            params={"n_estimators": 35, "early_stopping_rounds": 10},
            recall_bias_multiplier=1.0,
        )
        trainer.fit(train, val)
        before = trainer.predict_proba(test.head(120))

        model_path = tmp_path / "aml_model.pkl"
        trainer.save(model_path)

        loaded = AMLTrainer.load(model_path)
        after = loaded.predict_proba(test.head(120))

        assert np.allclose(before, after)

    def test_sweep_interpretation_strings(self):
        from src.models.evaluator import evaluate_threshold_sweep
        y_true = np.array([0]*90 + [1]*10)
        y_prob = np.linspace(0, 1, 100)
        df = evaluate_threshold_sweep(y_true, y_prob, print_table=False)
        assert df["interpretation"].str.len().gt(5).all()

    def test_select_threshold_best_f1(self):
        from src.models.evaluator import evaluate_threshold_sweep, select_threshold
        y_true = np.array([0]*90 + [1]*10)
        y_prob = np.random.default_rng(0).random(100)
        df = evaluate_threshold_sweep(y_true, y_prob, print_table=False)
        r  = select_threshold(df)
        assert "threshold" in r and "recall" in r

    def test_select_threshold_target_recall(self):
        from src.models.evaluator import evaluate_threshold_sweep, select_threshold
        y_true = np.array([0]*80 + [1]*20)
        y_prob = np.random.default_rng(1).random(100)
        df = evaluate_threshold_sweep(y_true, y_prob, print_table=False)
        # find achievable recall
        max_recall = df["recall"].max()
        if max_recall >= 0.3:
            r = select_threshold(df, target_recall=0.3)
            assert r["recall"] >= 0.3



# ═══════════════════════════════════════════════════════════════════════════════
# Fix 1 — Rolling feature tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestRollingFeatures:
    """Tests for RollingFeatureTransformer (rolling_features.py)."""

    @pytest.fixture()
    def tx_df(self):
        """Minimal transaction DataFrame spanning 10 days."""
        rng = np.random.default_rng(42)
        n = 200
        base = pd.Timestamp("2022-01-01")
        return pd.DataFrame({
            "timestamp":        [base + pd.Timedelta(days=float(rng.uniform(0, 10))) for _ in range(n)],
            "sender_account":   rng.choice(["A", "B", "C", "D"], size=n),
            "receiver_account": rng.choice(["X", "Y", "Z", "W"], size=n),
            "amount_paid_log":  rng.uniform(3, 10, size=n).astype(np.float32),
            "is_laundering":    rng.integers(0, 2, size=n),
        })

    def test_fit_transform_returns_new_columns(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(tx_df)
        assert "sender_tx_count_1h" in out.columns
        assert "sender_tx_count_6h" in out.columns
        assert "sender_tx_count_1d" in out.columns
        assert "sender_tx_count_3d" in out.columns
        assert "sender_amount_sum_1h" in out.columns
        assert "sender_unique_recv_1h" in out.columns
        assert "sender_tx_velocity_ratio" in out.columns
        assert "receiver_tx_count_1d" in out.columns
        assert "sender_recent_reciprocal_3d" in out.columns
        assert "first_time_to_hub" in out.columns

    def test_no_negative_counts(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(tx_df)
        count_cols = [c for c in out.columns if "_count_" in c or "_unique_" in c]
        for col in count_cols:
            assert (out[col] >= 0).all(), f"{col} has negative values"

    def test_no_nan_after_transform(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        n = len(tx_df)
        train = tx_df.iloc[:int(n * 0.7)].copy()
        test  = tx_df.iloc[int(n * 0.7):].copy()
        rft   = RollingFeatureTransformer()
        rft.fit(train)
        out = rft.transform(test)
        rolling_cols = [c for c in out.columns if ("_count_" in c or "_sum_" in c or "_unique_" in c or "_velocity_" in c)]
        assert not out[rolling_cols].isnull().any().any(), "NaN in rolling features"

    def test_transform_raises_before_fit(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        with pytest.raises(RuntimeError, match="fit"):
            rft.transform(tx_df)

    def test_row_count_preserved(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(tx_df)
        assert len(out) == len(tx_df)

    def test_point_in_time_correctness_1d_window(self):
        """
        A sender making one transaction per day should have count_1d == 0
        on their very first transaction (no prior history).
        """
        from src.features.rolling_features import RollingFeatureTransformer
        df = pd.DataFrame({
            "timestamp":        pd.date_range("2022-01-01", periods=5, freq="D"),
            "sender_account":   ["ALICE"] * 5,
            "receiver_account": ["BOB"] * 5,
            "amount_paid_log":  [5.0] * 5,
        })
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(df)
        # First transaction has no prior history in a 1-day window
        first_row = out.sort_values("timestamp").iloc[0]
        assert first_row["sender_tx_count_1d"] == 0, (
            f"Expected 0 prior txns on first transaction, got {first_row['sender_tx_count_1d']}"
        )

    def test_reverse_edge_cycle_approximation(self):
        from src.features.rolling_features import RollingFeatureTransformer
        df = pd.DataFrame({
            "timestamp": [
                pd.Timestamp("2022-01-01 00:00:00"),
                pd.Timestamp("2022-01-01 02:00:00"),
                pd.Timestamp("2022-01-01 04:00:00"),
            ],
            "sender_account": ["A", "B", "A"],
            "receiver_account": ["B", "A", "B"],
            "amount_paid_log": [5.0, 5.5, 6.0],
            "is_laundering": [0, 0, 1],
        })
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(df)
        assert out.loc[out["timestamp"] == pd.Timestamp("2022-01-01 04:00:00"),
                   "sender_recent_reciprocal_3d"].iloc[0] >= 1

    def test_3d_count_greater_equal_1d_count(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(tx_df)
        assert (out["sender_tx_count_3d"] >= out["sender_tx_count_1d"]).all()

    def test_velocity_ratio_non_negative(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        out = rft.fit_transform(tx_df)
        assert (out["sender_tx_velocity_ratio"] >= 0).all()

    def test_missing_required_column_raises(self, tx_df):
        from src.features.rolling_features import RollingFeatureTransformer
        rft = RollingFeatureTransformer()
        with pytest.raises(ValueError, match="requires columns"):
            rft.fit(tx_df.drop(columns=["sender_account"]))


# ═══════════════════════════════════════════════════════════════════════════════
# Fix 2 — Cost-sensitive threshold tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestCostSensitiveThreshold:
    """Tests for cost_sensitive_threshold and analyst_capacity_threshold."""

    @pytest.fixture()
    def sweep(self):
        from src.models.evaluator import evaluate_threshold_sweep
        rng = np.random.default_rng(7)
        y_true = np.array([0] * 900 + [1] * 100)
        # Make probabilities separable enough to have a real sweep
        y_prob = np.concatenate([
            rng.beta(1, 5, 900),   # low scores for negatives
            rng.beta(5, 1, 100),   # high scores for positives
        ])
        return evaluate_threshold_sweep(y_true, y_prob, print_table=False)

    def test_cost_threshold_returns_required_keys(self, sweep):
        from src.models.evaluator import cost_sensitive_threshold
        result = cost_sensitive_threshold(sweep, cost_missed_fraud=10_000, cost_false_alert=50)
        for key in ("threshold", "precision", "recall", "total_cost", "fn_cost", "fp_cost", "cost_ratio"):
            assert key in result, f"Missing key: {key}"

    def test_cost_threshold_non_negative_costs(self, sweep):
        from src.models.evaluator import cost_sensitive_threshold
        result = cost_sensitive_threshold(sweep, cost_missed_fraud=10_000, cost_false_alert=50)
        assert result["total_cost"] >= 0
        assert result["fn_cost"] >= 0
        assert result["fp_cost"] >= 0

    def test_cost_threshold_total_equals_sum(self, sweep):
        from src.models.evaluator import cost_sensitive_threshold
        result = cost_sensitive_threshold(sweep, cost_missed_fraud=10_000, cost_false_alert=50)
        assert abs(result["total_cost"] - (result["fn_cost"] + result["fp_cost"])) < 1.0

    def test_higher_fraud_cost_raises_recall(self, sweep):
        """When missed-fraud cost is very high, optimal threshold should favour higher recall."""
        from src.models.evaluator import cost_sensitive_threshold
        cheap  = cost_sensitive_threshold(sweep, cost_missed_fraud=100,    cost_false_alert=50)
        costly = cost_sensitive_threshold(sweep, cost_missed_fraud=100_000, cost_false_alert=50)
        # Higher fraud cost should not produce lower recall than cheap version
        assert costly["recall"] >= cheap["recall"] - 0.05  # small tolerance

    def test_analyst_capacity_returns_required_keys(self, sweep):
        from src.models.evaluator import analyst_capacity_threshold
        result = analyst_capacity_threshold(
            sweep, analysts=10, cases_per_analyst_per_day=20, transactions_per_day=100_000
        )
        for key in ("threshold", "precision", "recall", "daily_alert_budget", "daily_alerts_at_threshold"):
            assert key in result, f"Missing key: {key}"

    def test_analyst_capacity_respects_budget(self, sweep):
        from src.models.evaluator import analyst_capacity_threshold
        result = analyst_capacity_threshold(
            sweep, analysts=5, cases_per_analyst_per_day=20, transactions_per_day=100_000
        )
        budget = 5 * 20
        # Either within budget, or the fallback path was triggered (all thresholds over budget)
        assert result["daily_alerts_at_threshold"] <= budget + 1 or result["threshold"] == sweep["threshold"].max()

    def test_cost_ratio_correct(self, sweep):
        from src.models.evaluator import cost_sensitive_threshold
        result = cost_sensitive_threshold(sweep, cost_missed_fraud=30_000, cost_false_alert=100)
        assert abs(result["cost_ratio"] - 300.0) < 0.01


# ═══════════════════════════════════════════════════════════════════════════════
# Fix 3 — Metric provenance document exists and is coherent
# ═══════════════════════════════════════════════════════════════════════════════

class TestMetricsProvenance:
    """Confirm the provenance document exists and contains required sections."""

    def test_provenance_file_exists(self):
        from pathlib import Path
        p = Path(__file__).parent.parent / "reports" / "METRICS_PROVENANCE.md"
        assert p.exists(), "reports/METRICS_PROVENANCE.md not found"

    def test_provenance_mentions_both_results(self):
        from pathlib import Path
        p = Path(__file__).parent.parent / "reports" / "METRICS_PROVENANCE.md"
        text = p.read_text()
        assert "0.479" in text, "Provenance doc must mention the random-split PR-AUC (0.479)"
        assert "0.2589" in text, "Provenance doc must mention the temporal-split PR-AUC (0.2589)"

    def test_provenance_explains_split_difference(self):
        from pathlib import Path
        p = Path(__file__).parent.parent / "reports" / "METRICS_PROVENANCE.md"
        text = p.read_text().lower()
        assert "temporal" in text
        assert "random" in text
        assert "leakage" in text

    def test_metrics_provenance_covers_both_splits(self):
        """METRICS_PROVENANCE.md must document both the random and temporal results."""
        from pathlib import Path
        p = Path(__file__).parent.parent / "reports" / "METRICS_PROVENANCE.md"
        text = p.read_text(encoding='utf-8')
        assert "0.479" in text, (
            "METRICS_PROVENANCE.md must document the random-split result (0.479)"
        )
        assert "0.5782" in text, (
            "METRICS_PROVENANCE.md must document the temporal-split result (0.5782)"
        )
        assert "temporal" in text.lower(), (
            "METRICS_PROVENANCE.md must explain the temporal split"
        )

    def test_config_benchmark_has_split_field(self):
        from pathlib import Path
        import yaml
        cfg_path = Path(__file__).parent.parent / "config" / "config.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        assert "split" in cfg.get("benchmark", {}), (
            "config.yaml benchmark block must declare which split produced the numbers"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Fix 4 — Notebook threshold leakage fix verified programmatically
# ═══════════════════════════════════════════════════════════════════════════════

class TestNotebookThresholdGovernance:
    """Verify that notebook 03 no longer runs threshold selection on y_test."""

    @pytest.fixture()
    def nb_cells(self):
        import json
        from pathlib import Path
        nb_path = Path(__file__).parent.parent / "notebooks" / "03_model_training_evaluation.ipynb"
        with open(nb_path, encoding='utf-8') as f:
            nb = json.load(f)
        return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    def test_threshold_sweep_uses_val_not_test(self, nb_cells):
        """evaluate_threshold_sweep must be called with y_val_prob, never y_prob, in Section 4."""
        sweep_cells = [c for c in nb_cells if "evaluate_threshold_sweep" in c]
        for cell in sweep_cells:
            # The sweep call must reference y_val_prob or y_val, not the raw y_prob / y_test
            assert "y_val" in cell or "val_prob" in cell, (
                "evaluate_threshold_sweep is called without validation data — "
                "this is test-set leakage.\n\nOffending cell:\n" + cell[:300]
            )
            assert "evaluate_threshold_sweep(y_test" not in cell, (
                "evaluate_threshold_sweep must not receive y_test directly."
            )

    def test_select_threshold_uses_val_sweep(self, nb_cells):
        """select_threshold must operate on a val-derived sweep DataFrame."""
        select_cells = [c for c in nb_cells if "select_threshold(" in c]
        for cell in select_cells:
            assert "sweep_val" in cell or "val" in cell.lower(), (
                "select_threshold appears to operate on a test-derived sweep."
            )

    def test_confusion_matrix_comment_mentions_val_threshold(self, nb_cells):
        """The confusion matrix cell should document that the threshold is val-derived."""
        cm_cells = [c for c in nb_cells if "plot_confusion_matrix" in c]
        assert cm_cells, "No cell found calling plot_confusion_matrix"
        combined = " ".join(cm_cells).lower()
        assert "val" in combined or "frozen" in combined or "validation" in combined


# ── target encoder leakage tests ──────────────────────────────────────────────

class TestTargetEncoderLeakage:
    @staticmethod
    def _make_te_corpus():
        """
        Build controlled 3-split corpus for leakage testing.

        Categories:
        - Bitcoin: 80% fraud, appears only in train
        - Wire: 0% fraud, appears in all splits
        - ACH: 5% fraud, appears only in train
        - Cheque: 40% fraud, appears only in val/test (never seen at fit time)
        """
        from src.features.target_encoder import AMLTargetEncoder

        # Train split: Bitcoin (80%), Wire (0%), ACH (5%)
        train_data = pd.DataFrame({
            "payment_format": ["Bitcoin"] * 100 + ["Wire"] * 100 + ["ACH"] * 100,
            "is_laundering": [1] * 80 + [0] * 20 + [0] * 100 + [1] * 5 + [0] * 95,
        })

        # Val split: Wire (0%), Cheque (40%)
        val_data = pd.DataFrame({
            "payment_format": ["Wire"] * 50 + ["Cheque"] * 50,
            "is_laundering": [0] * 50 + [1] * 20 + [0] * 30,
        })

        # Test split: Wire (0%), Cheque (40%)
        test_data = pd.DataFrame({
            "payment_format": ["Wire"] * 50 + ["Cheque"] * 50,
            "is_laundering": [0] * 50 + [1] * 20 + [0] * 30,
        })

        encoder = AMLTargetEncoder(cols=["payment_format"]).fit(train_data, label_col="is_laundering")

        return train_data, val_data, test_data, encoder

    def test_fit_uses_only_train_labels(self):
        train, val, test, enc = self._make_te_corpus()
        # Cheque absent from encoding map
        assert "Cheque" not in enc._encoding_maps["payment_format"]

    def test_global_rate_equals_training_mean(self):
        train, val, test, enc = self._make_te_corpus()
        expected_global = train["is_laundering"].mean()
        assert abs(enc._global_rate - expected_global) < 1e-6

    def test_encoding_map_keys_match_only_train_categories(self):
        train, val, test, enc = self._make_te_corpus()
        expected_keys = set(train["payment_format"].unique())
        assert set(enc._encoding_maps["payment_format"].keys()) == expected_keys

    def test_transform_has_no_label_col_parameter(self):
        train, val, test, enc = self._make_te_corpus()
        # Signature check: transform should not accept is_laundering
        import inspect
        sig = inspect.signature(enc.transform)
        assert "is_laundering" not in sig.parameters

    def test_transform_on_val_with_labels_still_maps_correctly(self):
        train, val, test, enc = self._make_te_corpus()
        val_encoded = enc.transform(val)
        # Should map Cheque to global_rate despite val having is_laundering
        cheque_rows = val_encoded[val_encoded["payment_format"] == "Cheque"]
        assert (cheque_rows["payment_format_te"] == enc._global_rate).all()

    def test_shuffling_val_labels_does_not_change_encoded_output(self):
        train, val, test, enc = self._make_te_corpus()
        val_shuffled = val.copy()
        val_shuffled["is_laundering"] = val_shuffled["is_laundering"].sample(frac=1, random_state=42).values
        val_encoded_orig = enc.transform(val)
        val_encoded_shuf = enc.transform(val_shuffled)
        pd.testing.assert_series_equal(
            val_encoded_orig["payment_format_te"],
            val_encoded_shuf["payment_format_te"],
            check_names=False
        )

    def test_encoding_map_not_mutated_after_transform_val(self):
        train, val, test, enc = self._make_te_corpus()
        original_map = enc._encoding_maps.copy()
        enc.transform(val)
        assert enc._encoding_maps == original_map

    def test_global_rate_not_mutated_after_transform_val(self):
        train, val, test, enc = self._make_te_corpus()
        original_rate = enc._global_rate
        enc.transform(val)
        assert enc._global_rate == original_rate

    def test_two_encoders_fit_on_same_train_data_produce_identical_maps(self):
        train, val, test, _ = self._make_te_corpus()
        from src.features.target_encoder import AMLTargetEncoder
        enc1 = AMLTargetEncoder(cols=["payment_format"]).fit(train, label_col="is_laundering")
        enc2 = AMLTargetEncoder(cols=["payment_format"]).fit(train, label_col="is_laundering")
        assert enc1._encoding_maps == enc2._encoding_maps
        assert abs(enc1._global_rate - enc2._global_rate) < 1e-6

    def test_encoder_fit_on_train_differs_from_encoder_fit_on_full_dataset(self):
        train, val, test, enc_train = self._make_te_corpus()
        full_data = pd.concat([train, val, test], ignore_index=True)
        from src.features.target_encoder import AMLTargetEncoder
        enc_full = AMLTargetEncoder(cols=["payment_format"]).fit(full_data, label_col="is_laundering")
        # Should differ because full includes Cheque
        assert enc_train._encoding_maps != enc_full._encoding_maps

    def test_shuffled_val_labels_dont_affect_test_encoding(self):
        train, val, test, enc = self._make_te_corpus()
        test_shuffled = test.copy()
        test_shuffled["is_laundering"] = test_shuffled["is_laundering"].sample(frac=1, random_state=42).values
        test_encoded_orig = enc.transform(test)
        test_encoded_shuf = enc.transform(test_shuffled)
        pd.testing.assert_series_equal(
            test_encoded_orig["payment_format_te"],
            test_encoded_shuf["payment_format_te"],
            check_names=False
        )

    def test_unseen_category_maps_to_global_rate(self):
        train, val, test, enc = self._make_te_corpus()
        cheque_encoded = enc.transform(test[test["payment_format"] == "Cheque"])
        assert (cheque_encoded["payment_format_te"] == enc._global_rate).all()

    def test_cheque_encoded_value_close_to_global_rate_not_0_40(self):
        train, val, test, enc = self._make_te_corpus()
        cheque_encoded = enc.transform(test[test["payment_format"] == "Cheque"])
        # Should be close to global_rate (~0.092), not to Cheque's actual 0.40
        assert abs(cheque_encoded["payment_format_te"].iloc[0] - enc._global_rate) < 0.01
        assert abs(cheque_encoded["payment_format_te"].iloc[0] - 0.40) > 0.1

    def test_bitcoin_encoded_value_between_0_75_and_0_85(self):
        train, val, test, enc = self._make_te_corpus()
        bitcoin_encoded = enc.transform(train[train["payment_format"] == "Bitcoin"])
        val = bitcoin_encoded["payment_format_te"].iloc[0]
        assert 0.75 <= val <= 0.85

    def test_transform_before_fit_raises_runtime_error(self):
        from src.features.target_encoder import AMLTargetEncoder
        enc = AMLTargetEncoder(cols=["payment_format"])
        with pytest.raises(RuntimeError):
            enc.transform(pd.DataFrame({"payment_format": ["Wire"]}))

    def test_trainer_level_check_encoder_global_rate_equals_training_fraud_rate(self):
        train, val, test, enc = self._make_te_corpus()
        expected = train["is_laundering"].mean()
        assert abs(enc._global_rate - expected) < 1e-6

