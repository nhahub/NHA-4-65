#!/usr/bin/env python
"""
Full MoniTrace AML Pipeline Runner
Executes all pipeline steps and collects metrics
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import yaml

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration"""
    config_path = Path(__file__).parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)

def main():
    """Run full pipeline"""
    logger.info("=" * 80)
    logger.info("MONITRACE AML FULL PIPELINE EXECUTION")
    logger.info("=" * 80)
    
    config = load_config()
    
    # 1. Load and preprocess data
    logger.info("\n[STEP 1] Loading and preprocessing data...")
    from src.data.loader import load_raw
    df = load_raw(config["data"]["raw_path"])
    logger.info(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    logger.info(f"Fraud rate: {df['is_laundering'].mean()*100:.4f}%")
    
    # 2. Add time features
    logger.info("\n[STEP 2] Adding time features...")
    from src.features.time_features import add_time_features
    df = add_time_features(df)
    logger.info("Added time features")
    
    # 3. Temporal split
    logger.info("\n[STEP 3] Temporal split (60/20/20)...")
    from src.data.splitter import temporal_split
    train, val, test = temporal_split(df, 
                                       train_ratio=config["split"]["train_ratio"],
                                       val_ratio=config["split"]["val_ratio"])
    logger.info(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    # 3b. Entity features
    logger.info("\n[STEP 3b] Computing entity features...")
    from src.features.network_features import EntityFeatureTransformer
    eft = EntityFeatureTransformer()
    train = eft.fit_transform(train)
    val   = eft.transform(val)
    test  = eft.transform(test)
    logger.info("Entity features computed")
    
    # 4. Network features
    logger.info("\n[STEP 4] Computing network features...")
    from src.features.network_features import NetworkFeatureTransformer
    nft = NetworkFeatureTransformer()
    train = nft.fit_transform(train)
    val = nft.transform(val)
    test = nft.transform(test)
    logger.info("Network features computed")
    
    # 5. Anomaly scoring
    logger.info("\n[STEP 5] Computing anomaly scores...")
    from src.features.anomaly_features import AnomalyScorer
    scorer = AnomalyScorer(n_estimators=config["features"]["isolation_forest_n_estimators"],
                           contamination=config["features"]["isolation_forest_contamination"],
                           random_state=config["reproducibility"]["random_seed"])
    train = scorer.fit_transform(train)
    val = scorer.transform(val)
    test = scorer.transform(test)
    logger.info("Anomaly scores computed")
    
    # 6. Rolling features
    logger.info("\n[STEP 6] Computing rolling features...")
    from src.features.rolling_features import RollingFeatureTransformer
    rft = RollingFeatureTransformer()
    train = rft.fit_transform(train)
    val = rft.transform(val)
    test = rft.transform(test)
    logger.info("Rolling features computed")
    
    # 7. Train XGBoost model
    logger.info("\n[STEP 7] Training XGBoost model...")
    from src.models.trainer import AMLTrainer
    trainer = AMLTrainer(
        params=config["model"]["params"],
        recall_bias_multiplier=config["model"]["recall_bias_multiplier"],
        scale_pos_weight_tuning=config["model"].get("scale_pos_weight_tuning", False),
        scale_pos_weight_candidates=config["model"].get("scale_pos_weight_candidates", None),
        use_target_encoder=config["features"].get("target_encode_categorical", True),
        mlflow_experiment=None,
    )
    trainer.fit(train, val)
    logger.info(f"Model trained in {trainer.train_time_s:.1f}s")
    logger.info(f"Best val PR-AUC: {trainer.best_val_pr_auc:.4f}")
    
    # 8. Evaluate on validation set
    logger.info("\n[STEP 8] Evaluating on validation set...")
    from src.models.evaluator import evaluate, evaluate_threshold_sweep
    y_val = val["is_laundering"]
    y_val_prob = trainer.predict_proba(val)
    val_results = evaluate(y_val, y_val_prob, print_report=False, optimize_for="f2")
    
    logger.info("\n" + "=" * 80)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 80)
    for k, v in val_results.items():
        logger.info(f"  {k:25s}: {v}")
    
    # 9. Threshold sweep on validation
    logger.info("\n[STEP 9] Threshold sweep on validation...")
    sweep_val = evaluate_threshold_sweep(y_val, y_val_prob, print_table=False, n_points=30)
    logger.info(f"Sweep computed with {len(sweep_val)} thresholds")
    
    # 10. Resolve the operating threshold
    from src.models.evaluator import resolve_operating_threshold
    chosen = resolve_operating_threshold(
        sweep_val,
        config,
        target_recall=config["evaluation"]["target_recall"],
    )
    frozen_threshold = float(chosen["threshold"])
    
    logger.info(f"\nChosen threshold: {frozen_threshold:.4f}")
    logger.info(f"  Validation Precision: {chosen['precision']:.4f}")
    logger.info(f"  Validation Recall: {chosen['recall']:.4f}")
    logger.info(f"  Validation F1: {chosen['f1']:.4f}")
    
    # 11. Evaluate on test set with frozen threshold
    logger.info("\n[STEP 10] Evaluating on test set (frozen threshold)...")
    y_test = test["is_laundering"]
    y_prob = trainer.predict_proba(test)
    test_results = evaluate(y_test, y_prob, threshold=frozen_threshold, 
                           print_report=False, optimize_for="f2")
    
    logger.info("\n" + "=" * 80)
    logger.info("TEST RESULTS (FROZEN THRESHOLD)")
    logger.info("=" * 80)
    for k, v in test_results.items():
        logger.info(f"  {k:25s}: {v}")
    
    # 12. Cost-sensitive analysis
    logger.info("\n[STEP 11] Cost-sensitive threshold analysis...")
    from src.models.evaluator import cost_sensitive_threshold, analyst_capacity_threshold
    
    cost_res = cost_sensitive_threshold(
        sweep_val,
        cost_missed_fraud=config["cost_model"]["cost_missed_fraud"],
        cost_false_alert=config["cost_model"]["cost_false_alert"]
    )
    
    capacity_res = analyst_capacity_threshold(
        sweep_val,
        analysts=config["analyst_capacity"]["analysts"],
        cases_per_analyst_per_day=config["analyst_capacity"]["cases_per_analyst_per_day"],
        transactions_per_day=config["analyst_capacity"]["transactions_per_day"]
    )
    
    logger.info(f"\nCost-optimal threshold: {cost_res['threshold']:.4f} (recall: {cost_res['recall']:.4f})")
    logger.info(f"Capacity-optimal threshold: {capacity_res['threshold']:.4f} (recall: {capacity_res['recall']:.4f})")
    
    # 13. Ranking metrics
    logger.info("\n[STEP 12] Computing ranking metrics...")
    from src.models.evaluator import precision_at_k, recall_at_k, top_percentile_analysis
    
    p100 = precision_at_k(y_test, y_prob, 100)
    r100 = recall_at_k(y_test, y_prob, 100)
    p1000 = precision_at_k(y_test, y_prob, 1000)
    r1000 = recall_at_k(y_test, y_prob, 1000)
    
    logger.info(f"\nRanking Metrics (Test Set):")
    logger.info(f"  Precision@100: {p100:.4f}")
    logger.info(f"  Recall@100: {r100:.4f}")
    logger.info(f"  Precision@1000: {p1000:.4f}")
    logger.info(f"  Recall@1000: {r1000:.4f}")
    
    top_pct = top_percentile_analysis(y_test, y_prob, percentiles=[1, 5, 10])
    logger.info("\nFraud capture by percentile:")
    for _, row in top_pct.iterrows():
        logger.info(f"  Top {row['percentile']:2.0f}%: {row['fraud_caught']:4.0f} fraud ({row['fraud_pct']:5.1f}%)")
    
    # 14. Feature importance
    logger.info("\n[STEP 13] Feature importance...")
    fi = trainer.feature_importance()
    logger.info("\nTop 10 most important features:")
    for idx, row in fi.head(10).iterrows():
        logger.info(f"  {row['feature']:30s}: {row['importance']:.4f}")
    
    # 15. Final summary
    logger.info("\n" + "=" * 80)
    logger.info("FINAL METRICS SUMMARY")
    logger.info("=" * 80)
    
    summary = {
        "Dataset": {
            "Total Rows": len(df),
            "Fraud Rate": f"{df['is_laundering'].mean()*100:.4f}%",
            "Train/Val/Test Split": f"{len(train)}/{len(val)}/{len(test)}",
        },
        "Model Configuration": {
            "Type": config["model"]["type"],
            "Recall Bias Multiplier": config["model"]["recall_bias_multiplier"],
            "Scale PosWeight Used": f"{trainer.scale_pos_weight_used:.2f}",
            "Training Time": f"{trainer.train_time_s:.1f}s",
        },
        "Validation Set Metrics": {
            "ROC-AUC": f"{val_results['roc_auc']:.4f}",
            "PR-AUC": f"{val_results['pr_auc']:.4f}",
            "Best F1": f"{val_results['f1']:.4f}",
            "Best F2": f"{val_results['f2']:.4f}",
            "Precision": f"{val_results['precision']:.4f}",
            "Recall": f"{val_results['recall']:.4f}",
            "MCC": f"{val_results['mcc']:.4f}",
        },
        "Test Set Metrics (Frozen Threshold)": {
            "ROC-AUC": f"{test_results['roc_auc']:.4f}",
            "PR-AUC": f"{test_results['pr_auc']:.4f}",
            "Best F1": f"{test_results['f1']:.4f}",
            "Best F2": f"{test_results['f2']:.4f}",
            "Precision": f"{test_results['precision']:.4f}",
            "Recall": f"{test_results['recall']:.4f}",
            "MCC": f"{test_results['mcc']:.4f}",
        },
        "Threshold Analysis": {
            "Frozen Threshold": f"{frozen_threshold:.4f}",
            "Cost-Optimal Threshold": f"{cost_res['threshold']:.4f}",
            "Capacity-Optimal Threshold": f"{capacity_res['threshold']:.4f}",
        },
        "Ranking Metrics (Test)": {
            "Precision@100": f"{p100:.4f}",
            "Recall@100": f"{r100:.4f}",
            "Precision@1000": f"{p1000:.4f}",
            "Recall@1000": f"{r1000:.4f}",
        },
        "Model Performance": {
            "Top 1% Fraud Capture": f"{top_pct.iloc[0]['fraud_pct']:.1f}%",
            "Top 5% Fraud Capture": f"{top_pct.iloc[1]['fraud_pct']:.1f}%",
            "Top 10% Fraud Capture": f"{top_pct.iloc[2]['fraud_pct']:.1f}%",
        },
    }
    
    for section, metrics in summary.items():
        logger.info(f"\n{section}:")
        for key, value in metrics.items():
            logger.info(f"  {key:40s}: {value}")
    
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE EXECUTION COMPLETE")
    logger.info("=" * 80)
    
    # Save summary to file
    summary_df = pd.DataFrame([
        {"Section": section, "Metric": key, "Value": value}
        for section, metrics in summary.items()
        for key, value in metrics.items()
    ])
    
    return summary, test_results, val_results

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
