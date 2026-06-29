# MoniTrace — Anti-Money Laundering Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.x-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.43+-green.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![NeurIPS 2023](https://img.shields.io/badge/Dataset-NeurIPS_2023-purple.svg)](https://arxiv.org/abs/2306.16424)

MoniTrace is a **production-grade AML transaction classification system** built on the
IBM AMLworld synthetic dataset (~5M transactions, 0.1% fraud rate). It features a
stateful leakage-free feature engineering pipeline, XGBoost with natural
`scale_pos_weight`, full SHAP explainability, a threshold sweep for recall optimisation,
and an interactive Streamlit compliance dashboard.

---

## Results

> **Canonical result — temporal split (60/20/20), production configuration.**
> An earlier exploratory run on a random stratified split produced PR-AUC = 0.479;
> that number reflects entity-feature leakage across splits and is not the
> production benchmark. See [`reports/METRICS_PROVENANCE.md`](reports/METRICS_PROVENANCE.md).

| Metric | Value |
|--------|-------|
| **ROC-AUC** | **0.9907** |
| **PR-AUC** | **0.5861** |
| **Best F1 (at frozen threshold)** | **0.5834** |
| Precision @ frozen threshold | 0.7024 |
| Recall @ frozen threshold | 0.4989 |
| Split strategy | Temporal 60/20/20 |

> Evaluated on a temporal hold-out test window (20%) with threshold frozen from validation (`0.2404`) to preserve precision while improving recall.

---

## Repository Structure

```
monitrace-aml/
├── .github/
│   └── workflows/
│       └── python-app.yml        # CI: lint + unit tests
├── app/
│   ├── dashboard.py              # Streamlit dashboard (3 pages)
│   └── .streamlit/config.toml
├── config/
│   └── config.yaml
├── data/
│   ├── raw/                      # Drop HI-Small_Trans.csv here
│   └── processed/                # Auto-generated parquets (gitignored)
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training_evaluation.ipynb  # Threshold sweep + recall analysis
│   └── 04_shap_explainability.ipynb
├── src/
│   ├── data/
│   │   ├── loader.py             # Raw CSV ingestion & cleaning
│   │   └── splitter.py           # Temporal + random splits (temporal used in production)
│   ├── features/
│   │   ├── time_features.py      # Temporal + cyclical encodings
│   │   ├── network_features.py   # Stateful fan-out/in, pair counts, velocity
│   │   ├── rolling_features.py   # Point-in-time velocity windows (1h/6h/1d/3d)
│   │   ├── target_encoder.py     # AMLTargetEncoder — Laplace-smoothed fraud-rate encoding
│   │   └── anomaly_features.py   # IsolationForest unsupervised scorer
│   ├── models/
│   │   ├── trainer.py            # XGBoost trainer with recall_bias_multiplier
│   │   └── evaluator.py          # Metrics, threshold sweep, PR/ROC curves
│   └── visualization/
│       └── eda_plots.py
├── reports/
│   ├── figures/
├── tests/
│   └── test_pipeline.py          # 54 unit tests
└── requirements.txt
```

---

## Architecture

### Stateful Feature Engineering Pipeline

```
Raw CSV (HI-Small_Trans.csv)
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  loader.py  — rename, parse timestamps, dedup, log1p amounts    │
└───────────────────────────┬─────────────────────────────────────┘
                            │  01_clean.parquet
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  splitter.py  — temporal_split(60 / 20 / 20)                    │
│  Chronological windows to match production deployment            │
│   train  (oldest 60%)                                            │
│   val    (middle 20%)                                            │
│   test   (latest 20%)                                            │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  time_features.py  — pure function, no state                    │
│  hour, day_of_week, cyclical sin/cos encodings                  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  NetworkFeatureTransformer  (STATEFUL — fit on train only)      │
│  .fit(train)  ──► compute account stats from train              │
│  .transform(val / test)  ──► map stats via lookup               │
│  Features: sender_fanout, receiver_fanin, pair_count,           │
│            velocity, amount_deviation, is_structured            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  AnomalyScorer  (STATEFUL — fit on all train rows)              │
│  IsolationForest → anomaly_score column                         │
└───────────────────────────┬─────────────────────────────────────┘
                            │  train / val / test parquets
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  AMLTrainer  (XGBoost)                                          │
│  scale_pos_weight = tuned on val PR-AUC (optimal: 1.0 for HI-Small) │
│  recall_bias_multiplier = 1.0–2.0 (production default: 1.5)      │
│  early stopping on val PR-AUC                                   │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  evaluator.py  — PR-AUC, ROC-AUC, threshold sweep table        │
│  evaluate_threshold_sweep() — full precision/recall tradeoff    │
│  select_threshold()         — pick operating point by target    │
│  SHAP TreeExplainer  — global + per-transaction explanations    │
└─────────────────────────────────────────────────────────────────┘
```

### Imbalance Handling

```
NATURAL `scale_pos_weight` (production default)
  Train set ────────────────────────────► XGBoost (loss upweighted by class ratio)
  No synthetic samples created. Fast and stable for production.
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/adhamhamdy3/monitrace-aml.git
cd monitrace-aml
pip install -r requirements.txt
```

### 2. Download Dataset

```
https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
```

Place `HI-Small_Trans.csv` → `data/raw/HI-Small_Trans.csv`

### 3. Run Notebooks in Order

```bash
jupyter lab notebooks/
```

Execute: `01` → `02` → `03` → `04`

### 4. Launch Dashboard

```bash
streamlit run app/dashboard.py
```

Opens at **http://localhost:8501** — three pages:
- **Model Performance** — PR curve, threshold sweep table, feature importance
- **Transaction Scorer** — real-time fraud scoring + SAR narrative
- **SHAP Explorer** — global beeswarm, individual waterfall, feature attributions

---

## Docker

> Docker support is in progress. A `Dockerfile` and `docker-compose.yml`
> will be added in a future commit. To run locally, use the Quick Start
> steps above.

---

## Tests

```bash
python -m pytest tests/ -v
# 54 tests — all should pass in ~10 seconds
```

### Test Coverage

| Module | What is tested |
|--------|----------------|
| `splitter.py` | Temporal ordering, no overlap, stratification |
| `time_features.py` | Feature names, cyclical range [-1,1], binary flags |
| `network_features.py` | Column presence, non-negative counts, unseen account defaults, RuntimeError on unfit |
| `anomaly_features.py` | Score column added, RuntimeError on unfit |
| `trainer.py` | Proba shape, proba range [0,1], feature importance, timing, recall_bias_multiplier (production default: 1.5) |
| `evaluator.py` | Metrics dict, threshold sweep DataFrame, interpretation strings, select_threshold |
| `rolling_features.py` | Point-in-time correctness, NaN safety, velocity ratio, missing column guard |
| `target_encoder.py`   | 17 adversarial leakage tests — val/test labels never influence encoding maps |

---

## CI/CD

Every push and pull request to `main`/`develop` triggers:

```
1. lint   — ruff static analysis on src/ tests/ app/
2. test   — unit tests on Python 3.10 and 3.11, with coverage report
3. test   — unit tests on Python 3.10 and 3.11, with coverage report
```

---

## Feature Engineering Summary

| Group | Features (62 total) | Leakage risk |
|-------|---------------------|--------------|
| Temporal (8) | hour, day_of_week, day_of_month, is_weekend, hour_sin/cos, dow_sin/cos | None |
| Amount (2) | amount_paid_log, amount_received_log | None |
| Network (11) | sender_fanout, receiver_fanin, pair_count, tx_counts, avg/std amounts, velocity, ratios, amount_deviation, is_structured | Fit on train only |
| Anomaly (1) | anomaly_score (IsolationForest) | Fit on all train rows |
| Payment + Currency (3) | payment_format_te, payment_currency_te, receiving_currency_te | AMLTargetEncoder fit on train only |

---

## Threshold Analysis & Recall Tuning

Notebook 03 includes a full threshold sweep on the validation set showing the complete
precision/recall/F1/alert-volume tradeoff at every decision threshold.
Three operating points are evaluated:

| Strategy | Threshold | Precision | Recall | F1 |
|----------|-----------|-----------|--------|----|
| Frozen production threshold | 0.2693 | 0.739 | 0.480 | 0.582 |
| More conservative threshold | 0.4358 | 0.858 | 0.409 | 0.554 |
| Aggressive recall-biased threshold | 0.0026 | 0.040 | 0.926 | 0.077 |

The `recall_bias_multiplier` in `AMLTrainer` scales `scale_pos_weight`
beyond the natural class ratio, making the model itself more sensitive
during training — complementary to threshold-based tuning.

Production benchmarking freezes the chosen threshold from validation before
any test-set metric is computed.

---

## Known Limitations

1. **Short time window (18 days):** Long-horizon behavioral
   features (monthly cycles, seasonality) cannot be learned
   from the IBM HI-Small dataset.
2. **Synthetic data:** Transfer to production requires
   threshold recalibration on real transaction distributions.
3. **payment_format dominance:** `payment_format_te` accounts
   for ~40% gain importance. The model achieves PR-AUC ≈ 0.32
   without it — performance depends heavily on this one signal.
4. **No GNN comparison:** GNN models (PNA) can improve F1 by
   ~10pp per the NeurIPS 2023 paper baseline; not implemented here.
5. **Structuring range is currency-blind:** `is_structured`
   uses a fixed $8k–$10k BSA range regardless of currency.
   Policy calibration per currency is required for deployment.
6. **F1 gap vs paper baseline:** The NeurIPS 2023 paper's
   GFP+XGBoost achieves F1=63.23% on HI-Small using IBM's
   proprietary Graph Feature Preprocessor, which computes
   scatter-gather patterns, temporal cycles, and simple cycles
   via parallel graph algorithms. This project achieves
   F1=56.48% using custom feature engineering (rolling windows,
   network statistics, IsolationForest anomaly score). The
   6.75 pp gap reflects the absence of GFP cycle-counting
   features, not a methodological error.

---

## Dataset Citation

```bibtex
@inproceedings{altman2023amlworld,
  title     = {Realistic Synthetic Financial Transactions for Anti-Money Laundering Models},
  author    = {Altman, Erik and Blanuša, Jovan and von Niederhäusern, Luc and
               Egressy, Béni and Anghel, Andreea and Atasu, Kubilay},
  booktitle = {NeurIPS 2023 Datasets and Benchmarks Track},
  year      = {2023},
  url       = {https://arxiv.org/abs/2306.16424}
}
```

---

## License

MIT License — see `LICENSE`.
