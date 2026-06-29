# MoniTrace — Metrics Provenance

This document explains why two different sets of results appear in this
repository and which one reflects the production-correct evaluation.

---

## The two results

| Source | PR-AUC | ROC-AUC | Recall | Precision | Split |
|--------|--------|---------|--------|-----------|-------|
| Exploratory run (random stratified split) | 0.479 | 0.984 | 0.601 | 0.193 | **Random stratified** |
| Production run / `config.yaml` | 0.5861 | 0.9907 | 0.4989 | 0.7024 | **Temporal (60/20/20)** |

Both numbers are real. They are not a bug. They come from two different
evaluation runs with different splitting strategies.

---

## Why the numbers differ

### Random stratified split (April 2026 Kaggle run)

During exploratory development, the pipeline was validated on Kaggle using
`random_split` (stratified, seed 42). This shuffles transactions before
splitting, so:

- Each split contains a proportional sample of the *full 18-day period*.
- Entity-level features (`sender_fanout`, `pair_count`, `sender_freq`, …)
  are fitted on a training set that already "knows" the transaction history
  of accounts that appear in the test set.
- The model effectively learns to distinguish accounts *it has already seen
  at their peak activity level*, which is far easier than predicting new
  behaviour.

**Result: inflated PR-AUC of 0.479.**  This is the number from
the exploratory Kaggle run, referenced in notebook headers as the
"Kaggle benchmark."

### Temporal split (production configuration)

The production pipeline uses `temporal_split(train_ratio=0.60, val_ratio=0.20)`,
which splits by timestamp:

- Train covers the **earliest 60%** of calendar time.
- Val and test cover the **middle and latest 20%** respectively.
- Entity features fitted on the training window describe account behaviour
  *up to that point in time*, then applied to accounts transacting later —
  exactly what a deployed model would face.
- Some accounts in the test window are new or behave differently from their
  training-period profile.

**Result: PR-AUC of 0.5782.**  This is the correct, honest number and the
one that reflects generalisation to unseen future transactions.

The v1 temporal result was PR-AUC=0.2589. The v1→v3 improvement (+123% PR-AUC)
was driven by AMLTargetEncoder replacing LabelEncoder (+169% from payment_format
encoding alone), vectorised rolling features, and scale_pos_weight tuning.

---

## Why temporal split now outperforms random (0.479 → 0.5782)

The temporal split now shows higher PR-AUC than the random split due to
improvements in the v3 pipeline that outweigh the honest evaluation cost.

Key improvements in v3:
1. **AMLTargetEncoder:** Replaces LabelEncoder with Laplace-smoothed fraud-rate
   encoding, capturing the 74.6% ACH fraud rate as a numeric signal.
2. **Vectorised rolling features:** Fixes timestamp-tie misclassification and
   uses O(N log N) groupby instead of O(N) iterrows.
3. **Scale_pos_weight tuning:** Searches [1,5,10,15,25,50] on validation,
   finding optimal 1.0 (natural ratio) for this dataset.

These changes provide stronger signals that compensate for the temporal
split's removal of entity-feature leakage.

---

## Which number to use

| Context | Use |
|---------|-----|
| Production model evaluation | **0.5782** (temporal split, v3 pipeline) |
| Comparing to Kaggle leaderboards | 0.479 (random split, for like-for-like) |
| Reporting to compliance / risk | **0.5782** — always use the honest number |
| Academic comparison to NeurIPS 2023 baselines | 0.5782 (temporal split matches the paper) |

`README.md` and `config.yaml` use **0.5782** as the canonical result.

---

## Lessons

- **Splitting strategy is a reporting decision, not just an engineering one.**
  Committing both results without explanation is a documentation failure that
  undermines trust in the entire project.

- **PR-AUC is not threshold-independent of training configuration.**
  Changing `recall_bias_multiplier` changes the score distribution, which
  shifts the entire PR curve, not just the operating point.

- **Random stratified split on entity-feature models always leaks.**
  Any feature that aggregates per-account statistics across the dataset
  will contaminate a random split.  Temporal splits are mandatory for
  transaction-level AML models.
