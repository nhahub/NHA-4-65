"""
evaluator.py
------------
Evaluation suite for the MoniTrace XGBoost AML classifier.

Key functions
-------------
evaluate()                  — single threshold metrics (best F1)
evaluate_threshold_sweep()  — full precision/recall table across thresholds
plot_threshold_sweep()      — visualise the tradeoff curve
plot_precision_recall()     — PR curve with optimal threshold marked
plot_roc()                  — ROC curve
plot_confusion_matrix()     — confusion matrix at a chosen threshold
plot_feature_importance()   — horizontal bar chart of feature gains
"""

from __future__ import annotations

from pathlib import Path

import warnings
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=".*parseString.*",
    module="matplotlib\\._fontconfig_pattern",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=".*resetCache.*",
    module="matplotlib\\._fontconfig_pattern",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=".*enablePackrat.*",
    module="matplotlib\\._mathtext",
)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


# ── single-threshold evaluation ───────────────────────────────────────────────

def evaluate(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    *,
    threshold: float | None = None,
    print_report: bool = True,
    label: str = "XGBoost",
    optimize_for: str = "f1",   # "f1" | "f2"  — f2 weights recall twice as much
) -> dict:
    """
    Compute AML evaluation metrics at the threshold that maximises F1 or F2.

    optimize_for="f2" is recommended when recall matters more than precision
    (e.g. regulatory requirement to catch a minimum % of fraud).

    Returns a dict with keys:
        roc_auc, pr_auc, f1, f2, mcc, precision, recall, threshold, fpr_at_threshold
    """
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc  = average_precision_score(y_true, y_prob)

    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)

    if optimize_for == "f2":
        # F2 weights recall twice as much as precision: β=2
        scores = (1 + 4) * prec * rec / (4 * prec + rec + 1e-9)
    else:
        scores = 2 * prec * rec / (prec + rec + 1e-9)

    if threshold is None:
        best_idx = int(np.argmax(scores))
        best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    else:
        best_threshold = float(threshold)

    y_pred = (y_prob >= best_threshold).astype(int)
    tp = int(((y_pred == 1) & (np.asarray(y_true) == 1)).sum())
    fp = int(((y_pred == 1) & (np.asarray(y_true) == 0)).sum())
    fn = int(((y_pred == 0) & (np.asarray(y_true) == 1)).sum())
    best_precision = float(tp / max(tp + fp, 1))
    best_recall = float(tp / max(tp + fn, 1))
    best_f1  = float(fbeta_score(y_true, y_pred, beta=1, zero_division=0))
    best_f2  = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
    mcc      = float(matthews_corrcoef(y_true, y_pred))

    tn = int(((y_pred == 0) & (np.asarray(y_true) == 0)).sum())
    fp = int(((y_pred == 1) & (np.asarray(y_true) == 0)).sum())
    fpr = round(fp / max(fp + tn, 1), 6)

    results = dict(
        roc_auc          = round(roc_auc, 4),
        pr_auc           = round(pr_auc, 4),
        f1               = round(best_f1, 4),
        f2               = round(best_f2, 4),
        mcc              = round(mcc, 4),
        precision        = round(best_precision, 4),
        recall           = round(best_recall, 4),
        threshold        = round(best_threshold, 4),
        fpr_at_threshold = fpr,
        optimized_for    = optimize_for,
    )

    if print_report:
        _print_summary(results, y_true, y_prob, best_threshold, label)

    return results


def tune_threshold_on_validation(
    y_val: np.ndarray | pd.Series,
    y_val_prob: np.ndarray,
    *,
    optimize_for: str = "f2",
) -> float:
    """
    Select threshold using validation labels/probabilities only.

    This prevents threshold contamination of the held-out test set.
    """
    val_res = evaluate(
        y_val,
        y_val_prob,
        threshold=None,
        print_report=False,
        optimize_for=optimize_for,
    )
    return float(val_res["threshold"])


def validation_f1_operating_point(
    y_val: np.ndarray | pd.Series,
    y_val_prob: np.ndarray,
    *,
    print_report: bool = True,
) -> dict:
    """Return the F1-optimal validation operating point without touching test data."""
    return evaluate(
        y_val,
        y_val_prob,
        threshold=None,
        print_report=print_report,
        optimize_for="f1",
    )


def validation_compliance_operating_point(
    y_val: np.ndarray | pd.Series,
    y_val_prob: np.ndarray,
    *,
    target_recall: float = 0.80,
) -> dict:
    """Select a validation-derived threshold that meets a recall target."""
    sweep_df = evaluate_threshold_sweep(y_val, y_val_prob, print_table=False)
    return select_threshold(sweep_df, target_recall=target_recall)


def _print_summary(results, y_true, y_prob, threshold, label="XGBoost"):
    w = 56
    print("\n" + "=" * w)
    print(f"  {label} — Evaluation Summary")
    print("=" * w)
    print(f"  ROC-AUC          : {results['roc_auc']:.4f}")
    print(f"  PR-AUC           : {results['pr_auc']:.4f}")
    print(f"  Best F1          : {results['f1']:.4f}")
    print(f"  Best F2 (recall²): {results['f2']:.4f}")
    print(f"  MCC              : {results['mcc']:.4f}  (robust to extreme imbalance)")
    print(f"  Precision @ thr  : {results['precision']:.4f}")
    print(f"  Recall @ thr     : {results['recall']:.4f}")
    print(f"  FPR @ threshold  : {results['fpr_at_threshold']:.6f}")
    print(f"  Optimal Threshold: {results['threshold']:.4f}  (optimized for {results['optimized_for'].upper()})")
    print("-" * w)
    y_pred = (y_prob >= threshold).astype(int)
    print(classification_report(y_true, y_pred, target_names=["Normal", "Fraud"]))
    print("=" * w + "\n")


# ── multi-threshold sweep ─────────────────────────────────────────────────────

def evaluate_threshold_sweep(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    *,
    min_precision_floor: float = 0.15,
    n_points: int = 30,
    print_table: bool = True,
) -> pd.DataFrame:
    """
    Evaluate the model at a sample of probability thresholds and return a
    DataFrame showing the precision-recall-F1 tradeoff.

    Each row is one operating point. A compliance team uses this table to
    pick the threshold that matches their analyst capacity — lower threshold
    = more fraud caught, more false alarms.

    Parameters
    ----------
    min_precision_floor : float
        Rows where precision falls below this value are excluded from the
        printed table.
    n_points : int
        Number of representative thresholds to evaluate (default 30).
        The full ~1M-threshold loop is avoided entirely — all statistics
        are derived from the prec/rec arrays sklearn already returns,
        making this O(N log N) instead of O(N²).

    Returns
    -------
    pd.DataFrame with columns:
        threshold, precision, recall, f1, tp, fp, fn, fpr,
        alerts_per_1k, fraud_caught_pct, interpretation, recommended
    """
    y_true = np.asarray(y_true)
    # sklearn computes prec/rec/thresholds in O(N log N) — no loop needed
    prec_full, rec_full, thresh_full = precision_recall_curve(y_true, y_prob)
    f1s_full = 2 * prec_full * rec_full / (prec_full + rec_full + 1e-9)

    n_fraud = int(y_true.sum())
    n_total = len(y_true)
    n_normal = n_total - n_fraud

    # ── subsample to n_points evenly-spaced indices (fast, no loop over 1M rows)
    # Always include the best-F1 index so the recommended row is always present.
    best_f1_full_idx = int(np.argmax(f1s_full[:-1]))  # exclude last (recall=0 point)
    usable = len(thresh_full)  # thresholds array is 1 shorter than prec/rec
    step = max(1, usable // n_points)
    indices = list(range(0, usable, step))
    if best_f1_full_idx not in indices:
        indices.append(best_f1_full_idx)
    indices = sorted(set(indices))

    # ── vectorised stats — derive TP/FP from prec/rec directly (no per-row predict)
    # From definitions:  TP = rec  * n_fraud
    #                    FP = TP / prec - TP  (when prec > 0)
    #                    FN = n_fraud - TP
    #                    TN = n_normal - FP
    rows = []
    for i in indices:
        p   = float(prec_full[i])
        r   = float(rec_full[i])
        f1  = float(f1s_full[i])
        t   = float(thresh_full[i])

        tp  = round(r * n_fraud)
        fp  = round(tp / p - tp) if p > 1e-9 else n_normal
        fn  = n_fraud - tp
        tn  = n_normal - fp
        fpr = fp / max(fp + tn, 1)

        rows.append(dict(
            threshold        = round(t, 4),
            precision        = round(p, 3),
            recall           = round(r, 3),
            f1               = round(f1, 3),
            tp               = max(tp, 0),
            fp               = max(fp, 0),
            fn               = max(fn, 0),
            fpr              = round(fpr, 5),
            alerts_per_1k    = round((tp + fp) / n_total * 1000, 2),
            fraud_caught_pct = round(tp / max(n_fraud, 1) * 100, 1),
        ))

    df = pd.DataFrame(rows).reset_index(drop=True)
    df["interpretation"] = df.apply(_interpret_row, axis=1)

    # Mark best F1 row as recommended
    best_f1_idx = df["f1"].idxmax()
    df["recommended"] = False
    df.loc[best_f1_idx, "recommended"] = True

    if print_table:
        _print_sweep_table(df, min_precision_floor, best_f1_idx)

    return df


def _interpret_row(row: pd.Series) -> str:
    """
    Generate a one-line plain-English description of what a given
    threshold means operationally for a compliance team.
    """
    if row["recall"] < 0.30:
        quality = "Very conservative — misses most fraud"
    elif row["recall"] < 0.45:
        quality = "Conservative — catches about a third of fraud"
    elif row["recall"] < 0.55:
        quality = "Balanced — good F1, manageable alert volume"
    elif row["recall"] < 0.65:
        quality = "Recall-biased — catches majority of fraud, more false alarms"
    else:
        quality = "High-recall — catches most fraud, high false alarm rate"

    return f"{quality}. {row['alerts_per_1k']:.1f} alerts per 1k txns."


def _print_sweep_table(df: pd.DataFrame, min_prec: float, best_idx: int) -> None:
    """Print a formatted sweep table, filtered to rows above the precision floor."""
    printable = df[df["precision"] >= min_prec].copy()

    # Sample ~8 representative rows instead of printing hundreds
    if len(printable) > 8:
        step   = max(1, len(printable) // 8)
        sample = printable.iloc[::step].copy()
        # Always include the best-F1 row
        if best_idx in printable.index and best_idx not in sample.index:
            sample = pd.concat([sample, printable.loc[[best_idx]]]).sort_index()
    else:
        sample = printable

    print("\n" + "=" * 100)
    print("  Threshold Sweep — Precision / Recall Tradeoff")
    print("  (Only rows with precision >= {:.0%} shown)".format(min_prec))
    print("=" * 100)
    header = (f"  {'Threshold':>10}  {'Precision':>10}  {'Recall':>7}  "
              f"{'F1':>6}  {'TP':>5}  {'FP':>6}  {'Alerts/1k':>10}  "
              f"{'Fraud%':>7}  {'Rec?':>5}  Interpretation")
    print(header)
    print("-" * 100)
    for idx, row in sample.iterrows():
        rec_marker = "<-- BEST F1" if row["recommended"] else ""
        print(
            f"  {row['threshold']:>10.4f}  {row['precision']:>10.3f}  "
            f"{row['recall']:>7.3f}  {row['f1']:>6.3f}  {row['tp']:>5}  "
            f"{row['fp']:>6}  {row['alerts_per_1k']:>10.1f}  "
            f"{row['fraud_caught_pct']:>6.1f}%  {rec_marker:>10}  "
            f"{row['interpretation']}"
        )
    print("=" * 100)
    print()


# ── threshold selection helper ────────────────────────────────────────────────

def resolve_operating_threshold(
    sweep_df: pd.DataFrame,
    evaluation_config: dict | None = None,
    *,
    target_recall: float | None = None,
    min_precision: float | None = None,
) -> dict:
    """Resolve the operating threshold from either a frozen config or sweep logic."""
    if evaluation_config is not None:
        evaluation = evaluation_config.get("evaluation", evaluation_config)
        if not evaluation.get("optimize_threshold", True):
            frozen_threshold = evaluation.get("frozen_threshold")
            if frozen_threshold is None:
                raise ValueError("frozen_threshold must be provided when optimize_threshold is False")
            match = sweep_df[sweep_df["threshold"] == float(frozen_threshold)]
            if match.empty:
                # Fall back to the nearest available threshold when the exact value is absent.
                closest_idx = (sweep_df["threshold"] - float(frozen_threshold)).abs().idxmin()
                match = sweep_df.iloc[[closest_idx]]
            return match.iloc[0].to_dict()

    return select_threshold(sweep_df, target_recall=target_recall, min_precision=min_precision)


def select_threshold(
    sweep_df: pd.DataFrame,
    target_recall: float | None = None,
    min_precision: float | None = None,
) -> dict:
    """
    Given the output of evaluate_threshold_sweep(), pick the best operating
    point subject to an optional recall target or precision floor.

    Examples
    --------
    # Highest F1 (default — no constraints)
    select_threshold(sweep_df)

    # At least 50% recall, then maximise precision
    select_threshold(sweep_df, target_recall=0.50)

    # At least 35% precision, then maximise recall
    select_threshold(sweep_df, min_precision=0.35)
    """
    df = sweep_df.copy()

    if target_recall is not None:
        # Find the row closest to the target recall
        df = df[df["recall"] >= target_recall]
        if df.empty:
            raise ValueError(
                f"No threshold achieves recall >= {target_recall:.2f}. "
                f"Maximum recall in sweep: {sweep_df['recall'].max():.3f}"
            )
        # Among rows that meet recall, pick the one with highest precision
        chosen = df.loc[df["precision"].idxmax()]
    elif min_precision is not None:
        df = df[df["precision"] >= min_precision]
        if df.empty:
            raise ValueError(
                f"No threshold achieves precision >= {min_precision:.2f}."
            )
        chosen = df.loc[df["recall"].idxmax()]
    else:
        # Default: best F1
        chosen = sweep_df.loc[sweep_df["f1"].idxmax()]

    result = chosen.to_dict()
    print("\n  Selected operating point:")
    print(f"    Threshold  : {result['threshold']:.4f}")
    print(f"    Precision  : {result['precision']:.3f}")
    print(f"    Recall     : {result['recall']:.3f}")
    print(f"    F1         : {result['f1']:.3f}")
    print(f"    Alerts/1k  : {result['alerts_per_1k']:.1f}")
    print(f"    Fraud caught: {result['fraud_caught_pct']:.1f}%")
    print(f"    Interpretation: {result['interpretation']}\n")
    return result


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_threshold_sweep(
    sweep_df: pd.DataFrame,
    chosen_threshold: float | None = None,
    save_path: str | Path | None = None,
) -> None:
    """
    Four-panel figure showing how precision, recall, F1, and alert volume
    change as the decision threshold is varied.

    This is the primary diagnostic chart for threshold selection.
    """
    df = sweep_df.sort_values("threshold")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: precision and recall vs threshold
    axes[0, 0].plot(df["threshold"], df["precision"], color="#2563EB", lw=2, label="Precision")
    axes[0, 0].plot(df["threshold"], df["recall"],    color="#DC2626", lw=2, label="Recall")
    axes[0, 0].plot(df["threshold"], df["f1"],        color="#16A34A", lw=2, linestyle="--", label="F1")
    if chosen_threshold:
        axes[0, 0].axvline(chosen_threshold, color="black", linestyle=":", lw=1.5,
                           label=f"Chosen ({chosen_threshold:.3f})")
    axes[0, 0].set_title("Precision / Recall / F1 vs Threshold", fontweight="bold")
    axes[0, 0].set_xlabel("Threshold")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Panel 2: alerts per 1,000 transactions
    axes[0, 1].plot(df["threshold"], df["alerts_per_1k"], color="#D97706", lw=2)
    if chosen_threshold:
        axes[0, 1].axvline(chosen_threshold, color="black", linestyle=":", lw=1.5)
    axes[0, 1].set_title("Alert Volume vs Threshold", fontweight="bold")
    axes[0, 1].set_xlabel("Threshold")
    axes[0, 1].set_ylabel("Alerts per 1,000 transactions")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].set_yscale("log")

    # Panel 3: fraud caught percentage
    axes[1, 0].plot(df["threshold"], df["fraud_caught_pct"], color="#DC2626", lw=2)
    if chosen_threshold:
        axes[1, 0].axvline(chosen_threshold, color="black", linestyle=":", lw=1.5,
                           label=f"Chosen ({chosen_threshold:.3f})")
        closest_idx = (df["threshold"] - chosen_threshold).abs().idxmin()
        axes[1, 0].axhline(df.loc[closest_idx, "fraud_caught_pct"], color="gray",
                           linestyle="--", lw=1, alpha=0.7)
    axes[1, 0].set_title("% of Fraud Caught vs Threshold", fontweight="bold")
    axes[1, 0].set_xlabel("Threshold")
    axes[1, 0].set_ylabel("Fraud caught (%)")
    axes[1, 0].grid(alpha=0.3)

    # Panel 4: precision-recall curve (threshold-agnostic)
    axes[1, 1].plot(df["recall"], df["precision"], color="#2563EB", lw=2)
    if chosen_threshold:
        row = df.iloc[(df["threshold"] - chosen_threshold).abs().argsort()[:1]]
        if not row.empty:
            axes[1, 1].scatter(row["recall"], row["precision"], s=120,
                               color="black", zorder=5,
                               label="Chosen point")
    axes[1, 1].set_title("Precision-Recall Curve", fontweight="bold")
    axes[1, 1].set_xlabel("Recall")
    axes[1, 1].set_ylabel("Precision")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(
        "Threshold Analysis — Precision / Recall / Alert Volume Tradeoff",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── cost-sensitive threshold selection ───────────────────────────────────────


def cost_sensitive_threshold(
    sweep_df: pd.DataFrame,
    *,
    cost_missed_fraud: float = 15_000.0,
    cost_false_alert: float = 50.0,
) -> dict:
    """
    Select the decision threshold that minimises total expected operational cost.

    In a real AML operation the two error types have very different costs:

      - A **missed fraud** (false negative) means the transaction completes.
        The cost is the expected loss from the laundering event — typically
        the average flagged transaction amount or a regulatory penalty proxy.
        Default: $15,000 (conservative estimate for mid-size bank).

      - A **false alert** (false positive) means an analyst investigates a
        legitimate transaction.  The cost is the analyst's time.
        Default: $50 (~30 min at a fully-loaded $100/hr analyst cost).

    Total cost at a given threshold:
        C = FN * cost_missed_fraud + FP * cost_false_alert

    The function finds the threshold row in *sweep_df* that minimises C,
    then prints a full cost breakdown and returns the row as a dict.

    Parameters
    ----------
    sweep_df : pd.DataFrame
        Output of ``evaluate_threshold_sweep()``.
    cost_missed_fraud : float
        Per-event cost of a false negative (missed fraud).
    cost_false_alert : float
        Per-event cost of a false positive (analyst investigation).

    Returns
    -------
    dict  with all sweep_df columns plus ``total_cost``, ``fn_cost``,
          ``fp_cost``, and ``cost_ratio`` (FN cost / FP cost).

    Example
    -------
    >>> sweep = evaluate_threshold_sweep(y_val, y_val_prob, print_table=False)
    >>> op = cost_sensitive_threshold(sweep, cost_missed_fraud=15_000, cost_false_alert=50)
    >>> frozen_threshold = op["threshold"]
    """
    df = sweep_df.copy()

    df["fn_cost"]    = df["fn"] * cost_missed_fraud
    df["fp_cost"]    = df["fp"] * cost_false_alert
    df["total_cost"] = df["fn_cost"] + df["fp_cost"]

    best_idx = df["total_cost"].idxmin()
    chosen   = df.loc[best_idx].to_dict()
    chosen["cost_ratio"] = cost_missed_fraud / max(cost_false_alert, 1e-9)

    # ── print summary ────────────────────────────────────────────────────────
    w = 64
    print("\n" + "=" * w)
    print("  Cost-Sensitive Threshold Selection")
    print(f"  cost_missed_fraud = ${cost_missed_fraud:,.0f}  |  "
          f"cost_false_alert = ${cost_false_alert:,.0f}")
    print(f"  Cost ratio (FN/FP): {chosen['cost_ratio']:.0f}×")
    print("=" * w)
    print(f"  Optimal threshold  : {chosen['threshold']:.4f}")
    print(f"  Precision          : {chosen['precision']:.3f}")
    print(f"  Recall             : {chosen['recall']:.3f}")
    print(f"  F1                 : {chosen['f1']:.3f}")
    print(f"  True Positives     : {chosen['tp']:.0f}")
    print(f"  False Positives    : {chosen['fp']:.0f}  → analyst cost  "
          f"${chosen['fp_cost']:>12,.0f}")
    print(f"  False Negatives    : {chosen['fn']:.0f}  → missed fraud  "
          f"${chosen['fn_cost']:>12,.0f}")
    print(f"  Total cost         : ${chosen['total_cost']:>12,.0f}")
    print(f"  Alerts/1k txns     : {chosen['alerts_per_1k']:.1f}")
    print(f"  Fraud caught       : {chosen['fraud_caught_pct']:.1f}%")
    print("-" * w)

    # Show three reference points for context
    print("  Reference points:")
    for tgt_recall in [0.50, 0.70, 0.90]:
        cands = df[df["recall"] >= tgt_recall]
        if cands.empty:
            continue
        row = df.loc[cands["total_cost"].idxmin()]
        marker = " ← optimal" if abs(row["threshold"] - chosen["threshold"]) < 1e-6 else ""
        print(
            f"    recall≥{tgt_recall:.0%}  thr={row['threshold']:.3f}  "
            f"prec={row['precision']:.3f}  cost=${row['total_cost']:,.0f}{marker}"
        )
    print("=" * w + "\n")

    return chosen


def analyst_capacity_threshold(
    sweep_df: pd.DataFrame,
    *,
    analysts: int,
    cases_per_analyst_per_day: int = 20,
    transactions_per_day: int = 500_000,
) -> dict:
    """
    Select the threshold that fits within an analyst team's daily capacity.

    Given the daily transaction volume and team size, compute the maximum
    number of alerts that can be investigated each day, then find the
    highest-recall threshold whose alert volume stays within that budget.

    Among all feasible thresholds (alert volume ≤ capacity), select the one
    with the highest recall (most fraud caught).

    Parameters
    ----------
    sweep_df : pd.DataFrame
        Output of ``evaluate_threshold_sweep()``.
    analysts : int
        Number of full-time AML analysts available.
    cases_per_analyst_per_day : int
        Analyst throughput.  Industry typical: 15–25.
    transactions_per_day : int
        Expected daily transaction volume at the deployment site.

    Returns
    -------
    dict with all sweep_df columns plus ``daily_alert_budget``,
    ``daily_alerts_at_threshold``, and ``headcount_needed``.

    Example
    -------
    >>> sweep = evaluate_threshold_sweep(y_val, y_val_prob, print_table=False)
    >>> op = analyst_capacity_threshold(sweep, analysts=10,
    ...                                 cases_per_analyst_per_day=20,
    ...                                 transactions_per_day=500_000)
    """
    daily_budget = analysts * cases_per_analyst_per_day

    df = sweep_df.copy()
    df["daily_alerts"] = (df["alerts_per_1k"] / 1000) * transactions_per_day
    df["headcount_needed"] = np.ceil(
        df["daily_alerts"] / max(cases_per_analyst_per_day, 1)
    ).astype(int)

    feasible = df[df["daily_alerts"] <= daily_budget]

    if feasible.empty:
        # Capacity can't be met at any threshold — return the highest-threshold
        # row (lowest alert volume) with a warning
        chosen_row = df.loc[df["threshold"].idxmax()]
        chosen = chosen_row.to_dict()
        chosen["daily_alert_budget"]         = daily_budget
        chosen["daily_alerts_at_threshold"]  = chosen["daily_alerts"]
        chosen["headcount_needed"]           = int(
            np.ceil(chosen["daily_alerts"] / max(cases_per_analyst_per_day, 1))
        )
        print(
            f"\n⚠  No threshold fits within the {daily_budget:,} alert/day budget "
            f"({analysts} analysts × {cases_per_analyst_per_day} cases/day).  "
            f"Returning highest-precision threshold as fallback.\n"
        )
        return chosen

    # Among feasible thresholds, maximise recall (most fraud caught within budget)
    best_idx = feasible["recall"].idxmax()
    chosen   = feasible.loc[best_idx].to_dict()
    chosen["daily_alert_budget"]        = daily_budget
    chosen["daily_alerts_at_threshold"] = chosen["daily_alerts"]

    w = 64
    print("\n" + "=" * w)
    print("  Analyst-Capacity Threshold Selection")
    print(f"  {analysts} analysts × {cases_per_analyst_per_day} cases/day "
          f"= {daily_budget:,} alerts/day budget")
    print(f"  Transaction volume: {transactions_per_day:,}/day")
    print("=" * w)
    print(f"  Optimal threshold     : {chosen['threshold']:.4f}")
    print(f"  Precision             : {chosen['precision']:.3f}")
    print(f"  Recall                : {chosen['recall']:.3f}  "
          f"({chosen['fraud_caught_pct']:.1f}% of fraud caught)")
    print(f"  Daily alerts          : {chosen['daily_alerts_at_threshold']:,.0f}  "
          f"(budget: {daily_budget:,})")
    print(f"  Headcount needed      : {chosen['headcount_needed']} analysts")
    print(f"  False Discovery Rate  : {1 - chosen['precision']:.1%}")
    print("=" * w + "\n")

    return chosen


# ── ranking-based evaluation ─────────────────────────────────────────────────

# Why ranking is better than binary classification in AML:
# - AML is about prioritizing investigations, not just flagging.
# - High recall ensures most fraud is captured, even with low precision.
# - Hard thresholds create false certainty; ranking embraces uncertainty.
# - Operational trade-offs: precision vs recall depends on analyst capacity.

def precision_at_k(y_true: np.ndarray | pd.Series, y_scores: np.ndarray, k: int) -> float:
    """
    Precision@K: Among the top K highest-scoring transactions, what fraction are fraud?
    Useful for ranking-based prioritization in AML systems.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    idx = np.argsort(y_scores)[::-1][:k]  # top K by score descending
    n_fraud_top_k = y_true[idx].sum()
    return n_fraud_top_k / k


def recall_at_k(y_true: np.ndarray | pd.Series, y_scores: np.ndarray, k: int) -> float:
    """
    Recall@K: What fraction of total fraud is captured in the top K highest-scoring transactions?
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    n_fraud_total = y_true.sum()
    idx = np.argsort(y_scores)[::-1][:k]
    n_fraud_top_k = y_true[idx].sum()
    return n_fraud_top_k / n_fraud_total


def top_percentile_analysis(y_true: np.ndarray | pd.Series, y_scores: np.ndarray,
                           percentiles: list[float] = [1, 5, 10, 20]) -> pd.DataFrame:
    """
    Analyze fraud capture in top percentiles of risk scores.
    Returns DataFrame with columns: percentile, n_transactions, fraud_caught, fraud_pct
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    n_total = len(y_true)
    n_fraud_total = y_true.sum()
    
    rows = []
    for pct in percentiles:
        n_top = int(np.ceil(n_total * pct / 100))
        idx = np.argsort(y_scores)[::-1][:n_top]
        n_fraud_top = y_true[idx].sum()
        fraud_pct = n_fraud_top / n_fraud_total * 100
        rows.append({
            'percentile': pct,
            'n_transactions': n_top,
            'fraud_caught': n_fraud_top,
            'fraud_pct': fraud_pct
        })
    return pd.DataFrame(rows)


def assign_risk_tiers(y_scores: np.ndarray, method: str = 'fixed', **kwargs) -> np.ndarray:
    """
    Assign risk tiers based on score ranges or percentiles.
    
    method='fixed': Use fixed thresholds (default Low <0.4, Medium 0.4-0.6, High 0.6-0.8, Critical >=0.8)
    method='percentile': Use percentile-based (e.g., top 1% Critical, top 5% High, etc.)
    """
    if method == 'percentile':
        return _assign_risk_tiers_percentile(y_scores, **kwargs)
    else:
        return _assign_risk_tiers_fixed(y_scores, **kwargs)


def _assign_risk_tiers_fixed(y_scores: np.ndarray, tiers: dict = None) -> np.ndarray:
    if tiers is None:
        tiers = {'Low': (0, 0.4), 'Medium': (0.4, 0.6), 'High': (0.6, 0.8), 'Critical': (0.8, 1.0)}
    
    tier_labels = []
    for score in y_scores:
        for tier, (low, high) in tiers.items():
            if low <= score < high or (tier == 'Critical' and score >= high):
                tier_labels.append(tier)
                break
    return np.array(tier_labels)


def _assign_risk_tiers_percentile(y_scores: np.ndarray, percentiles: list = None) -> np.ndarray:
    """
    Assign tiers based on percentiles: top percentiles[0]% Critical, next percentiles[1]-percentiles[0]% High, etc.
    Default: top 1% Critical, next 4% High, next 5% Medium, rest Low.
    """
    if percentiles is None:
        percentiles = [1, 5, 10]
    
    sorted_idx = np.argsort(y_scores)[::-1]
    n = len(y_scores)
    tier_labels = np.full(n, 'Low', dtype=object)
    
    start = 0
    tiers = ['Critical', 'High', 'Medium']
    prev_pct = 0.0
    for i, pct in enumerate(percentiles):
        # Percentiles are cumulative cutoffs (e.g. 1,5,10):
        # Critical=top1%, High=next4%, Medium=next5%.
        band_pct = max(float(pct) - prev_pct, 0.0)
        k = int(np.ceil(n * band_pct / 100))
        end = min(start + k, n)
        tier_labels[sorted_idx[start:end]] = tiers[i]
        start = end
        prev_pct = float(pct)
    return tier_labels


def generate_alert_reasons(row: pd.Series) -> list:
    """
    Generate human-readable reasons for why a transaction triggered an alert.
    Based on key risk indicators from the feature set.
    """
    reasons = []
    
    # Payment format risk
    if row.get('payment_format') == 'ACH':
        reasons.append("ACH payment format (highest fraud rate in dataset)")
    
    # Amount risk
    amount_log = row.get('amount_paid_log', 0)
    if amount_log > 10:  # log(22026) ≈ 10
        reasons.append("Abnormally high transaction amount")
    elif amount_log > 8:  # log(2980) ≈ 8
        reasons.append("Elevated transaction amount")
    
    # Behavioral risk
    if row.get('is_first_time_pair', False):
        reasons.append("First-time sender-receiver pair")
    
    if row.get('sender_fanout', 0) > 20:
        reasons.append("High sender fan-out (many unique receivers)")
    
    if row.get('receiver_fanin', 0) > 20:
        reasons.append("High receiver fan-in (many unique senders)")
    
    if row.get('sender_tx_count', 0) < 5:
        reasons.append("Low sender transaction history")
    
    # Network risk
    if row.get('cross_bank', False):
        reasons.append("Cross-bank transaction")
    
    if row.get('currency_mismatch', False):
        reasons.append("Currency mismatch")
    
    # Structured amount
    if row.get('is_structured', False):
        reasons.append("Structured amount ($8k-$10k range)")
    
    # Anomaly score from IsolationForest.decision_function:
    # lower = more anomalous, higher = more normal.
    anomaly_score = row.get("anomaly_score", None)
    if anomaly_score is not None and anomaly_score < 0:
        reasons.append("Anomalous behavioral pattern (IsolationForest outlier)")
    
    if not reasons:
        reasons.append("XGBoost model risk score")
    
    return reasons


def plot_risk_distribution(
    y_scores: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot risk-score distributions for normal vs fraud transactions."""
    y_scores = np.asarray(y_scores)
    y_true = np.asarray(y_true)

    fraud_scores = y_scores[y_true == 1]
    normal_scores = y_scores[y_true == 0]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(normal_scores, bins=50, alpha=0.7, label="Normal", color="#2563EB", density=True)
    ax.hist(fraud_scores, bins=50, alpha=0.7, label="Fraud", color="#DC2626", density=True)
    ax.set_xlabel("Risk Score")
    ax.set_ylabel("Density")
    ax.set_title("Risk Score Distribution by True Label")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_precision_recall(
    y_true, y_prob, threshold: float, save_path=None, title="Precision-Recall Curve"
) -> None:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    f1s  = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best = int(np.argmax(f1s))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec, prec, lw=2, color="#2563EB", label=f"PR-AUC = {pr_auc:.3f}")
    ax.scatter(rec[best], prec[best], s=120, zorder=5, color="#DC2626",
               label=f"Best F1 = {f1s[best]:.3f}  @  threshold {threshold:.3f}")
    ax.axhline(np.asarray(y_true).mean(), color="gray", linestyle="--", lw=1.2,
               label="Random baseline (fraud rate)")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc(y_true, y_prob, save_path=None, title="ROC Curve") -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, color="#2563EB", label=f"ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_prob, threshold: float, save_path=None) -> None:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Fraud"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix  (threshold = {threshold:.3f})", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_feature_importance(feat_imp: pd.DataFrame, top_n: int = 20,
                             save_path=None) -> None:
    top = feat_imp.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#DC2626" if i == 0 else "#2563EB" for i in range(len(top))]
    ax.barh(top["feature"][::-1], top["importance"][::-1], color=colors[::-1])
    ax.set_xlabel("Importance (gain)", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
