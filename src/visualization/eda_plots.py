"""
eda_plots.py
------------
Reusable EDA plotting utilities for MoniTrace notebooks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ── colour palette (accessible) ──────────────────────────────────────────────
BLUE   = "#2563EB"
RED    = "#DC2626"
GREY   = "#6B7280"
PALETTE = [BLUE, RED]


def plot_class_distribution(df: pd.DataFrame, label_col: str = "is_laundering",
                             save_path: str | Path | None = None) -> None:
    counts = df[label_col].value_counts().sort_index()
    labels = ["Normal", "Fraud"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(labels, counts.values, color=PALETTE, edgecolor="white")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v * 1.01, f"{v:,}", ha="center", fontsize=10)
    axes[0].set_title("Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Count")

    axes[1].pie(counts.values, labels=labels, colors=PALETTE,
                autopct="%1.3f%%", startangle=90, textprops={"fontsize": 11})
    axes[1].set_title("Fraud Rate", fontweight="bold")

    plt.tight_layout()
    _save_or_show(save_path)


def plot_payment_format_fraud(df: pd.DataFrame, label_col: str = "is_laundering",
                               save_path: str | Path | None = None) -> None:
    pf = (
        df.groupby("payment_format")[label_col]
        .agg(["mean", "sum", "count"])
        .rename(columns={"mean": "fraud_rate", "sum": "n_fraud", "count": "n_total"})
        .sort_values("fraud_rate", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(pf.index, pf["fraud_rate"] * 100, color=RED, alpha=0.8)
    axes[0].set_title("Fraud Rate by Payment Format", fontweight="bold")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(pf.index, pf["n_total"], color=BLUE, alpha=0.7, label="All")
    axes[1].bar(pf.index, pf["n_fraud"], color=RED, alpha=0.9, label="Fraud")
    axes[1].set_title("Transaction Count by Payment Format", fontweight="bold")
    axes[1].set_ylabel("Count")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_or_show(save_path)


def plot_amount_distribution(df: pd.DataFrame, label_col: str = "is_laundering",
                              save_path: str | Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col in zip(axes, ["amount_paid_log", "amount_received_log"]):
        ax.hist(df.loc[df[label_col] == 0, col], bins=60, alpha=0.6,
                color=BLUE, label="Normal", density=True)
        ax.hist(df.loc[df[label_col] == 1, col], bins=60, alpha=0.6,
                color=RED, label="Fraud", density=True)
        ax.set_title(f"Distribution: {col}", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_or_show(save_path)


def plot_time_fraud_rate(df: pd.DataFrame, label_col: str = "is_laundering",
                          save_path: str | Path | None = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hr = df.groupby("hour")[label_col].mean() * 100
    axes[0].plot(hr.index, hr.values, marker="o", color=BLUE, lw=2)
    axes[0].fill_between(hr.index, hr.values, alpha=0.15, color=BLUE)
    axes[0].set_title("Fraud Rate by Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].grid(alpha=0.3)

    dom = df.groupby("day_of_month")[label_col].mean() * 100
    axes[1].bar(dom.index, dom.values, color=BLUE, alpha=0.8)
    axes[1].set_title("Fraud Rate by Day of Month", fontweight="bold")
    axes[1].set_xlabel("Day of Month")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_or_show(save_path)


def plot_network_feature_comparison(
    df: pd.DataFrame,
    features: list[str],
    label_col: str = "is_laundering",
    save_path: str | Path | None = None,
) -> None:
    n = len(features)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        for lbl, color, name in [(0, BLUE, "Normal"), (1, RED, "Fraud")]:
            vals = df.loc[df[label_col] == lbl, feat].clip(upper=df[feat].quantile(0.99))
            axes[i].hist(vals, bins=40, alpha=0.6, color=color,
                         label=name, density=True)
        axes[i].set_title(feat, fontweight="bold")
        axes[i].set_ylabel("Density")
        axes[i].legend(fontsize=8)
        axes[i].grid(alpha=0.3)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Network Features: Fraud vs Normal", y=1.02,
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save_or_show(save_path)


def _save_or_show(path: str | Path | None) -> None:
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Figure saved to {path}")
    plt.show()
