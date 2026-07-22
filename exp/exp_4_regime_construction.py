"""
Experiment 4: LOBSTER Empirical Regime Construction.

Constructs 5-second-window panels and Hill-based tail-risk regimes
for AAPL, MSFT, and INTC from synthetic LOBSTER data.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from data.synthetic_lobster import generate_lobster_day
from src.lobster_preprocessing import (
    apply_session_filter,
    build_5s_windows,
    compute_normalized_flow,
)
from src.regime_construction import (
    split_into_blocks,
    estimate_block_hills,
    classify_regimes,
    attach_regime_to_windows,
    compute_trade_size_thresholds,
    assign_size_categories,
    summarize_regime_diagnostics,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)

STOCKS = ["AAPL", "MSFT", "INTC"]
DATES = pd.bdate_range("2026-04-01", "2026-05-01").strftime("%Y-%m-%d").tolist()
print(f"Trading dates: {DATES[0]} to {DATES[-1]}, total={len(DATES)}")


def process_stock(stock: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build 5-second window panel and regime classification for one stock.

    Parameters
    ----------
    stock : str — ticker

    Returns
    -------
    (window_panel, block_table) — regime-labeled panels
    """
    print(f"\n=== Processing {stock} ===")
    day_panels: list[pd.DataFrame] = []

    for date in DATES:
        seed = hash((stock, date)) % (2**31)
        try:
            messages, book = generate_lobster_day(stock, date, seed)
            messages, book = apply_session_filter(messages, book)
            windows = build_5s_windows(messages, book)
            windows = compute_normalized_flow(windows)
            windows["day"] = date
            windows["stock"] = stock
            day_panels.append(windows)
        except Exception as e:
            print(f"  [{date}] ERROR: {e}")

    if not day_panels:
        print(f"  No data for {stock}")
        return pd.DataFrame(), pd.DataFrame()

    full_panel = pd.concat(day_panels, ignore_index=True)
    print(f"  Total windows: {len(full_panel):,} (expected ~{len(DATES)*3960:,})")

    # Recompute normalized flow stock-wide (paper uses global stock median)
    nonzero = full_panel.loc[full_panel["abs_Q"] > 0, "abs_Q"].values
    if len(nonzero) > 0:
        med = float(np.median(nonzero))
        full_panel["X"] = full_panel["abs_Q"] / med
        full_panel["q"] = np.where(
            full_panel["Q"] != 0,
            np.sign(full_panel["Q"]) * np.log1p(full_panel["X"]),
            0.0
        )
        full_panel["median_nonzero_abs_Q"] = med

    # Assign blocks and estimate Hill indices
    full_panel = split_into_blocks(full_panel)
    block_table = estimate_block_hills(full_panel, min_nonzero=80)
    block_table = classify_regimes(block_table)
    full_panel = attach_regime_to_windows(full_panel, block_table)

    # Trade-size thresholds
    c_090, c_0975 = compute_trade_size_thresholds(full_panel)
    print(f"  c_0.90={c_090:.1f}, c_0.975={c_0975:.1f}")
    full_panel = assign_size_categories(full_panel, c_090, c_0975)

    # Store thresholds as attributes via metadata column
    full_panel["c_090"] = c_090
    full_panel["c_0975"] = c_0975

    # Diagnostics
    diag = summarize_regime_diagnostics(full_panel, block_table)
    diag["stock"] = stock
    print(diag.to_string(index=False))

    # Regime block counts
    for regime in ["HeavyTail", "MiddleTail", "LightTail"]:
        n = (block_table["regime"] == regime).sum()
        print(f"  {regime}: {n} blocks")

    # Save outputs
    full_panel.to_parquet(RESULTS_DIR / f"exp4_{stock}_window_panel.parquet")
    block_table.to_csv(RESULTS_DIR / f"exp4_{stock}_block_table.csv", index=False)
    diag.to_csv(RESULTS_DIR / f"exp4_{stock}_diagnostics.csv", index=False)

    # --- Plot Hill distribution by regime ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for regime, color in [("HeavyTail", "red"), ("MiddleTail", "orange"), ("LightTail", "blue")]:
        vals = block_table.loc[block_table["regime"] == regime, "alpha_hat"].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=15, alpha=0.6, color=color, label=regime)
    ax.set_xlabel("Hill estimate α̂")
    ax.set_ylabel("Count")
    ax.set_title(f"{stock}: Block-level Hill estimates by regime")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"exp4_{stock}_hill_histogram.png", dpi=100)
    plt.close()

    # --- Plot p99 X by regime ---
    fig, ax = plt.subplots(figsize=(6, 4))
    regime_order = ["HeavyTail", "MiddleTail", "LightTail"]
    p99_vals = []
    for r in regime_order:
        wp_r = full_panel[full_panel["regime"] == r]
        p99_vals.append(float(np.percentile(wp_r["X"].dropna(), 99)) if len(wp_r) > 0 else 0)
    bars = ax.bar(regime_order, p99_vals, color=["red", "orange", "blue"])
    ax.set_ylabel("p99 Normalized flow X")
    ax.set_title(f"{stock}: p99 X by regime")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"exp4_{stock}_p99X_regime.png", dpi=100)
    plt.close()

    return full_panel, block_table


def run_experiment_4() -> None:
    """Run regime construction for AAPL, MSFT, and INTC."""
    summary_rows: list[pd.DataFrame] = []
    all_panels: dict[str, pd.DataFrame] = {}

    for stock in STOCKS:
        panel, blocks = process_stock(stock)
        if not panel.empty:
            all_panels[stock] = panel
            diag = summarize_regime_diagnostics(panel, blocks)
            diag["stock"] = stock
            summary_rows.append(diag)

    if summary_rows:
        full_summary = pd.concat(summary_rows, ignore_index=True)
        full_summary.to_csv(RESULTS_DIR / "exp4_all_stocks_diagnostics.csv", index=False)
        print("\n=== Cross-stock regime diagnostics ===")
        print(full_summary.to_string(index=False))

    print(f"\nExperiment 4 complete. Outputs in {RESULTS_DIR}")


if __name__ == "__main__":
    run_experiment_4()
