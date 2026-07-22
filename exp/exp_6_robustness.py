"""
Experiment 6: Empirical Robustness and Cross-Stock Heterogeneity.

Replicates regime construction and regressions for MSFT and INTC
to verify that heavy-tail regime signatures generalize beyond AAPL.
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

from src.empirical_regressions import (
    compute_forward_outcomes,
    run_return_regression,
    run_spread_regression,
    compute_nonparametric_binned_impact,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

STOCKS = ["MSFT", "INTC"]
HORIZONS_S = [10, 30, 60, 300]
HAC_LAGS = {h: max(12, h // 5) for h in HORIZONS_S}


def load_or_build_panel(stock: str) -> pd.DataFrame:
    """Load or build the window panel for a stock."""
    panel_file = RESULTS_DIR / f"exp4_{stock}_window_panel.parquet"
    if panel_file.exists():
        print(f"Loading {stock} panel from parquet ...")
        return pd.read_parquet(panel_file)

    print(f"Panel not found for {stock}. Running exp4 pipeline ...")
    from exp.exp_4_regime_construction import process_stock
    panel, _ = process_stock(stock)
    return panel


def format_coefficient_table(
    results: dict[int, dict], keys: list[str], horizons: list[int] = HORIZONS_S
) -> pd.DataFrame:
    """Format regression results into a readable table."""
    rows: list[dict] = []
    for key in keys:
        row: dict = {"coefficient": key}
        for h in horizons:
            params = results.get(h, {}).get("params", {})
            tvals = results.get(h, {}).get("tvalues", {})
            row[f"coef_{h}s"] = params.get(key, np.nan)
            row[f"t_{h}s"] = tvals.get(key, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def run_stock_analysis(stock: str) -> dict:
    """
    Full analysis pipeline for one stock.

    Parameters
    ----------
    stock : str — ticker

    Returns
    -------
    dict with return_results, spread_results, diagnostic summary
    """
    print(f"\n=== Experiment 6: {stock} ===")
    panel = load_or_build_panel(stock)
    if panel.empty:
        print(f"  No data for {stock}")
        return {}

    print(f"  Panel shape: {panel.shape}")
    panel = compute_forward_outcomes(panel, HORIZONS_S)
    panel["day"] = panel["day"].astype(str)

    return_results: dict[int, dict] = {}
    spread_results: dict[int, dict] = {}

    for h_s in HORIZONS_S:
        R_col = f"R_{h_s}s"
        dS_col = f"dS_{h_s}s"
        lags = HAC_LAGS[h_s]

        rr = run_return_regression(panel, R_col, lags)
        sr = run_spread_regression(panel, dS_col, lags)

        return_results[h_s] = rr
        spread_results[h_s] = sr

        print(f"  h={h_s}s: n={rr.get('nobs','?')}, R2={rr.get('rsquared', np.nan):.4f}")

    # --- Coefficient tables ---
    ret_keys = ["q", "q_HT", "q_LT", "q_ML", "q_EX", "q_ML_HT", "q_EX_HT", "q_ML_LT", "q_EX_LT"]
    ret_table = format_coefficient_table(return_results, ret_keys)
    ret_table.to_csv(RESULTS_DIR / f"exp6_{stock}_return_regression.csv", index=False)

    sp_keys = ["ModerateLarge", "Extreme", "HeavyTail", "LightTail",
               "ML_HT", "EX_HT", "ML_LT", "EX_LT"]
    sp_table = format_coefficient_table(spread_results, sp_keys)
    sp_table.to_csv(RESULTS_DIR / f"exp6_{stock}_spread_regression.csv", index=False)

    print(f"  {stock} Return Regression:")
    print(ret_table.to_string(index=False))
    print(f"  {stock} Spread Regression:")
    print(sp_table.to_string(index=False))

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, keys, coef_dicts, title in [
        (axes[0],
         [("q_ML_HT", "HT×ML", "r-o"), ("q_EX_HT", "HT×EX", "r--s"),
          ("q_ML_LT", "LT×ML", "b-o"), ("q_EX_LT", "LT×EX", "b--s")],
         return_results,
         f"{stock}: Return Regression"),
        (axes[1],
         [("ML_HT", "HT×ML", "r-o"), ("EX_HT", "HT×EX", "r--s"),
          ("ML_LT", "LT×ML", "b-o"), ("EX_LT", "LT×EX", "b--s")],
         spread_results,
         f"{stock}: Spread Regression"),
    ]:
        for key, lbl, fmt in keys:
            vals = [coef_dicts.get(h, {}).get("params", {}).get(key, np.nan) for h in HORIZONS_S]
            ax.plot(HORIZONS_S, vals, fmt, ms=6, label=lbl)
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Horizon (s)")
        ax.set_ylabel("Coefficient")
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"exp6_{stock}_interaction_coefs.png", dpi=100)
    plt.close()

    return {"return_results": return_results, "spread_results": spread_results}


def run_experiment_6() -> None:
    """Run cross-stock robustness experiment for MSFT and INTC."""
    all_results: dict[str, dict] = {}

    for stock in STOCKS:
        res = run_stock_analysis(stock)
        if res:
            all_results[stock] = res

    # --- Cross-stock comparison plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_flat = axes.flatten()

    for ax_idx, h_s in enumerate(HORIZONS_S):
        ax = axes_flat[ax_idx]
        for stock, res in all_results.items():
            rr = res.get("return_results", {})
            for key, lbl, fmt in [
                ("q_EX_HT", f"{stock} HT×EX", "o-"),
                ("q_ML_HT", f"{stock} HT×ML", "s--"),
            ]:
                coef = rr.get(h_s, {}).get("params", {}).get(key, np.nan)
                if np.isfinite(coef):
                    ax.bar(
                        f"{stock}\n{lbl.split()[1]}",
                        coef,
                        alpha=0.7,
                        label=f"{stock} {lbl.split()[1]}" if ax_idx == 0 else ""
                    )
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_title(f"h={h_s}s: Return Interaction")
        ax.set_ylabel("Coefficient")
        if ax_idx == 0:
            ax.legend(fontsize=7)

    plt.suptitle("Cross-Stock Comparison: Heavy-Tail Return Interactions", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp6_cross_stock_comparison.png", dpi=100)
    plt.close()

    print(f"\nExperiment 6 complete. Outputs in {RESULTS_DIR}")


if __name__ == "__main__":
    run_experiment_6()
