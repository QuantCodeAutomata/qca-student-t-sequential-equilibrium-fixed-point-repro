"""
Experiment 5: AAPL Empirical Price Discovery and Spread Persistence Regressions.

Estimates forward-return and spread-change regressions with regime × size
interactions using the panel built in Experiment 4.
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
DATA_DIR = Path(__file__).parent.parent / "data"

HORIZONS_S = [10, 30, 60, 300]

# HAC lags: max(12, h/5 windows)
HAC_LAGS = {h: max(12, h // 5) for h in HORIZONS_S}


def load_or_build_panel(stock: str = "AAPL") -> pd.DataFrame:
    """
    Load AAPL panel from exp4 parquet; build on-the-fly if missing.

    Parameters
    ----------
    stock : str

    Returns
    -------
    pd.DataFrame — window panel with regime and size columns
    """
    panel_file = RESULTS_DIR / f"exp4_{stock}_window_panel.parquet"
    if panel_file.exists():
        print(f"Loading {stock} panel from {panel_file} ...")
        return pd.read_parquet(panel_file)

    print(f"Panel not found for {stock}. Running exp4 pipeline ...")
    # Import here to avoid circular dependency issues
    from exp.exp_4_regime_construction import process_stock
    panel, _ = process_stock(stock)
    return panel


def run_regressions_for_stock(stock: str) -> dict:
    """
    Run all regressions for a stock.

    Parameters
    ----------
    stock : str — ticker

    Returns
    -------
    dict with return_results, spread_results, np_results
    """
    panel = load_or_build_panel(stock)
    if panel.empty:
        return {}

    # Forward outcomes
    print(f"Computing forward outcomes for {stock} at horizons {HORIZONS_S}s ...")
    panel = compute_forward_outcomes(panel, HORIZONS_S)

    # Ensure day column is present and categorical for FE
    panel["day"] = panel["day"].astype(str)

    # Store return and spread regression results
    return_results: dict[int, dict] = {}
    spread_results: dict[int, dict] = {}
    np_results: dict[int, pd.DataFrame] = {}

    for h_s in HORIZONS_S:
        R_col = f"R_{h_s}s"
        dS_col = f"dS_{h_s}s"
        lags = HAC_LAGS[h_s]
        print(f"  h={h_s}s: lags={lags}", end=" ...")

        rr = run_return_regression(panel, R_col, lags)
        sr = run_spread_regression(panel, dS_col, lags)
        npr = compute_nonparametric_binned_impact(panel, R_col, n_bins=20)

        return_results[h_s] = rr
        spread_results[h_s] = sr
        np_results[h_s] = npr

        print(f" n={rr.get('nobs','?')}, R2={rr.get('rsquared', np.nan):.4f}")

    return {
        "panel": panel,
        "return_results": return_results,
        "spread_results": spread_results,
        "np_results": np_results,
    }


def format_coefficient_table(results: dict[int, dict], keys: list[str]) -> pd.DataFrame:
    """
    Format regression results into a readable coefficient table.

    Parameters
    ----------
    results : dict mapping horizon -> result dict
    keys : list[str] — coefficient names to extract

    Returns
    -------
    pd.DataFrame — rows=keys, cols=horizons
    """
    rows: list[dict] = []
    for key in keys:
        row: dict = {"coefficient": key}
        for h in HORIZONS_S:
            res = results.get(h, {})
            params = res.get("params", {})
            tvals = res.get("tvalues", {})
            coef = params.get(key, np.nan)
            tval = tvals.get(key, np.nan)
            row[f"coef_{h}s"] = coef
            row[f"t_{h}s"] = tval
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiment_5() -> None:
    """Run AAPL forward-return and spread-change regressions."""
    print("=== Experiment 5: AAPL Regressions ===")
    results = run_regressions_for_stock("AAPL")
    if not results:
        print("No results. Exiting.")
        return

    rr = results["return_results"]
    sr = results["spread_results"]
    np_r = results["np_results"]

    # --- Return regression table ---
    ret_keys = ["q", "q_HT", "q_LT", "q_ML", "q_EX", "q_ML_HT", "q_EX_HT", "q_ML_LT", "q_EX_LT"]
    ret_table = format_coefficient_table(rr, ret_keys)
    ret_table.to_csv(RESULTS_DIR / "exp5_aapl_return_regression.csv", index=False)
    print("\n=== AAPL Return Regression Coefficients ===")
    print(ret_table.to_string(index=False))

    # --- Spread regression table ---
    sp_keys = ["ModerateLarge", "Extreme", "HeavyTail", "LightTail",
               "ML_HT", "EX_HT", "ML_LT", "EX_LT"]
    sp_table = format_coefficient_table(sr, sp_keys)
    sp_table.to_csv(RESULTS_DIR / "exp5_aapl_spread_regression.csv", index=False)
    print("\n=== AAPL Spread Regression Coefficients ===")
    print(sp_table.to_string(index=False))

    # --- Nonparametric signed-impact diagnostic ---
    for h_s, np_df in np_r.items():
        if not np_df.empty:
            np_df.to_csv(RESULTS_DIR / f"exp5_aapl_binned_impact_h{h_s}s.csv", index=False)

    # Focus on 300s largest-bin diagnostic
    np_300 = np_r.get(300, pd.DataFrame())
    if not np_300.empty:
        print("\n=== Nonparametric Largest-Bin (h=300s) by Regime ===")
        for regime in ["HeavyTail", "MiddleTail", "LightTail"]:
            sub = np_300[np_300["regime"] == regime]
            if not sub.empty:
                largest = sub.loc[sub["X_mid"].idxmax()]
                print(f"  {regime}: X_mid={largest['X_mid']:.2f}, "
                      f"mean_signed_impact={largest['mean_signed_impact']:.4f}, "
                      f"t_stat={largest['t_stat']:.3f}, n={largest['n_obs']}")

    # --- Plot interaction coefficients across horizons ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ht_coefs_ML = [rr.get(h, {}).get("params", {}).get("q_ML_HT", np.nan) for h in HORIZONS_S]
    ht_coefs_EX = [rr.get(h, {}).get("params", {}).get("q_EX_HT", np.nan) for h in HORIZONS_S]
    lt_coefs_ML = [rr.get(h, {}).get("params", {}).get("q_ML_LT", np.nan) for h in HORIZONS_S]
    lt_coefs_EX = [rr.get(h, {}).get("params", {}).get("q_EX_LT", np.nan) for h in HORIZONS_S]

    axes[0].plot(HORIZONS_S, ht_coefs_ML, "r-o", ms=6, label="HeavyTail × ML")
    axes[0].plot(HORIZONS_S, ht_coefs_EX, "r--s", ms=6, label="HeavyTail × Extreme")
    axes[0].plot(HORIZONS_S, lt_coefs_ML, "b-o", ms=6, label="LightTail × ML")
    axes[0].plot(HORIZONS_S, lt_coefs_EX, "b--s", ms=6, label="LightTail × Extreme")
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("Horizon (s)")
    axes[0].set_ylabel("Coefficient")
    axes[0].set_title("AAPL: Return Regression Interaction Coefs")
    axes[0].legend(fontsize=8)

    sp_ht_ML = [sr.get(h, {}).get("params", {}).get("ML_HT", np.nan) for h in HORIZONS_S]
    sp_ht_EX = [sr.get(h, {}).get("params", {}).get("EX_HT", np.nan) for h in HORIZONS_S]
    sp_lt_ML = [sr.get(h, {}).get("params", {}).get("ML_LT", np.nan) for h in HORIZONS_S]
    sp_lt_EX = [sr.get(h, {}).get("params", {}).get("EX_LT", np.nan) for h in HORIZONS_S]

    axes[1].plot(HORIZONS_S, sp_ht_ML, "r-o", ms=6, label="HeavyTail × ML")
    axes[1].plot(HORIZONS_S, sp_ht_EX, "r--s", ms=6, label="HeavyTail × Extreme")
    axes[1].plot(HORIZONS_S, sp_lt_ML, "b-o", ms=6, label="LightTail × ML")
    axes[1].plot(HORIZONS_S, sp_lt_EX, "b--s", ms=6, label="LightTail × Extreme")
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("Horizon (s)")
    axes[1].set_ylabel("Coefficient")
    axes[1].set_title("AAPL: Spread Regression Interaction Coefs")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp5_aapl_interaction_coefs.png", dpi=100)
    plt.close()

    print(f"\nExperiment 5 complete. Outputs in {RESULTS_DIR}")


if __name__ == "__main__":
    run_experiment_5()
