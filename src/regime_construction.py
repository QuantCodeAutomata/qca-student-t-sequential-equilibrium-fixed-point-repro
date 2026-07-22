"""
Hill-estimator-based liquidity tail-risk regime construction.

Classifies 55-minute intraday blocks into HeavyTail, MiddleTail, and
LightTail regimes using block-level Hill tail indices of nonzero signed flow.

Custom implementation — no standard quant package implements LOBSTER-based
Hill-tail regime construction as described in the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any


# Block boundaries in seconds since midnight (6 blocks of 55 minutes from 10:00)
BLOCK_BOUNDARIES_S: list[int] = [36000, 39300, 42600, 45900, 49200, 52500, 55800]


def hill_estimator(values: np.ndarray, tail_fraction: float = 0.10) -> float:
    """
    Compute the Hill estimator from the top tail_fraction of positive values.

    Convention: sort descending X_(1) >= X_(2) >= ... >= X_(n),
    k = floor(tail_fraction * n),
    alpha_hat = [1/k * sum_{i=1}^{k} (log X_(i) - log X_(k+1))]^{-1}

    Parameters
    ----------
    values : np.ndarray — positive values (nonzero |Q|)
    tail_fraction : float — fraction to use as tail (default 0.10 = top 10%)

    Returns
    -------
    float — Hill estimate, or np.nan if insufficient observations
    """
    pos = values[values > 0]
    n = len(pos)
    k = int(np.floor(tail_fraction * n))
    if k < 2:
        return np.nan

    sorted_desc = np.sort(pos)[::-1]
    X_k1 = sorted_desc[k]  # X_(k+1) — threshold order statistic
    if X_k1 <= 0:
        return np.nan

    log_ratios = np.log(sorted_desc[:k]) - np.log(X_k1)
    mean_log_ratio = log_ratios.mean()
    if mean_log_ratio <= 0:
        return np.nan

    return float(1.0 / mean_log_ratio)


def split_into_blocks(window_panel: pd.DataFrame, block_minutes: int = 55) -> pd.DataFrame:
    """
    Assign each 5-second window to a 55-minute intraday block.

    Block boundaries: 36000, 39300, 42600, 45900, 49200, 52500, 55800 seconds.

    Parameters
    ----------
    window_panel : pd.DataFrame — must have 'window_start', 'day' columns
    block_minutes : int — block duration in minutes (default 55)

    Returns
    -------
    pd.DataFrame with added 'block_id' and 'block_num' columns
    """
    wp = window_panel.copy()
    block_num = np.full(len(wp), -1, dtype=int)
    boundaries = BLOCK_BOUNDARIES_S

    for b in range(6):
        lo, hi = boundaries[b], boundaries[b + 1]
        mask = (wp["window_start"] >= lo) & (wp["window_start"] < hi)
        block_num[mask.values] = b

    wp["block_num"] = block_num
    if "day" in wp.columns:
        wp["block_id"] = wp["day"].astype(str) + "_b" + wp["block_num"].astype(str)
    else:
        wp["block_id"] = "b" + wp["block_num"].astype(str)

    return wp


def estimate_block_hills(
    window_panel: pd.DataFrame, min_nonzero: int = 80
) -> pd.DataFrame:
    """
    Estimate Hill tail index for each 55-minute block.

    Parameters
    ----------
    window_panel : pd.DataFrame — with 'block_id', 'abs_Q', 'day', 'block_num'
    min_nonzero : int — minimum nonzero observations required (default 80)

    Returns
    -------
    pd.DataFrame with columns: block_id, stock, day, block_num, n_nonzero, alpha_hat, flagged
    """
    records: list[dict] = []

    for block_id, grp in window_panel.groupby("block_id"):
        nonzero_vals = grp.loc[grp["abs_Q"] > 0, "abs_Q"].values
        n_nonzero = len(nonzero_vals)
        flagged = n_nonzero < min_nonzero

        alpha_hat = hill_estimator(nonzero_vals) if not flagged else np.nan

        day = grp["day"].iloc[0] if "day" in grp.columns else ""
        block_num = grp["block_num"].iloc[0] if "block_num" in grp.columns else -1
        stock = grp["stock"].iloc[0] if "stock" in grp.columns else ""

        records.append({
            "block_id": block_id,
            "stock": stock,
            "day": day,
            "block_num": int(block_num),
            "n_nonzero": int(n_nonzero),
            "alpha_hat": alpha_hat,
            "flagged": bool(flagged),
        })

    return pd.DataFrame(records)


def classify_regimes(block_table: pd.DataFrame) -> pd.DataFrame:
    """
    Assign HeavyTail/MiddleTail/LightTail regime labels via stock-specific terciles.

    HeavyTail: alpha_hat <= 33rd percentile (lowest Hill = heaviest tail)
    MiddleTail: 33rd < alpha_hat <= 66th
    LightTail:  alpha_hat > 66th (highest Hill = lightest tail)

    Parameters
    ----------
    block_table : pd.DataFrame — output from estimate_block_hills

    Returns
    -------
    pd.DataFrame with added 'regime', 'HeavyTail', 'MiddleTail', 'LightTail' columns
    """
    bt = block_table.copy()
    bt["regime"] = "Unknown"
    bt["HeavyTail"] = 0
    bt["MiddleTail"] = 0
    bt["LightTail"] = 0

    valid = bt[~bt["flagged"] & bt["alpha_hat"].notna()]

    # Compute terciles per stock (or globally if stock column missing)
    group_col = "stock" if "stock" in bt.columns else None

    if group_col is not None:
        for stock, grp in valid.groupby(group_col):
            q33 = float(np.percentile(grp["alpha_hat"], 100 / 3))
            q66 = float(np.percentile(grp["alpha_hat"], 200 / 3))

            heavy_mask = (bt[group_col] == stock) & (bt["alpha_hat"] <= q33)
            middle_mask = (bt[group_col] == stock) & (bt["alpha_hat"] > q33) & (bt["alpha_hat"] <= q66)
            light_mask = (bt[group_col] == stock) & (bt["alpha_hat"] > q66)

            bt.loc[heavy_mask, "regime"] = "HeavyTail"
            bt.loc[middle_mask, "regime"] = "MiddleTail"
            bt.loc[light_mask, "regime"] = "LightTail"
            bt.loc[heavy_mask, "HeavyTail"] = 1
            bt.loc[middle_mask, "MiddleTail"] = 1
            bt.loc[light_mask, "LightTail"] = 1
    else:
        q33 = float(np.percentile(valid["alpha_hat"], 100 / 3))
        q66 = float(np.percentile(valid["alpha_hat"], 200 / 3))
        bt.loc[bt["alpha_hat"] <= q33, "regime"] = "HeavyTail"
        bt.loc[(bt["alpha_hat"] > q33) & (bt["alpha_hat"] <= q66), "regime"] = "MiddleTail"
        bt.loc[bt["alpha_hat"] > q66, "regime"] = "LightTail"
        bt.loc[bt["regime"] == "HeavyTail", "HeavyTail"] = 1
        bt.loc[bt["regime"] == "MiddleTail", "MiddleTail"] = 1
        bt.loc[bt["regime"] == "LightTail", "LightTail"] = 1

    return bt


def attach_regime_to_windows(
    window_panel: pd.DataFrame, block_table: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge regime labels from block_table onto window_panel.

    Parameters
    ----------
    window_panel : pd.DataFrame — with 'block_id' column
    block_table : pd.DataFrame — with 'block_id', 'regime', 'HeavyTail', etc.

    Returns
    -------
    pd.DataFrame — window_panel with regime columns attached
    """
    cols = ["block_id", "regime", "HeavyTail", "MiddleTail", "LightTail",
            "alpha_hat", "flagged"]
    available = [c for c in cols if c in block_table.columns]
    merged = window_panel.merge(block_table[available], on="block_id", how="left")
    return merged


def compute_trade_size_thresholds(window_panel: pd.DataFrame) -> tuple[float, float]:
    """
    Compute stock-specific 90th and 97.5th percentile thresholds from nonzero |Q|.

    Parameters
    ----------
    window_panel : pd.DataFrame — with 'abs_Q' column

    Returns
    -------
    (c_090, c_0975) — trade-size thresholds
    """
    nonzero = window_panel.loc[window_panel["abs_Q"] > 0, "abs_Q"].values
    c_090 = float(np.percentile(nonzero, 90))
    c_0975 = float(np.percentile(nonzero, 97.5))
    return c_090, c_0975


def assign_size_categories(
    window_panel: pd.DataFrame, c_090: float, c_0975: float
) -> pd.DataFrame:
    """
    Assign Normal, ModerateLarge, Extreme size category dummies.

    Normal       = 1 if 0 < |Q| < c_090
    ModerateLarge= 1 if c_090 <= |Q| < c_0975
    Extreme      = 1 if |Q| >= c_0975
    Zero-flow windows: all dummies = 0

    Parameters
    ----------
    window_panel : pd.DataFrame — with 'abs_Q', 'Q'
    c_090, c_0975 : float — thresholds

    Returns
    -------
    pd.DataFrame with 'Normal', 'ModerateLarge', 'Extreme' columns
    """
    wp = window_panel.copy()
    abs_Q = wp["abs_Q"].values

    wp["Normal"] = ((abs_Q > 0) & (abs_Q < c_090)).astype(int)
    wp["ModerateLarge"] = ((abs_Q >= c_090) & (abs_Q < c_0975)).astype(int)
    wp["Extreme"] = (abs_Q >= c_0975).astype(int)
    return wp


def summarize_regime_diagnostics(
    window_panel: pd.DataFrame, block_table: pd.DataFrame
) -> pd.DataFrame:
    """
    Produce per-regime descriptive statistics for a stock.

    Parameters
    ----------
    window_panel : pd.DataFrame — with X, spread_bps, regime columns
    block_table : pd.DataFrame — with alpha_hat, regime columns

    Returns
    -------
    pd.DataFrame — diagnostic summary by regime
    """
    records: list[dict] = []
    for regime in ["HeavyTail", "MiddleTail", "LightTail"]:
        bt_r = block_table[block_table["regime"] == regime]
        wp_r = window_panel[window_panel["regime"] == regime]

        alpha_vals = bt_r["alpha_hat"].dropna().values
        spread_vals = wp_r["spread_bps"].dropna().values
        X_vals = wp_r["X"].dropna().values

        records.append({
            "regime": regime,
            "n_blocks": len(bt_r),
            "mean_alpha_hat": float(np.mean(alpha_vals)) if len(alpha_vals) else np.nan,
            "median_alpha_hat": float(np.median(alpha_vals)) if len(alpha_vals) else np.nan,
            "median_spread_bps": float(np.median(spread_vals)) if len(spread_vals) else np.nan,
            "p99_X": float(np.percentile(X_vals, 99)) if len(X_vals) else np.nan,
            "n_windows": len(wp_r),
        })

    return pd.DataFrame(records)
