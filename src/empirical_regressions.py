"""
Forward-return and forward-spread-change regressions for price discovery
and spread persistence analysis under liquidity tail-risk regimes.

Uses OLS with Newey-West HAC standard errors and day fixed effects.

# Using statsmodels.api.OLS — Context7 confirmed
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import scipy.stats as sci_stats
from typing import Any


def compute_forward_outcomes(
    window_panel: pd.DataFrame,
    horizons_s: list[int],
    winsor_limits: tuple[float, float] = (0.001, 0.999),
) -> pd.DataFrame:
    """
    Compute forward returns and forward spread changes at multiple horizons.

    Each horizon h seconds corresponds to h/5 window steps.

    Parameters
    ----------
    window_panel : pd.DataFrame — sorted by (day, window_idx) with 'mid', 'spread_bps'
    horizons_s : list[int] — horizons in seconds [10, 30, 60, 300]
    winsor_limits : tuple — (lower, upper) quantile bounds for winsorization

    Returns
    -------
    pd.DataFrame — original panel with added R_{h}s and dS_{h}s columns
    """
    wp = window_panel.sort_values(["day", "window_idx"]).copy()
    log_mid = np.log(wp["mid"].values)
    spread = wp["spread_bps"].values

    for h_s in horizons_s:
        h_win = h_s // 5  # convert seconds to window steps
        col_R = f"R_{h_s}s"
        col_dS = f"dS_{h_s}s"

        n = len(wp)
        R_arr = np.full(n, np.nan)
        dS_arr = np.full(n, np.nan)

        # Only compute within same day
        for day, grp in wp.groupby("day"):
            idx = grp.index.values
            lm = log_mid[idx - idx[0] + int(idx[0])] if False else log_mid
            sp = spread

            for pos, i in enumerate(idx):
                future_pos = pos + h_win
                if future_pos < len(idx):
                    j = idx[future_pos]
                    if np.isfinite(log_mid[i]) and np.isfinite(log_mid[j]):
                        R_arr[i] = 10000.0 * (log_mid[j] - log_mid[i])
                    if np.isfinite(spread[i]) and np.isfinite(spread[j]):
                        dS_arr[i] = spread[j] - spread[i]

        # Winsorize
        R_arr = _winsorize_array(R_arr, winsor_limits)
        dS_arr = _winsorize_array(dS_arr, winsor_limits)

        wp[col_R] = R_arr
        wp[col_dS] = dS_arr

    return wp


def _winsorize_array(arr: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    """Winsorize array at given quantile limits, ignoring NaNs."""
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return arr
    lo = np.nanquantile(arr, limits[0])
    hi = np.nanquantile(arr, limits[1])
    return np.clip(arr, lo, hi)


def _build_interaction_matrix(
    wp: pd.DataFrame, has_light: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build the regression design matrix for return and spread regressions.

    Creates interaction terms between q, regime dummies, and size dummies.
    Omitted baseline: MiddleTail regime, Normal size category.

    Parameters
    ----------
    wp : pd.DataFrame
    has_light : bool — whether LightTail interactions are included

    Returns
    -------
    (X_df, interaction_cols)
    """
    wp = wp.copy()
    q = wp["q"].fillna(0.0).values
    HT = wp["HeavyTail"].fillna(0.0).values
    LT = wp.get("LightTail", pd.Series(np.zeros(len(wp)))).fillna(0.0).values
    ML = wp["ModerateLarge"].fillna(0.0).values
    EX = wp["Extreme"].fillna(0.0).values
    sp = wp["spread_bps"].fillna(wp["spread_bps"].mean()).values

    data: dict[str, np.ndarray] = {
        "q": q,
        "q_HT": q * HT,
        "q_LT": q * LT,
        "q_ML": q * ML,
        "q_EX": q * EX,
        "q_ML_HT": q * ML * HT,
        "q_EX_HT": q * EX * HT,
        "q_ML_LT": q * ML * LT,
        "q_EX_LT": q * EX * LT,
        "spread_bps": sp,
    }
    interaction_cols = list(data.keys())

    # Day fixed effects
    if "day" in wp.columns:
        day_dummies = pd.get_dummies(wp["day"], prefix="day", drop_first=True)
        for col in day_dummies.columns:
            data[col] = day_dummies[col].values.astype(float)

    X_df = pd.DataFrame(data)
    X_df = sm.add_constant(X_df, has_constant="add")
    return X_df, interaction_cols


def run_return_regression(
    panel: pd.DataFrame,
    h_col: str,
    hac_lags: int,
) -> dict:
    """
    Estimate forward-return OLS regression with HAC standard errors.

    Model: R_h ~ q + q:HeavyTail + q:LightTail + q:ModerateLarge + q:Extreme
                + q:ML:HeavyTail + q:EX:HeavyTail + q:ML:LightTail + q:EX:LightTail
                + spread_bps + day_FE

    Parameters
    ----------
    panel : pd.DataFrame — with q, regime dummies, size dummies, h_col
    h_col : str — dependent variable column name
    hac_lags : int — Newey-West max lags

    Returns
    -------
    dict with keys: params, tvalues, pvalues, nobs, rsquared
    """
    df = panel[panel[h_col].notna()].copy()
    if len(df) < 100:
        return {"params": {}, "tvalues": {}, "pvalues": {}, "nobs": len(df), "rsquared": np.nan}

    X, interaction_cols = _build_interaction_matrix(df)
    y = df[h_col].values

    try:
        model = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": hac_lags, "kernel": "bartlett", "use_correction": True}
        )
        return {
            "params": model.params.to_dict(),
            "tvalues": model.tvalues.to_dict(),
            "pvalues": model.pvalues.to_dict(),
            "nobs": int(model.nobs),
            "rsquared": float(model.rsquared),
        }
    except Exception as e:
        return {"params": {}, "tvalues": {}, "pvalues": {}, "nobs": len(df),
                "rsquared": np.nan, "error": str(e)}


def _build_spread_matrix(wp: pd.DataFrame) -> pd.DataFrame:
    """Build design matrix for spread-change regression."""
    wp = wp.copy()
    HT = wp["HeavyTail"].fillna(0.0).values
    LT = wp.get("LightTail", pd.Series(np.zeros(len(wp)))).fillna(0.0).values
    ML = wp["ModerateLarge"].fillna(0.0).values
    EX = wp["Extreme"].fillna(0.0).values
    sp = wp["spread_bps"].fillna(wp["spread_bps"].mean()).values

    data: dict[str, np.ndarray] = {
        "ModerateLarge": ML,
        "Extreme": EX,
        "HeavyTail": HT,
        "LightTail": LT,
        "ML_HT": ML * HT,
        "EX_HT": EX * HT,
        "ML_LT": ML * LT,
        "EX_LT": EX * LT,
        "spread_bps": sp,
    }

    if "day" in wp.columns:
        day_dummies = pd.get_dummies(wp["day"], prefix="day", drop_first=True)
        for col in day_dummies.columns:
            data[col] = day_dummies[col].values.astype(float)

    X_df = pd.DataFrame(data)
    X_df = sm.add_constant(X_df, has_constant="add")
    return X_df


def run_spread_regression(
    panel: pd.DataFrame,
    h_col: str,
    hac_lags: int,
) -> dict:
    """
    Estimate forward-spread-change OLS regression with HAC standard errors.

    Model: dS_h ~ ModerateLarge + Extreme + HeavyTail + LightTail
                + ML:HeavyTail + EX:HeavyTail + ML:LightTail + EX:LightTail
                + spread_bps + day_FE

    Parameters
    ----------
    panel : pd.DataFrame
    h_col : str — dependent variable column name
    hac_lags : int

    Returns
    -------
    dict with keys: params, tvalues, pvalues, nobs, rsquared
    """
    df = panel[panel[h_col].notna()].copy()
    if len(df) < 100:
        return {"params": {}, "tvalues": {}, "pvalues": {}, "nobs": len(df), "rsquared": np.nan}

    X = _build_spread_matrix(df)
    y = df[h_col].values

    try:
        model = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": hac_lags, "kernel": "bartlett", "use_correction": True}
        )
        return {
            "params": model.params.to_dict(),
            "tvalues": model.tvalues.to_dict(),
            "pvalues": model.pvalues.to_dict(),
            "nobs": int(model.nobs),
            "rsquared": float(model.rsquared),
        }
    except Exception as e:
        return {"params": {}, "tvalues": {}, "pvalues": {}, "nobs": len(df),
                "rsquared": np.nan, "error": str(e)}


def compute_nonparametric_binned_impact(
    panel: pd.DataFrame,
    horizon_col: str,
    n_bins: int = 20,
) -> pd.DataFrame:
    """
    Nonparametric signed-impact diagnostic by regime and normalized-flow bins.

    Groups windows by regime and quantile bins of X (nonzero flow only),
    then computes mean signed impact and t-statistic per cell.

    Parameters
    ----------
    panel : pd.DataFrame — with Q, X, regime, horizon_col
    horizon_col : str — forward return column
    n_bins : int — number of quantile bins for X

    Returns
    -------
    pd.DataFrame with columns: regime, bin_label, X_mid, mean_signed_impact, t_stat, n_obs
    """
    df = panel[panel[horizon_col].notna() & (panel["abs_Q"] > 0)].copy()
    if len(df) == 0:
        return pd.DataFrame()

    df["signed_impact"] = np.sign(df["Q"]) * df[horizon_col]

    try:
        df["X_bin"] = pd.qcut(df["X"], q=n_bins, labels=False, duplicates="drop")
    except Exception:
        df["X_bin"] = pd.cut(df["X"], bins=n_bins, labels=False)

    records: list[dict] = []
    for regime in ["HeavyTail", "MiddleTail", "LightTail"]:
        regime_df = df[df["regime"] == regime]
        for b, grp in regime_df.groupby("X_bin"):
            si = grp["signed_impact"].values
            n = len(si)
            mean_si = float(np.mean(si))
            if n > 1:
                t_stat = float(sci_stats.ttest_1samp(si, 0.0).statistic)
            else:
                t_stat = np.nan
            records.append({
                "regime": regime,
                "bin_label": int(b),
                "X_mid": float(grp["X"].median()),
                "mean_signed_impact": mean_si,
                "t_stat": t_stat,
                "n_obs": n,
            })

    return pd.DataFrame(records)
