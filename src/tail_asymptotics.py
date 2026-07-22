"""
Tail asymptotic analysis for the equilibrium marginal-cost schedule F_t*.

Fits log-log power-law regressions to quantify how the far-tail behavior
of F_t* depends on noise-tail thickness nu, insider count N, and period t.

Custom implementation — Context7 found no library equivalent for this
specific equilibrium tail-fitting analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.fixed_point import (
    build_v_grid_and_prior_weights,
    compute_tail_functionals,
    make_tail_interp,
    generate_initializations,
    precompute_kernels,
    solve_fixed_point,
    _phi_g_fast,
    compute_phi_g,
)


def compute_equilibrium_for_tail_study(
    prior_spec: dict,
    N: int,
    nu: float,
    sigma: float,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    posterior_weights: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 3000,
    kernels: dict | None = None,
) -> dict:
    """
    Solve equilibrium fixed point for tail analysis.

    Parameters
    ----------
    prior_spec : dict — prior specification
    N : int — insider count
    nu, sigma : float — Student-t noise parameters
    x_grid, z_grid : grids
    posterior_weights : optional; if None, uses the prior
    tol, max_iter : convergence settings
    kernels : optional precomputed kernels (from precompute_kernels); computed if None

    Returns
    -------
    dict with keys: 'F_star', 'h_star', 'x_grid', 'converged', 'iterations', 'm', 'M'
    """
    v_grid, prior_w = build_v_grid_and_prior_weights(prior_spec)
    weights = prior_w if posterior_weights is None else posterior_weights
    m, M = float(v_grid[0]), float(v_grid[-1])

    tf = compute_tail_functionals(v_grid, weights)
    ti = make_tail_interp(v_grid, tf)

    # Use tanh init with l=2*sigma
    inits = generate_initializations(x_grid, m, M, sigma)
    init_vals = inits[1]["values"]  # 2*sigma tanh

    if kernels is None:
        kernels = precompute_kernels(x_grid, z_grid, nu, sigma, N)

    fp = solve_fixed_point(init_vals, x_grid, z_grid, ti, nu, sigma, N, m, M,
                           tol=tol, max_iter=max_iter, kernels=kernels)
    h_star = _phi_g_fast(fp["F_star"], x_grid, z_grid, ti, m, M,
                          kernels["K_phi"], kernels["dz"])

    return {
        "F_star": fp["F_star"],
        "h_star": h_star,
        "x_grid": x_grid,
        "converged": fp["converged"],
        "iterations": fp["iterations"],
        "m": m,
        "M": M,
    }


def select_tail_region(
    F_values: np.ndarray,
    x_grid: np.ndarray,
    cutoff: float,
    mode: str,
    M: float | None = None,
) -> pd.DataFrame:
    """
    Select the right-tail region for log-log fitting.

    Parameters
    ----------
    F_values : np.ndarray — F_t* on x_grid
    x_grid : np.ndarray — order-size grid
    cutoff : float — minimum x value for tail fit
    mode : str — 'bounded' or 'unbounded'
    M : float | None — upper support bound (required for bounded mode)

    Returns
    -------
    pd.DataFrame with columns: 'x', 'F', 'log_x', 'log_y'
    """
    mask = x_grid > cutoff
    x_tail = x_grid[mask]
    F_tail = F_values[mask]

    if mode == "bounded":
        if M is None:
            raise ValueError("M must be provided for bounded mode.")
        y_tail = M - F_tail
        valid = (y_tail > 1e-15) & (x_tail > 0)
    elif mode == "unbounded":
        y_tail = F_tail
        valid = (y_tail > 1e-15) & (x_tail > 0)
    else:
        raise ValueError(f"mode must be 'bounded' or 'unbounded', got '{mode}'")

    df = pd.DataFrame({
        "x": x_tail[valid],
        "F": F_tail[valid],
        "log_x": np.log(x_tail[valid]),
        "log_y": np.log(y_tail[valid]),
    })
    return df


def fit_loglog_tail(df_tail: pd.DataFrame) -> dict:
    """
    Fit OLS regression log_y = a + rho * log_x using statsmodels.

    # Using statsmodels.api.OLS — Context7 confirmed

    Parameters
    ----------
    df_tail : pd.DataFrame — output from select_tail_region

    Returns
    -------
    dict with keys: 'intercept', 'exponent', 'r_squared', 'n_obs', 'conf_int'
    """
    if len(df_tail) < 3:
        return {
            "intercept": np.nan, "exponent": np.nan,
            "r_squared": np.nan, "n_obs": len(df_tail), "conf_int": [np.nan, np.nan]
        }
    X = sm.add_constant(df_tail["log_x"].values)
    y = df_tail["log_y"].values
    model = sm.OLS(y, X).fit()
    conf = model.conf_int(alpha=0.05)
    return {
        "intercept": float(model.params[0]),
        "exponent": float(model.params[1]),
        "r_squared": float(model.rsquared),
        "n_obs": int(model.nobs),
        "conf_int": [float(conf[1, 0]), float(conf[1, 1])],
    }


def summarize_exponent_panel(results: list[dict]) -> pd.DataFrame:
    """
    Organize tail-fitting results into a summary DataFrame.

    Parameters
    ----------
    results : list of dicts, each with keys:
        'prior', 'nu', 'N', 'period', 'exponent', 'r_squared',
        'cutoff', 'mode', 'n_obs'

    Returns
    -------
    pd.DataFrame sorted by prior, nu, N, period.
    """
    df = pd.DataFrame(results)
    col_order = ["prior", "nu", "N", "period", "mode", "cutoff",
                 "exponent", "r_squared", "n_obs"]
    for c in col_order:
        if c not in df.columns:
            df[c] = np.nan
    return df[col_order].sort_values(["prior", "nu", "N", "period"]).reset_index(drop=True)
