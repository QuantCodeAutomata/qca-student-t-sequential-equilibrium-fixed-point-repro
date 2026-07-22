"""
Sequential learning simulation for the multi-period equilibrium model.

Posterior updating via Bayes' rule under endogenous informed order flow
and Student-t noise. Reuses the fixed-point solver from fixed_point.py.

Custom implementation — Context7 found no library equivalent for this
Bayesian microstructure sequential equilibrium model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.interpolate as interp

from src.fixed_point import (
    build_v_grid_and_prior_weights,
    compute_tail_functionals,
    make_tail_interp,
    generate_initializations,
    precompute_kernels,
    solve_fixed_point,
    _phi_g_fast,
    compute_phi_g,
    student_t_pdf,
)


def invert_F_on_v_grid(
    F_values: np.ndarray, x_grid: np.ndarray, v_query: float
) -> float:
    """
    Invert the monotone schedule F: find x such that F(x) = v_query.

    Uses linear interpolation with F_values as the y-axis and x_grid
    as the corresponding x-axis.

    Parameters
    ----------
    F_values : np.ndarray — F evaluated on x_grid (should be monotone increasing)
    x_grid : np.ndarray — order-size grid
    v_query : float — fundamental value to invert for

    Returns
    -------
    float — x* such that F(x*) ≈ v_query
    """
    # Remove duplicate F values to ensure strict monotonicity for inversion
    F_unique, idx = np.unique(F_values, return_index=True)
    x_unique = x_grid[idx]
    f_inv = interp.interp1d(
        F_unique, x_unique, kind="linear", bounds_error=False,
        fill_value=(x_grid[0], x_grid[-1])
    )
    return float(f_inv(v_query))


def update_posterior(
    weights: np.ndarray,
    v_grid: np.ndarray,
    F_star: np.ndarray,
    x_grid: np.ndarray,
    Y_t: float,
    nu: float,
    sigma: float,
) -> np.ndarray:
    """
    Update posterior weights using Bayes' rule under equilibrium order flow.

    For each fundamental value v_j, compute equilibrium order x_j = F^{-1}(v_j),
    then likelihood = q_nu(Y_t - x_j; 0, sigma). Update and normalize.

    Uses log-space arithmetic to avoid numerical underflow.

    Parameters
    ----------
    weights : np.ndarray — current posterior weights (sum to 1)
    v_grid : np.ndarray — grid of fundamental values
    F_star : np.ndarray — equilibrium schedule on x_grid
    x_grid : np.ndarray — order-size grid
    Y_t : float — observed aggregate order flow
    nu : float — Student-t degrees of freedom for noise
    sigma : float — noise scale

    Returns
    -------
    np.ndarray — updated normalized posterior weights
    """
    # Invert F at each v_grid point
    F_unique, idx = np.unique(F_star, return_index=True)
    x_unique = x_grid[idx]
    f_inv = interp.interp1d(
        F_unique, x_unique, kind="linear", bounds_error=False,
        fill_value=(x_grid[0], x_grid[-1])
    )
    x_j = f_inv(v_grid)

    # Log likelihood: log q_nu(Y_t - x_j; 0, sigma)
    log_like = stats.t.logpdf(Y_t - x_j, df=nu, loc=0.0, scale=sigma)

    # Log posterior (unnormalized)
    log_prior = np.log(np.clip(weights, 1e-300, None))
    log_post = log_prior + log_like

    # Normalize in log space
    log_post_shifted = log_post - log_post.max()
    post = np.exp(log_post_shifted)
    post /= post.sum()
    return post.astype(np.float64)


def compute_origin_spread(
    F_star: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    nu: float,
    sigma: float,
    m: float,
    M: float,
    eps: float = 1e-6,
    kernels: dict | None = None,
) -> float:
    """
    Compute the origin spread Delta = h(0+) - h(0-).

    h = phi_F* is evaluated at x = +eps and x = -eps using linear interpolation
    of the full phi_g evaluated on x_grid.

    Parameters
    ----------
    F_star : np.ndarray — converged fixed point
    x_grid, z_grid : grids
    tail_interp : dict — interpolators
    nu, sigma : Student-t parameters
    m, M : support bounds
    eps : float — small offset for one-sided limits
    kernels : dict, optional — precomputed kernels from precompute_kernels()

    Returns
    -------
    float — origin spread h(eps) - h(-eps)
    """
    if kernels is not None:
        h_vals = _phi_g_fast(F_star, x_grid, z_grid, tail_interp, m, M,
                              kernels["K_phi"], kernels["dz"])
    else:
        h_vals = compute_phi_g(F_star, x_grid, z_grid, tail_interp, nu, sigma, m, M)
    h_interp = interp.interp1d(x_grid, h_vals, kind="linear", bounds_error=False,
                                fill_value=(float(h_vals[0]), float(h_vals[-1])))
    h_plus = float(h_interp(eps))
    h_minus = float(h_interp(-eps))
    return h_plus - h_minus


def simulate_one_path(
    prior_spec: dict,
    v_0: float,
    N: int,
    nu: float,
    sigma: float,
    T: int,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    seed: int,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> list[dict]:
    """
    Simulate one sequential learning path over T periods.

    At each period: solve equilibrium, compute informed demand, draw noise,
    update posterior.

    Parameters
    ----------
    prior_spec : dict — prior specification
    v_0 : float — true fundamental value
    N : int — number of informed traders
    nu : float — Student-t degrees of freedom (noise)
    sigma : float — noise scale
    T : int — number of periods
    x_grid, z_grid : grids
    seed : int — random seed base
    tol : float — convergence tolerance
    max_iter : int — max fixed-point iterations

    Returns
    -------
    List of T dicts, one per period.
    """
    v_grid, weights = build_v_grid_and_prior_weights(prior_spec)
    m, M = float(v_grid[0]), float(v_grid[-1])

    # Ensure v_0 is within supported range
    v_0_clamped = np.clip(v_0, v_grid[0] + 1e-6, v_grid[-1] - 1e-6)

    # Precompute kernel matrices once — reused across all periods (nu, sigma, N constant)
    kernels = precompute_kernels(x_grid, z_grid, nu, sigma, N)

    periods_out: list[dict] = []
    posterior_weights = weights.copy()
    inits = generate_initializations(x_grid, m, M, sigma)
    init_vals = inits[1]["values"]  # tanh with l=2*sigma — good default start

    for t in range(1, T + 1):
        # --- Period-t tail functionals from current posterior ---
        tf = compute_tail_functionals(v_grid, posterior_weights)
        ti = make_tail_interp(v_grid, tf)

        # --- Solve equilibrium fixed point using precomputed kernels ---
        fp = solve_fixed_point(
            init_vals, x_grid, z_grid, ti, nu, sigma, N, m, M, tol=tol,
            max_iter=max_iter, kernels=kernels
        )
        F_star = fp["F_star"]
        # Warm-start next period from current solution
        init_vals = F_star.copy()

        # --- Recover h_star = phi_F* (fast variant) ---
        h_star = _phi_g_fast(F_star, x_grid, z_grid, ti, m, M,
                              kernels["K_phi"], kernels["dz"])

        # --- Informed aggregate order X_t* = F^{-1}(v_0) ---
        X_t_star = invert_F_on_v_grid(F_star, x_grid, v_0_clamped)

        # --- Draw noise Z_t ~ t_nu(0, sigma) ---
        rng = np.random.default_rng(seed * 100 + t)
        Z_t = float(stats.t.rvs(df=nu, loc=0.0, scale=sigma, random_state=rng))
        Y_t = X_t_star + Z_t

        # --- Update posterior ---
        posterior_weights = update_posterior(
            posterior_weights, v_grid, F_star, x_grid, Y_t, nu, sigma
        )

        # --- Posterior statistics ---
        posterior_mean = float(np.dot(v_grid, posterior_weights))
        posterior_var = float(np.dot(v_grid ** 2, posterior_weights) - posterior_mean ** 2)
        posterior_std = float(np.sqrt(max(posterior_var, 0.0)))

        # --- Origin spread (fast variant) ---
        spread = compute_origin_spread(F_star, x_grid, z_grid, ti, nu, sigma, m, M,
                                       kernels=kernels)

        periods_out.append({
            "period": t,
            "F_star": F_star.copy(),
            "h_star": h_star.copy(),
            "X_t_star": X_t_star,
            "Z_t": Z_t,
            "Y_t": Y_t,
            "posterior_mean": posterior_mean,
            "posterior_std": posterior_std,
            "origin_spread": spread,
            "fixed_point_residual": fp["residuals"][-1] if fp["residuals"] else np.nan,
            "fp_converged": fp["converged"],
            "fp_iterations": fp["iterations"],
            "posterior_weights": posterior_weights.copy(),
        })

    return periods_out


def aggregate_paths(paths: list[list[dict]], T: int) -> pd.DataFrame:
    """
    Average period-level summaries across multiple simulation paths.

    Parameters
    ----------
    paths : list of simulation paths (each is a list of T period dicts)
    T : int — number of periods

    Returns
    -------
    pd.DataFrame with columns for each period's aggregated statistics.
    """
    records: list[dict] = []
    for t_idx in range(T):
        period = t_idx + 1
        pmeans = [p[t_idx]["posterior_mean"] for p in paths]
        pstds = [p[t_idx]["posterior_std"] for p in paths]
        spreads = [p[t_idx]["origin_spread"] for p in paths]
        resids = [p[t_idx]["fixed_point_residual"] for p in paths]
        records.append({
            "period": period,
            "mean_posterior_mean": float(np.mean(pmeans)),
            "std_posterior_mean": float(np.std(pmeans)),
            "mean_posterior_std": float(np.mean(pstds)),
            "mean_origin_spread": float(np.mean(spreads)),
            "mean_residual": float(np.nanmean(resids)),
        })
    return pd.DataFrame(records)
