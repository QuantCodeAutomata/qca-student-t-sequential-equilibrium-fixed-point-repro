"""
Fixed-point solver for Student-t sequential equilibrium in limit order book model.

Implements the one-period equilibrium fixed-point operator T_nu for the
marginal-cost schedule F under asymmetric information and Student-t noise.

Custom implementation — Context7 found no library equivalent for this
microstructure fixed-point model.
"""

from __future__ import annotations

import numpy as np
import scipy.stats as stats
import scipy.interpolate as interp
from typing import Any


# ---------------------------------------------------------------------------
# Prior distribution grid and weights
# ---------------------------------------------------------------------------

def build_v_grid_and_prior_weights(prior_spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Build discrete v-grid and normalized prior probability weights.

    Parameters
    ----------
    prior_spec : dict
        Keys: 'name' (str), 'params' (dict), 'bounds' (tuple of (lo, hi)).
        Supported names: 'uniform', 'beta', 'truncated_normal', 'gaussian',
        'student_t', 'pareto'.

    Returns
    -------
    v_grid : np.ndarray, shape (K,)
        Grid of fundamental values.
    weights : np.ndarray, shape (K,)
        Probability weights summing to 1.
    """
    name: str = prior_spec["name"]
    params: dict = prior_spec.get("params", {})
    lo, hi = prior_spec["bounds"]
    v_grid = np.arange(lo, hi + 1e-9, 0.001, dtype=np.float64)

    # Build midpoints for CDF differencing
    edges = np.concatenate([[lo], 0.5 * (v_grid[:-1] + v_grid[1:]), [hi]])

    if name == "uniform":
        dist = stats.uniform(loc=lo, scale=hi - lo)
    elif name == "beta":
        a, b = params.get("a", 2.0), params.get("b", 2.0)
        # Beta defined on [0,1]; shift/scale for arbitrary [lo,hi]
        dist = stats.beta(a, b, loc=lo, scale=hi - lo)
    elif name == "truncated_normal":
        mu, sg = params.get("mu", 0.0), params.get("sigma", 1.0)
        a_clip = (lo - mu) / sg
        b_clip = (hi - mu) / sg
        dist = stats.truncnorm(a_clip, b_clip, loc=mu, scale=sg)
    elif name == "gaussian":
        mu, sg = params.get("mu", 0.0), params.get("sigma", 1.0)
        dist = stats.norm(loc=mu, scale=sg)
    elif name == "student_t":
        df = params.get("df", 5.0)
        sg = params.get("sigma", 1.0)
        dist = stats.t(df=df, loc=0.0, scale=sg)
    elif name == "pareto":
        b = params.get("b", 3.0)
        scale = params.get("scale", 1.0)
        dist = stats.pareto(b=b, scale=scale)
    else:
        raise ValueError(f"Unknown prior name: {name}")

    raw_weights = np.diff(dist.cdf(edges)).clip(0)
    total = raw_weights.sum()
    if total < 1e-30:
        raise ValueError(f"Prior '{name}' has near-zero mass on [{lo},{hi}].")
    weights = raw_weights / total
    return v_grid.astype(np.float64), weights.astype(np.float64)


# ---------------------------------------------------------------------------
# Tail functionals
# ---------------------------------------------------------------------------

def compute_tail_functionals(v_grid: np.ndarray, weights: np.ndarray) -> dict:
    """
    Compute tail probability and expectation functionals on the v-grid.

    Pi_plus(y)  = P(V >= y)
    Phi_plus(y) = E[V 1{V >= y}]
    Pi_minus(y) = P(V < y)
    Phi_minus(y)= E[V 1{V < y}]

    Parameters
    ----------
    v_grid : np.ndarray  — grid of values
    weights : np.ndarray — probability weights (sum to 1)

    Returns
    -------
    dict with keys 'Pi_plus', 'Phi_plus', 'Pi_minus', 'Phi_minus',
    'Psi_plus', 'Psi_minus', 'm' (min), 'M' (max).
    """
    assert np.isclose(weights.sum(), 1.0, atol=1e-8), "Weights must sum to 1."
    m, M = float(v_grid[0]), float(v_grid[-1])
    n = len(v_grid)

    # Cumulative sums from the right (for Pi_plus) and left (for Pi_minus)
    Pi_minus = np.zeros(n, dtype=np.float64)
    Phi_minus = np.zeros(n, dtype=np.float64)
    # Pi_minus[i] = sum_{j < i} w_j
    cum_prob = np.cumsum(weights)
    cum_val = np.cumsum(weights * v_grid)
    Pi_minus[0] = 0.0
    Pi_minus[1:] = cum_prob[:-1]
    Phi_minus[0] = 0.0
    Phi_minus[1:] = cum_val[:-1]

    Pi_plus = 1.0 - Pi_minus
    Phi_plus = cum_val[-1] - Phi_minus  # E[V] - Phi_minus

    # Conditional expectations Psi = Phi / Pi with boundary fill
    with np.errstate(divide="ignore", invalid="ignore"):
        Psi_plus = np.where(Pi_plus > 1e-15, Phi_plus / Pi_plus, M)
        Psi_minus = np.where(Pi_minus > 1e-15, Phi_minus / Pi_minus, m)

    return {
        "Pi_plus": Pi_plus.astype(np.float64),
        "Phi_plus": Phi_plus.astype(np.float64),
        "Pi_minus": Pi_minus.astype(np.float64),
        "Phi_minus": Phi_minus.astype(np.float64),
        "Psi_plus": Psi_plus.astype(np.float64),
        "Psi_minus": Psi_minus.astype(np.float64),
        "m": m,
        "M": M,
    }


def make_tail_interp(v_grid: np.ndarray, tail_functionals: dict) -> dict:
    """
    Create linear interpolators for tail functionals over [m, M].

    Parameters
    ----------
    v_grid : np.ndarray
    tail_functionals : dict from compute_tail_functionals

    Returns
    -------
    dict of scipy.interpolate.interp1d callables.
    """
    m = tail_functionals["m"]
    M = tail_functionals["M"]
    result: dict[str, Any] = {}
    for key in ("Pi_plus", "Phi_plus", "Pi_minus", "Phi_minus", "Psi_plus", "Psi_minus"):
        vals = tail_functionals[key]
        fill: Any
        if key in ("Pi_plus",):
            fill = (1.0, 0.0)  # Pi_plus(<=m)=1, Pi_plus(>=M)=0
        elif key in ("Pi_minus",):
            fill = (0.0, 1.0)
        elif key == "Phi_plus":
            fill = (float(np.dot(v_grid, tail_functionals["Pi_plus"] * 0 + 1) * 0), M)
            fill = (vals[0], 0.0)
        elif key == "Phi_minus":
            fill = (0.0, vals[-1])
        elif key == "Psi_plus":
            fill = (float(v_grid[0]), float(v_grid[-1]))
        else:  # Psi_minus
            fill = (float(v_grid[0]), float(v_grid[-1]))
        result[key] = interp.interp1d(
            v_grid, vals, kind="linear", bounds_error=False, fill_value=fill
        )
    result["m"] = m
    result["M"] = M
    return result


# ---------------------------------------------------------------------------
# Student-t density and CDF
# ---------------------------------------------------------------------------

def student_t_pdf(x: np.ndarray, nu: float, sigma: float) -> np.ndarray:
    """Student-t PDF with df=nu, loc=0, scale=sigma.  # Using scipy.stats.t"""
    return stats.t.pdf(x, df=nu, loc=0.0, scale=sigma).astype(np.float64)


def student_t_cdf(x: np.ndarray, nu: float, sigma: float) -> np.ndarray:
    """Student-t CDF with df=nu, loc=0, scale=sigma.  # Using scipy.stats.t"""
    return stats.t.cdf(x, df=nu, loc=0.0, scale=sigma).astype(np.float64)


# ---------------------------------------------------------------------------
# Averaged kernel
# ---------------------------------------------------------------------------

def averaged_kernel(x: float, z_grid: np.ndarray, nu: float, sigma: float) -> np.ndarray:
    """
    Averaged kernel bar_q_nu(x, z; 0, sigma).

    At x=0: bar_q = q_nu(z; 0, sigma).
    Otherwise: bar_q = [F_nu(x-z; 0,sigma) - F_nu(-z; 0,sigma)] / x.

    Parameters
    ----------
    x : float — order size
    z_grid : np.ndarray — noise grid
    nu, sigma : Student-t parameters

    Returns
    -------
    np.ndarray of shape (len(z_grid),)
    """
    if abs(x) < 1e-14:
        return student_t_pdf(z_grid, nu, sigma)
    return (student_t_cdf(x - z_grid, nu, sigma) - student_t_cdf(-z_grid, nu, sigma)) / x


# ---------------------------------------------------------------------------
# Execution-based pricing map phi_g
# ---------------------------------------------------------------------------

def compute_phi_g(
    g_values: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    nu: float,
    sigma: float,
    m: float,
    M: float,
) -> np.ndarray:
    """
    Compute execution-based pricing map phi_g on x_grid.

    phi_g^+(x) = int Phi_plus(g(z)) q_nu(x-z) dz / int Pi_plus(g(z)) q_nu(x-z) dz
    phi_g^-(x) = int Phi_minus(g(z)) q_nu(x-z) dz / int Pi_minus(g(z)) q_nu(x-z) dz
    phi_g(x)   = phi_g^+(x) if x>=0 else phi_g^-(x)

    Vectorized using (Nx, Nz) kernel matrix to avoid Python loop over x_grid.

    Parameters
    ----------
    g_values : np.ndarray — candidate function values on x_grid
    x_grid, z_grid : grids
    tail_interp : dict of interpolators
    nu, sigma : Student-t parameters
    m, M : support bounds

    Returns
    -------
    np.ndarray of shape (len(x_grid),)
    """
    # Evaluate g on z_grid
    g_z = np.interp(z_grid, x_grid, g_values)

    # Evaluate tail functionals on g(z) — shape (Nz,)
    Phi_plus_gz  = tail_interp["Phi_plus"](g_z)
    Pi_plus_gz   = tail_interp["Pi_plus"](g_z)
    Phi_minus_gz = tail_interp["Phi_minus"](g_z)
    Pi_minus_gz  = tail_interp["Pi_minus"](g_z)

    dz = float(z_grid[1] - z_grid[0])

    # Kernel matrix K[i, j] = q_nu(x_i - z_j) — shape (Nx, Nz)
    # Broadcast: x_grid[:, None] - z_grid[None, :]
    diff = x_grid[:, None] - z_grid[None, :]          # (Nx, Nz)
    K = stats.t.pdf(diff, df=nu, loc=0.0, scale=sigma)  # (Nx, Nz)

    # Matrix-vector products approximate trapz (uniform grid)
    numer_plus  = K @ Phi_plus_gz  * dz   # (Nx,)
    denom_plus  = K @ Pi_plus_gz   * dz
    numer_minus = K @ Phi_minus_gz * dz
    denom_minus = K @ Pi_minus_gz  * dz

    phi = np.empty(len(x_grid), dtype=np.float64)
    pos = x_grid >= 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        phi[pos]  = np.where(denom_plus[pos]  < 1e-20, M,
                             np.clip(numer_plus[pos]  / denom_plus[pos],  m, M))
        phi[~pos] = np.where(denom_minus[~pos] < 1e-20, m,
                             np.clip(numer_minus[~pos] / denom_minus[~pos], m, M))
    return phi


# ---------------------------------------------------------------------------
# Fixed-point operator T_nu
# ---------------------------------------------------------------------------

def T_operator(
    g_values: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    nu: float,
    sigma: float,
    N: int,
    m: float,
    M: float,
) -> np.ndarray:
    """
    Apply the fixed-point operator T_nu once.

    (T_nu g)(x) = int [(1/N) q_nu(x-z) + ((N-1)/N) bar_q(x,z)] phi_g(z) dz

    Fully vectorized: builds (Nx, Nz) kernel matrices to avoid Python loops.

    Parameters
    ----------
    g_values : np.ndarray — current iterate on x_grid
    x_grid, z_grid : grids
    tail_interp : dict of interpolators
    nu, sigma : Student-t parameters
    N : int — number of informed traders
    m, M : support bounds

    Returns
    -------
    np.ndarray of shape (len(x_grid),) — next iterate
    """
    phi_vals = compute_phi_g(g_values, x_grid, z_grid, tail_interp, nu, sigma, m, M)
    phi_z = np.interp(z_grid, x_grid, phi_vals)  # (Nz,)

    dz = float(z_grid[1] - z_grid[0])
    frac1 = 1.0 / N
    frac2 = (N - 1.0) / N

    # Q-kernel matrix: K_q[i,j] = q_nu(x_i - z_j) — (Nx, Nz)
    diff = x_grid[:, None] - z_grid[None, :]
    K_q = stats.t.pdf(diff, df=nu, loc=0.0, scale=sigma)

    # Averaged-kernel matrix: K_bq[i,j] = bar_q(x_i, z_j) — (Nx, Nz)
    # For x_i != 0: [F_nu(x_i - z_j) - F_nu(-z_j)] / x_i
    # For x_i  = 0: q_nu(z_j)
    CDF_xmz = stats.t.cdf(diff,       df=nu, loc=0.0, scale=sigma)  # F_nu(x-z)
    CDF_mz  = stats.t.cdf(-z_grid,    df=nu, loc=0.0, scale=sigma)  # F_nu(-z)  (Nz,)
    xi_col = x_grid[:, None]                                          # (Nx, 1)
    zero_rows = (np.abs(x_grid) < 1e-14)
    with np.errstate(divide="ignore", invalid="ignore"):
        K_bq = np.where(
            zero_rows[:, None],
            stats.t.pdf(z_grid[None, :], df=nu, loc=0.0, scale=sigma),
            (CDF_xmz - CDF_mz[None, :]) / xi_col,
        )

    combined = frac1 * K_q + frac2 * K_bq           # (Nx, Nz)
    result = combined @ phi_z * dz                    # (Nx,)
    return np.clip(result, m, M)


# ---------------------------------------------------------------------------
# Kernel precomputation (call once per nu/sigma/N/grid combination)
# ---------------------------------------------------------------------------

def precompute_kernels(
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    nu: float,
    sigma: float,
    N: int,
) -> dict:
    """
    Precompute (Nx, Nz) kernel matrices shared across all iterations.

    Separating this from the iteration loop avoids rebuilding these matrices
    (each ~120K elements) on every T_operator call.

    Returns
    -------
    dict with keys:
        'K_phi'  : (Nx, Nz) kernel for compute_phi_g  (= q_nu(xi - zj))
        'K_T'    : (Nx, Nz) combined operator kernel   (= frac1*K_q + frac2*K_bq)
        'dz'     : float grid step
    """
    dz = float(z_grid[1] - z_grid[0])
    diff = x_grid[:, None] - z_grid[None, :]        # (Nx, Nz)

    # Kernel for phi_g (and also the q-term in T)
    K_phi = stats.t.pdf(diff, df=nu, loc=0.0, scale=sigma).astype(np.float64)

    # Averaged-kernel for T_operator
    CDF_xmz = stats.t.cdf(diff,    df=nu, loc=0.0, scale=sigma)
    CDF_mz  = stats.t.cdf(-z_grid, df=nu, loc=0.0, scale=sigma)    # (Nz,)
    zero_rows = np.abs(x_grid) < 1e-14
    xi_col = x_grid[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        K_bq = np.where(
            zero_rows[:, None],
            stats.t.pdf(z_grid[None, :], df=nu, loc=0.0, scale=sigma),
            (CDF_xmz - CDF_mz[None, :]) / xi_col,
        ).astype(np.float64)

    frac1 = 1.0 / N
    frac2 = (N - 1.0) / N
    K_T = (frac1 * K_phi + frac2 * K_bq).astype(np.float64)
    return {"K_phi": K_phi, "K_T": K_T, "dz": dz}


def _phi_g_fast(
    g_values: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    m: float,
    M: float,
    K_phi: np.ndarray,
    dz: float,
) -> np.ndarray:
    """Fast phi_g using precomputed kernel K_phi (Nx, Nz)."""
    g_z = np.interp(z_grid, x_grid, g_values)
    Phi_plus_gz  = tail_interp["Phi_plus"](g_z)
    Pi_plus_gz   = tail_interp["Pi_plus"](g_z)
    Phi_minus_gz = tail_interp["Phi_minus"](g_z)
    Pi_minus_gz  = tail_interp["Pi_minus"](g_z)

    numer_plus  = K_phi @ Phi_plus_gz  * dz
    denom_plus  = K_phi @ Pi_plus_gz   * dz
    numer_minus = K_phi @ Phi_minus_gz * dz
    denom_minus = K_phi @ Pi_minus_gz  * dz

    phi = np.empty(len(x_grid), dtype=np.float64)
    pos = x_grid >= 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        phi[pos]  = np.where(denom_plus[pos]  < 1e-20, M,
                             np.clip(numer_plus[pos]  / denom_plus[pos],  m, M))
        phi[~pos] = np.where(denom_minus[~pos] < 1e-20, m,
                             np.clip(numer_minus[~pos] / denom_minus[~pos], m, M))
    return phi


def _T_fast(
    g_values: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    m: float,
    M: float,
    kernels: dict,
) -> np.ndarray:
    """Apply T_operator using precomputed kernels (one phi_g call + one matvec)."""
    K_phi, K_T, dz = kernels["K_phi"], kernels["K_T"], kernels["dz"]
    phi_vals = _phi_g_fast(g_values, x_grid, z_grid, tail_interp, m, M, K_phi, dz)
    phi_z = np.interp(z_grid, x_grid, phi_vals)
    result = K_T @ phi_z * dz
    return np.clip(result, m, M)


# ---------------------------------------------------------------------------
# Fixed-point iteration
# ---------------------------------------------------------------------------

def solve_fixed_point(
    init_values: np.ndarray,
    x_grid: np.ndarray,
    z_grid: np.ndarray,
    tail_interp: dict,
    nu: float,
    sigma: float,
    N: int,
    m: float,
    M: float,
    tol: float = 1e-10,
    max_iter: int = 3000,
    kernels: dict | None = None,
) -> dict:
    """
    Solve the fixed-point equation F = T_nu(F) by successive iteration.

    Parameters
    ----------
    init_values : np.ndarray — initial candidate F^(0)
    x_grid, z_grid : grids
    tail_interp : dict of interpolators
    nu, sigma : Student-t noise parameters
    N : int — number of informed traders
    m, M : support bounds
    tol : float — sup-norm stopping tolerance
    max_iter : int — maximum iterations
    kernels : dict, optional — precomputed from precompute_kernels(); computed
              internally if not supplied.

    Returns
    -------
    dict with keys: 'F_star', 'iterations', 'residuals', 'converged'
    """
    if kernels is None:
        kernels = precompute_kernels(x_grid, z_grid, nu, sigma, N)

    g = init_values.copy().astype(np.float64)
    residuals: list[float] = []
    converged = False

    for k in range(max_iter):
        g_new = _T_fast(g, x_grid, z_grid, tail_interp, m, M, kernels)
        res = float(np.max(np.abs(g_new - g)))
        residuals.append(res)
        g = g_new
        if res <= tol:
            converged = True
            break

    return {
        "F_star": g,
        "iterations": len(residuals),
        "residuals": residuals,
        "converged": converged,
    }


# ---------------------------------------------------------------------------
# Initializations
# ---------------------------------------------------------------------------

def generate_initializations(
    x_grid: np.ndarray, m: float, M: float, sigma: float
) -> list[dict]:
    """
    Generate the 8 fixed-point initializations described in the paper.

    Includes 3 monotone tanh forms, 1 clipped linear, and 4 non-monotone
    sinusoidal perturbations.

    Parameters
    ----------
    x_grid : np.ndarray
    m, M : float — support bounds
    sigma : float — noise scale

    Returns
    -------
    List of 8 dicts each with 'name' (str) and 'values' (np.ndarray).
    """
    inits: list[dict] = []

    def tanh_form(l: float) -> np.ndarray:
        return m + (M - m) * 0.5 * (1.0 + np.tanh(x_grid / l))

    # Three monotone tanh initializations
    for l_mult, l_name in [(1, "sigma"), (2, "2sigma"), (4, "4sigma")]:
        l = l_mult * sigma
        inits.append({"name": f"tanh_l={l_name}", "values": tanh_form(l)})

    # Clipped linear
    lin = np.clip(0.5 * (m + M) + 0.1 * x_grid, m, M)
    inits.append({"name": "clipped_linear", "values": lin})

    # Four non-monotone perturbations of tanh_2sigma
    base = tanh_form(2 * sigma)
    for (eps, omega) in [(0.02, 0.7), (0.04, 1.4), (0.04, 2.8), (0.08, 0.9)]:
        perturbed = np.clip(base + eps * np.sin(omega * x_grid), m, M)
        inits.append({"name": f"nonmono_eps={eps}_omega={omega}", "values": perturbed})

    return inits


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def monotonicity_diagnostics(values: np.ndarray, dx: float) -> dict:
    """
    Check monotonicity of a function via finite differences.

    Parameters
    ----------
    values : np.ndarray — function values
    dx : float — grid step size

    Returns
    -------
    dict with 'min_slope', 'is_increasing', 'is_nondecreasing'
    """
    slopes = np.diff(values.astype(np.float64)) / dx
    if slopes.size == 0:
        return {"min_slope": np.nan, "is_increasing": False, "is_nondecreasing": True}
    min_slope = float(slopes.min())
    return {
        "min_slope": min_slope,
        "is_increasing": min_slope > 0.0,
        "is_nondecreasing": min_slope >= -1e-12,
    }


def pairwise_sup_distances(solution_list: list[np.ndarray]) -> np.ndarray:
    """
    Compute all pairwise sup-norm distances between converged solutions.

    Parameters
    ----------
    solution_list : list of np.ndarray — converged F_star arrays

    Returns
    -------
    np.ndarray of shape (n, n)
    """
    n = len(solution_list)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.max(np.abs(solution_list[i] - solution_list[j])))
            D[i, j] = d
            D[j, i] = d
    return D
