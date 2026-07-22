"""
Experiment 3: Student-t Equilibrium Tail Asymptotics and Power-Law Price-Impact.

Fits log-log power-law regressions to the equilibrium marginal-cost schedule
under bounded and unbounded priors across nu, N, and period t.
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

from src.tail_asymptotics import (
    compute_equilibrium_for_tail_study,
    select_tail_region,
    fit_loglog_tail,
    summarize_exponent_panel,
)
from src.sequential_learning import simulate_one_path
from src.fixed_point import precompute_kernels

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

X_GRID = np.arange(-10.0, 10.0 + 0.1, 0.1, dtype=np.float64)
Z_GRID = np.arange(-30.0, 30.0 + 0.1, 0.1, dtype=np.float64)

SIGMA = 0.1
NU_VALUES = [3, 5, 10, 30]
N_VALUES = [2, 3, 10]
T_PERIODS = [1, 2, 3, 4, 5]

BOUNDED_CASES = [
    {"prior_spec": {"name": "truncated_normal", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-3.0, 3.0)},
     "label": "TruncNorm", "mode": "bounded", "cutoff": 1.5, "v_0": 0.4},
    {"prior_spec": {"name": "uniform", "params": {}, "bounds": (0.0, 1.0)},
     "label": "Uniform", "mode": "bounded", "cutoff": 1.5, "v_0": 0.6},
    {"prior_spec": {"name": "beta", "params": {"a": 2.0, "b": 2.0}, "bounds": (0.0, 1.0)},
     "label": "Beta22", "mode": "bounded", "cutoff": 1.5, "v_0": 0.3},
]

UNBOUNDED_CASES = [
    {"prior_spec": {"name": "gaussian", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-8.0, 8.0)},
     "label": "Gaussian", "mode": "unbounded", "cutoff": 1.5, "v_0": 0.2},
    {"prior_spec": {"name": "pareto", "params": {"b": 3.0, "scale": 1.0}, "bounds": (1.0, 20.0)},
     "label": "Pareto3", "mode": "unbounded", "cutoff": 2.0, "v_0": 2.5},
]

ALL_CASES = BOUNDED_CASES + UNBOUNDED_CASES


def get_posterior_at_t(
    prior_spec: dict, v_0: float, N: int, nu: float, sigma: float,
    t: int, x_grid: np.ndarray, z_grid: np.ndarray
) -> np.ndarray | None:
    """
    Get posterior weights at period t by running a single learning path.

    Parameters
    ----------
    prior_spec : dict — prior specification
    v_0 : float — true fundamental
    N : int — insider count
    nu, sigma : float — noise parameters
    t : int — period (1-indexed)
    x_grid, z_grid : grids

    Returns
    -------
    np.ndarray — posterior weights at period t (or None for t=1)
    """
    if t == 1:
        return None  # use prior
    try:
        path = simulate_one_path(
            prior_spec, v_0, N, int(nu), sigma, t - 1, x_grid, z_grid,
            seed=42, tol=1e-10, max_iter=2000
        )
        return path[-1]["posterior_weights"]
    except Exception as e:
        print(f"    [get_posterior_at_t] t={t} failed: {e}")
        return None


def run_experiment_3() -> pd.DataFrame:
    """
    Run the tail asymptotics fitting experiment.

    Returns
    -------
    pd.DataFrame — exponent panel across all specifications
    """
    results: list[dict] = []
    plot_cases: list[dict] = []  # collect for plotting

    for case in ALL_CASES:
        label = case["label"]
        prior_spec = case["prior_spec"]
        mode = case["mode"]
        cutoff = case["cutoff"]
        v_0 = case["v_0"]

        print(f"\n=== Prior: {label} | mode: {mode} ===")

        for N in N_VALUES:
            for nu in NU_VALUES:
                print(f"  N={N}, nu={nu} ...", end=" ", flush=True)
                # Precompute kernel matrices once per (N, nu) — reused across all t
                kerns = precompute_kernels(X_GRID, Z_GRID, nu, SIGMA, N)
                period_results: list[dict] = []

                for t in T_PERIODS:
                    # Get posterior at period t
                    posterior_w = get_posterior_at_t(
                        prior_spec, v_0, N, nu, SIGMA, t, X_GRID, Z_GRID
                    )

                    # Solve equilibrium (pass shared kernels)
                    eq = compute_equilibrium_for_tail_study(
                        prior_spec, N, nu, SIGMA, X_GRID, Z_GRID,
                        posterior_weights=posterior_w, tol=1e-10,
                        kernels=kerns,
                    )
                    F_star = eq["F_star"]
                    M = eq["M"]

                    # Fit tail
                    df_tail = select_tail_region(
                        F_star, X_GRID, cutoff=cutoff, mode=mode, M=M if mode == "bounded" else None
                    )
                    fit = fit_loglog_tail(df_tail)

                    row = {
                        "prior": label,
                        "nu": nu,
                        "N": N,
                        "period": t,
                        "mode": mode,
                        "cutoff": cutoff,
                        "exponent": fit["exponent"],
                        "r_squared": fit["r_squared"],
                        "n_obs": fit["n_obs"],
                    }
                    results.append(row)
                    period_results.append({"t": t, "exponent": fit["exponent"],
                                           "r_squared": fit["r_squared"], "F_star": F_star,
                                           "df_tail": df_tail})

                print(
                    f"exponents(t=1..5): " +
                    ", ".join([f"{r['exponent']:.3f}" for r in period_results])
                )

                # Store for plotting
                plot_cases.append({
                    "label": label, "N": N, "nu": nu, "mode": mode, "results": period_results
                })

    # --- Summary DataFrame ---
    summary = summarize_exponent_panel(results)
    summary.to_csv(RESULTS_DIR / "exp3_exponent_panel.csv", index=False)
    print(f"\n=== Exponent panel saved to {RESULTS_DIR / 'exp3_exponent_panel.csv'} ===")

    # --- Log-log diagnostic plots ---
    # Pick a representative case for each prior
    for case in ALL_CASES:
        label = case["label"]
        mode = case["mode"]
        N = 2
        nu = 3

        pc = next((x for x in plot_cases if x["label"] == label and x["N"] == N and x["nu"] == nu), None)
        if pc is None:
            continue

        fig, axes = plt.subplots(1, 5, figsize=(18, 3.5), sharey=False)
        for t_idx, pr in enumerate(pc["results"]):
            ax = axes[t_idx]
            df_t = pr["df_tail"]
            if len(df_t) >= 3:
                ax.scatter(df_t["log_x"], df_t["log_y"], s=8, alpha=0.6, label="data")
                if np.isfinite(pr["exponent"]):
                    # Fitted line
                    log_x_range = np.linspace(df_t["log_x"].min(), df_t["log_x"].max(), 50)
                    df_fit = fit_loglog_tail(df_t)
                    fitted = df_fit["intercept"] + df_fit["exponent"] * log_x_range
                    ax.plot(log_x_range, fitted, "r-", lw=1.2, label=f"slope={pr['exponent']:.2f}")
            ax.set_xlabel("log x")
            ax.set_ylabel("log y" if t_idx == 0 else "")
            ax.set_title(f"t={pr['t']}")
            ax.legend(fontsize=7)

        plt.suptitle(f"{label} | N={N}, nu={nu} | mode={mode}", fontsize=10)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"exp3_{label}_N{N}_nu{nu}_loglog.png", dpi=100)
        plt.close()

    # --- Exponent vs period plot for each prior ---
    for case in ALL_CASES:
        label = case["label"]
        sub = summary[(summary["prior"] == label) & (summary["N"] == 2)]
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4))
        for nu in NU_VALUES:
            sub_nu = sub[sub["nu"] == nu].sort_values("period")
            if not sub_nu.empty:
                ax.plot(sub_nu["period"], sub_nu["exponent"], "o-", ms=5, label=f"nu={nu}")
        ax.set_xlabel("Period t")
        ax.set_ylabel("Fitted exponent")
        ax.set_title(f"Tail exponent over time: {label}, N=2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"exp3_{label}_exponent_over_time.png", dpi=100)
        plt.close()

    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    df = run_experiment_3()
    print("\nExperiment 3 complete.")
