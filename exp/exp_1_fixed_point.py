"""
Experiment 1: Student-t Sequential Equilibrium Fixed-Point Reproduction.

Verifies uniqueness, monotonicity, and convergence of the equilibrium
marginal-cost schedule F* across multiple priors, insider counts, and
initializations.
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

from src.fixed_point import (
    build_v_grid_and_prior_weights,
    compute_tail_functionals,
    make_tail_interp,
    generate_initializations,
    precompute_kernels,
    solve_fixed_point,
    compute_phi_g,
    _phi_g_fast,
    monotonicity_diagnostics,
    pairwise_sup_distances,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Grid specification from paper
X_GRID = np.arange(-10.0, 10.0 + 0.1, 0.1, dtype=np.float64)
Z_GRID = np.arange(-30.0, 30.0 + 0.1, 0.1, dtype=np.float64)
DX = float(X_GRID[1] - X_GRID[0])

# Student-t noise parameters (paper defaults)
NU = 5.0
SIGMA = 0.1

# Prior specifications
PRIOR_SPECS = [
    {"name": "uniform",      "params": {},                          "bounds": (0.0, 1.0),   "label": "Uniform[0,1]"},
    {"name": "beta",         "params": {"a": 2.0, "b": 2.0},       "bounds": (0.0, 1.0),   "label": "Beta(2,2)"},
    {"name": "beta",         "params": {"a": 0.5, "b": 0.5},       "bounds": (0.0, 1.0),   "label": "Beta(0.5,0.5)"},
    {"name": "truncated_normal", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-3.0, 3.0), "label": "TruncNorm"},
    {"name": "gaussian",     "params": {"mu": 0.0, "sigma": 1.0},  "bounds": (-8.0, 8.0),  "label": "Gaussian"},
    {"name": "student_t",    "params": {"df": 5.0, "sigma": 1.0},  "bounds": (-40.0, 40.0),"label": "StudentT5"},
    {"name": "pareto",       "params": {"b": 3.0, "scale": 1.0},   "bounds": (1.0, 20.0),  "label": "Pareto3"},
]

INSIDER_COUNTS = [2, 3, 5, 10]


def run_experiment_1() -> pd.DataFrame:
    """
    Run the full fixed-point convergence experiment.

    For each prior and N, runs all 8 initializations, checks convergence,
    computes pairwise distances and monotonicity diagnostics.

    Returns
    -------
    pd.DataFrame — summary of all specification-level results
    """
    all_rows: list[dict] = []

    for prior in PRIOR_SPECS:
        label = prior["label"]
        print(f"\n=== Prior: {label} ===")

        try:
            v_grid, weights = build_v_grid_and_prior_weights(prior)
        except Exception as e:
            print(f"  SKIP: {e}")
            continue

        m, M = float(v_grid[0]), float(v_grid[-1])
        tf = compute_tail_functionals(v_grid, weights)
        ti = make_tail_interp(v_grid, tf)
        inits = generate_initializations(X_GRID, m, M, SIGMA)

        for N in INSIDER_COUNTS:
            print(f"  N={N} ...", end=" ", flush=True)
            # Precompute kernel matrices once per (prior, N, nu, sigma) — shared across all 8 inits
            kernels = precompute_kernels(X_GRID, Z_GRID, NU, SIGMA, N)
            converged_solutions: list[np.ndarray] = []
            converged_names: list[str] = []
            iter_counts: list[int] = []
            all_converged = True

            for init in inits:
                fp = solve_fixed_point(
                    init["values"], X_GRID, Z_GRID, ti,
                    NU, SIGMA, N, m, M, tol=1e-10, max_iter=3000, kernels=kernels
                )
                if fp["converged"]:
                    converged_solutions.append(fp["F_star"])
                    converged_names.append(init["name"])
                    iter_counts.append(fp["iterations"])
                else:
                    all_converged = False
                    converged_solutions.append(fp["F_star"])  # include anyway
                    converged_names.append(init["name"] + "_FAIL")
                    iter_counts.append(fp["iterations"])

            # Use first converged solution as representative
            F_star = converged_solutions[0]
            h_star = _phi_g_fast(F_star, X_GRID, Z_GRID, ti, m, M,
                                  kernels["K_phi"], kernels["dz"])

            # Pairwise distances
            D = pairwise_sup_distances(converged_solutions)
            max_pairwise = float(D.max())

            # Monotonicity
            F_mono = monotonicity_diagnostics(F_star, DX)
            h_mono = monotonicity_diagnostics(h_star, DX)

            print(
                f"converged={all_converged}, "
                f"max_pairwise={max_pairwise:.2e}, "
                f"F_min_slope={F_mono['min_slope']:.4f}, "
                f"h_min_slope={h_mono['min_slope']:.4f}"
            )

            row = {
                "prior": label,
                "N": N,
                "all_converged": all_converged,
                "max_pairwise_dist": max_pairwise,
                "F_min_slope": F_mono["min_slope"],
                "F_is_increasing": F_mono["is_increasing"],
                "h_min_slope": h_mono["min_slope"],
                "h_is_nondecreasing": h_mono["is_nondecreasing"],
                "mean_iters": float(np.mean(iter_counts)),
                "m": m,
                "M": M,
            }
            all_rows.append(row)

            # Save F_star and h_star
            np.save(RESULTS_DIR / f"exp1_{label}_N{N}_Fstar.npy", F_star)
            np.save(RESULTS_DIR / f"exp1_{label}_N{N}_hstar.npy", h_star)

            # Plot F_star and h_star for N=2
            if N == 2:
                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                axes[0].plot(X_GRID, F_star, "b-", lw=1.5, label="F*")
                axes[0].set_xlabel("Order size x")
                axes[0].set_ylabel("F*(x)")
                axes[0].set_title(f"Marginal Cost Schedule: {label}, N={N}")
                axes[0].axhline(m, color="gray", ls="--", lw=0.8)
                axes[0].axhline(M, color="gray", ls="--", lw=0.8)
                axes[0].legend()

                axes[1].plot(X_GRID, h_star, "r-", lw=1.5, label="h*")
                axes[1].set_xlabel("Order size x")
                axes[1].set_ylabel("h*(x)")
                axes[1].set_title(f"Price Schedule: {label}, N={N}")
                axes[1].axhline(m, color="gray", ls="--", lw=0.8)
                axes[1].axhline(M, color="gray", ls="--", lw=0.8)
                axes[1].legend()

                plt.tight_layout()
                plt.savefig(RESULTS_DIR / f"exp1_{label}_N{N}_schedules.png", dpi=100)
                plt.close()

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "exp1_summary.csv", index=False)
    print(f"\n=== Exp 1 Summary saved to {RESULTS_DIR / 'exp1_summary.csv'} ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    df = run_experiment_1()
    print("\nExperiment 1 complete.")
