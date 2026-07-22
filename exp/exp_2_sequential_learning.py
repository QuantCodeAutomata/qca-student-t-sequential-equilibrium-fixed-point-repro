"""
Experiment 2: Student-t Sequential Learning Simulation over 5 Trading Rounds.

Simulates posterior updating, price schedules, and spread dynamics under
evolving beliefs for different priors and insider counts.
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

from src.sequential_learning import simulate_one_path, aggregate_paths

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Grids
X_GRID = np.arange(-10.0, 10.0 + 0.1, 0.1, dtype=np.float64)
Z_GRID = np.arange(-30.0, 30.0 + 0.1, 0.1, dtype=np.float64)

# Noise parameters (paper Table 2 uses nu=3, sigma=0.1)
NU = 3
SIGMA = 0.1
T = 5
N_PATHS = 10

# Paper's dynamic illustration cases
CASES = [
    {"prior_spec": {"name": "pareto",    "params": {"b": 3.0, "scale": 1.0},  "bounds": (1.0, 20.0)},  "v_0": 2.5, "label": "Pareto3"},
    {"prior_spec": {"name": "gaussian",  "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-8.0, 8.0)},  "v_0": 0.2, "label": "Gaussian"},
    {"prior_spec": {"name": "uniform",   "params": {},                         "bounds": (0.0, 1.0)},   "v_0": 0.6, "label": "Uniform"},
    {"prior_spec": {"name": "beta",      "params": {"a": 2.0, "b": 2.0},      "bounds": (0.0, 1.0)},   "v_0": 0.3, "label": "Beta22"},
    {"prior_spec": {"name": "beta",      "params": {"a": 0.5, "b": 0.5},      "bounds": (0.0, 1.0)},   "v_0": 0.6, "label": "Beta0505"},
    {"prior_spec": {"name": "truncated_normal", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-3.0, 3.0)}, "v_0": 0.4, "label": "TruncNorm"},
    {"prior_spec": {"name": "student_t", "params": {"df": 5.0, "sigma": 1.0}, "bounds": (-40.0, 40.0)}, "v_0": 0.4, "label": "StudentT5"},
]

INSIDER_COUNTS = [2, 3, 10]


def run_experiment_2() -> pd.DataFrame:
    """
    Run the sequential learning simulation.

    For each case (prior, v_0) and each N, runs 10 independent 5-period paths
    and aggregates the results.

    Returns
    -------
    pd.DataFrame — summary of aggregated learning dynamics
    """
    all_rows: list[dict] = []

    for case in CASES:
        label = case["label"]
        prior_spec = case["prior_spec"]
        v_0 = case["v_0"]
        print(f"\n=== Prior: {label}, v_0={v_0} ===")

        for N in INSIDER_COUNTS:
            print(f"  N={N} running {N_PATHS} paths ...", end=" ", flush=True)
            paths: list[list[dict]] = []

            for seed in range(N_PATHS):
                try:
                    path = simulate_one_path(
                        prior_spec, v_0, N, NU, SIGMA, T, X_GRID, Z_GRID, seed=seed,
                        tol=1e-10, max_iter=2000
                    )
                    paths.append(path)
                except Exception as e:
                    print(f"\n    [seed={seed}] ERROR: {e}")

            if not paths:
                print("  SKIP: no successful paths")
                continue

            agg = aggregate_paths(paths, T)
            agg["prior"] = label
            agg["v_0"] = v_0
            agg["N"] = N

            # Save per-case results
            out_file = RESULTS_DIR / f"exp2_{label}_N{N}.csv"
            agg.to_csv(out_file, index=False)

            print(
                f"done. Final period: post_mean={agg.iloc[-1]['mean_posterior_mean']:.4f}, "
                f"post_std={agg.iloc[-1]['mean_posterior_std']:.4f}, "
                f"spread={agg.iloc[-1]['mean_origin_spread']:.4f}"
            )

            all_rows.append(agg)

            # --- Plot dynamics ---
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))

            periods = agg["period"].values

            # Posterior mean
            axes[0].plot(periods, agg["mean_posterior_mean"].values, "b-o", ms=4, label="Posterior mean")
            axes[0].axhline(v_0, color="red", ls="--", lw=1, label=f"True v_0={v_0}")
            axes[0].set_xlabel("Period")
            axes[0].set_ylabel("Posterior mean")
            axes[0].set_title(f"{label} N={N}: Posterior mean")
            axes[0].legend(fontsize=8)

            # Posterior std
            axes[1].plot(periods, agg["mean_posterior_std"].values, "g-o", ms=4)
            axes[1].set_xlabel("Period")
            axes[1].set_ylabel("Posterior std")
            axes[1].set_title(f"{label} N={N}: Posterior std")

            # Origin spread
            axes[2].plot(periods, agg["mean_origin_spread"].values, "r-o", ms=4)
            axes[2].set_xlabel("Period")
            axes[2].set_ylabel("Origin spread")
            axes[2].set_title(f"{label} N={N}: Origin spread")

            plt.tight_layout()
            plt.savefig(RESULTS_DIR / f"exp2_{label}_N{N}_dynamics.png", dpi=100)
            plt.close()

    if all_rows:
        summary = pd.concat(all_rows, ignore_index=True)
        summary.to_csv(RESULTS_DIR / "exp2_summary.csv", index=False)
        print(f"\n=== Exp 2 Summary saved to {RESULTS_DIR / 'exp2_summary.csv'} ===")
        return summary
    return pd.DataFrame()


if __name__ == "__main__":
    df = run_experiment_2()
    print("\nExperiment 2 complete.")
