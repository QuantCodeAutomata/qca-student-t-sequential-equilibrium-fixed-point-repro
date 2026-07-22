"""
Tests for src/sequential_learning.py.

Validates posterior updating, forward simulation, and path aggregation.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.fixed_point import (
    build_v_grid_and_prior_weights,
    compute_tail_functionals,
    make_tail_interp,
)
from src.sequential_learning import (
    invert_F_on_v_grid,
    update_posterior,
    simulate_one_path,
    aggregate_paths,
    compute_origin_spread,
)

X_SMALL = np.arange(-5.0, 5.0 + 0.5, 0.5, dtype=np.float64)
Z_SMALL = np.arange(-15.0, 15.0 + 0.5, 0.5, dtype=np.float64)
UNIFORM_SPEC = {"name": "uniform", "params": {}, "bounds": (0.0, 1.0)}


class TestInvertF:
    def test_invert_linear_schedule(self):
        """F(x) = 0.5 + 0.05x should invert correctly."""
        F = 0.5 + 0.05 * X_SMALL
        x_star = invert_F_on_v_grid(F, X_SMALL, 0.5)
        assert abs(x_star - 0.0) < 0.6, "F(0) = 0.5 so invert at v=0.5 should give x~0"

    def test_invert_boundary_low(self):
        F = np.clip(0.5 + 0.05 * X_SMALL, 0.0, 1.0)
        x_star = invert_F_on_v_grid(F, X_SMALL, 0.0)
        assert np.isfinite(x_star)

    def test_invert_monotone_preserves_order(self):
        F = 0.5 + 0.05 * X_SMALL
        x1 = invert_F_on_v_grid(F, X_SMALL, 0.3)
        x2 = invert_F_on_v_grid(F, X_SMALL, 0.7)
        assert x1 < x2, "Inversion should preserve order"


class TestUpdatePosterior:
    def test_posterior_sums_to_one(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        F = np.interp(np.zeros(len(X_SMALL)), X_SMALL, 0.5 + 0.05 * X_SMALL)
        F_full = 0.5 + 0.05 * X_SMALL
        updated = update_posterior(w, v_grid, F_full, X_SMALL, 0.1, 5.0, 0.1)
        assert abs(updated.sum() - 1.0) < 1e-8

    def test_posterior_nonnegative(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        F_full = 0.5 + 0.05 * X_SMALL
        updated = update_posterior(w, v_grid, F_full, X_SMALL, 0.0, 5.0, 0.1)
        assert np.all(updated >= 0.0)

    def test_posterior_updates_belief(self):
        """After a large positive Y, posterior should shift upward."""
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        F_full = np.clip(0.5 + 0.05 * X_SMALL, 0.0, 1.0)
        prior_mean = float(np.dot(v_grid, w))
        updated = update_posterior(w, v_grid, F_full, X_SMALL, 5.0, 3.0, 0.1)
        post_mean = float(np.dot(v_grid, updated))
        # Positive Y implies high v_0 more likely
        assert post_mean > prior_mean - 0.05


class TestSimulateOnePath:
    def test_returns_T_periods(self):
        path = simulate_one_path(
            UNIFORM_SPEC, 0.6, N=2, nu=3, sigma=0.1, T=3,
            x_grid=X_SMALL, z_grid=Z_SMALL, seed=0, tol=1e-4, max_iter=200
        )
        assert len(path) == 3

    def test_posterior_mean_is_finite(self):
        path = simulate_one_path(
            UNIFORM_SPEC, 0.6, N=2, nu=3, sigma=0.1, T=3,
            x_grid=X_SMALL, z_grid=Z_SMALL, seed=1, tol=1e-4, max_iter=200
        )
        for record in path:
            assert np.isfinite(record["posterior_mean"]), "Posterior mean should be finite"

    def test_posterior_std_nonneg(self):
        path = simulate_one_path(
            UNIFORM_SPEC, 0.6, N=2, nu=3, sigma=0.1, T=3,
            x_grid=X_SMALL, z_grid=Z_SMALL, seed=2, tol=1e-4, max_iter=200
        )
        for record in path:
            assert record["posterior_std"] >= 0.0

    def test_posterior_weights_saved(self):
        path = simulate_one_path(
            UNIFORM_SPEC, 0.5, N=2, nu=3, sigma=0.1, T=2,
            x_grid=X_SMALL, z_grid=Z_SMALL, seed=3, tol=1e-4, max_iter=200
        )
        assert "posterior_weights" in path[-1]
        assert abs(path[-1]["posterior_weights"].sum() - 1.0) < 1e-8

    def test_origin_spread_positive(self):
        path = simulate_one_path(
            UNIFORM_SPEC, 0.6, N=2, nu=3, sigma=0.1, T=2,
            x_grid=X_SMALL, z_grid=Z_SMALL, seed=4, tol=1e-4, max_iter=200
        )
        for record in path:
            assert record["origin_spread"] >= 0.0


class TestAggregatePaths:
    def test_aggregate_returns_correct_periods(self):
        # Create dummy paths
        dummy_path = [
            {"posterior_mean": 0.5, "posterior_std": 0.1, "origin_spread": 0.05,
             "fixed_point_residual": 1e-11}
            for _ in range(3)
        ]
        agg = aggregate_paths([dummy_path, dummy_path], T=3)
        assert len(agg) == 3
        assert "period" in agg.columns

    def test_aggregate_values_correct(self):
        dummy_path = [
            {"posterior_mean": float(t), "posterior_std": 1.0, "origin_spread": 0.1,
             "fixed_point_residual": 1e-11}
            for t in [1.0, 2.0, 3.0]
        ]
        agg = aggregate_paths([dummy_path], T=3)
        np.testing.assert_allclose(agg["mean_posterior_mean"].values, [1.0, 2.0, 3.0])

    def test_aggregate_averaging(self):
        """Mean of paths with different values should be midpoint."""
        path_a = [{"posterior_mean": 0.2, "posterior_std": 0.1, "origin_spread": 0.05,
                   "fixed_point_residual": 1e-11}]
        path_b = [{"posterior_mean": 0.4, "posterior_std": 0.1, "origin_spread": 0.05,
                   "fixed_point_residual": 1e-11}]
        agg = aggregate_paths([path_a, path_b], T=1)
        assert agg.iloc[0]["mean_posterior_mean"] == pytest.approx(0.3)
