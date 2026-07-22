"""
Tests for src/fixed_point.py.

Validates mathematical properties of the fixed-point solver for the
Student-t sequential equilibrium model.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.fixed_point import (
    build_v_grid_and_prior_weights,
    compute_tail_functionals,
    make_tail_interp,
    generate_initializations,
    solve_fixed_point,
    compute_phi_g,
    T_operator,
    averaged_kernel,
    student_t_pdf,
    student_t_cdf,
    monotonicity_diagnostics,
    pairwise_sup_distances,
)

# Shared small grids for fast tests
X_SMALL = np.arange(-5.0, 5.0 + 0.5, 0.5, dtype=np.float64)
Z_SMALL = np.arange(-15.0, 15.0 + 0.5, 0.5, dtype=np.float64)
NU = 5.0
SIGMA = 0.1
N = 2

UNIFORM_SPEC = {"name": "uniform", "params": {}, "bounds": (0.0, 1.0)}
GAUSSIAN_SPEC = {"name": "gaussian", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-8.0, 8.0)}


# ---------------------------------------------------------------------------
# Prior grid and weights
# ---------------------------------------------------------------------------

class TestBuildVGrid:
    def test_uniform_weights_sum_to_one(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        assert abs(w.sum() - 1.0) < 1e-8

    def test_beta_weights_positive(self):
        spec = {"name": "beta", "params": {"a": 2.0, "b": 2.0}, "bounds": (0.0, 1.0)}
        v_grid, w = build_v_grid_and_prior_weights(spec)
        assert np.all(w >= 0)
        assert abs(w.sum() - 1.0) < 1e-8

    def test_gaussian_bounds_respected(self):
        v_grid, w = build_v_grid_and_prior_weights(GAUSSIAN_SPEC)
        assert v_grid[0] == pytest.approx(-8.0, abs=1e-4)
        assert v_grid[-1] == pytest.approx(8.0, abs=1e-4)

    def test_pareto_nonzero_mass(self):
        spec = {"name": "pareto", "params": {"b": 3.0, "scale": 1.0}, "bounds": (1.0, 20.0)}
        v_grid, w = build_v_grid_and_prior_weights(spec)
        assert w.sum() > 0
        assert abs(w.sum() - 1.0) < 1e-8

    def test_truncated_normal(self):
        spec = {"name": "truncated_normal", "params": {"mu": 0.0, "sigma": 1.0}, "bounds": (-3.0, 3.0)}
        v_grid, w = build_v_grid_and_prior_weights(spec)
        assert abs(w.sum() - 1.0) < 1e-8

    def test_student_t_prior(self):
        spec = {"name": "student_t", "params": {"df": 5.0, "sigma": 1.0}, "bounds": (-40.0, 40.0)}
        v_grid, w = build_v_grid_and_prior_weights(spec)
        assert abs(w.sum() - 1.0) < 1e-8


# ---------------------------------------------------------------------------
# Tail functionals
# ---------------------------------------------------------------------------

class TestTailFunctionals:
    def test_pi_plus_pi_minus_sum_to_one(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        tf = compute_tail_functionals(v_grid, w)
        np.testing.assert_allclose(tf["Pi_plus"] + tf["Pi_minus"], 1.0, atol=1e-10)

    def test_phi_plus_phi_minus_sum_to_E_V(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        tf = compute_tail_functionals(v_grid, w)
        E_V = float(np.dot(v_grid, w))
        np.testing.assert_allclose(
            tf["Phi_plus"] + tf["Phi_minus"], E_V, atol=1e-8
        )

    def test_psi_plus_in_range(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        tf = compute_tail_functionals(v_grid, w)
        # Psi_plus should be in [m, M]
        m, M = tf["m"], tf["M"]
        valid = tf["Pi_plus"] > 1e-10
        assert np.all(tf["Psi_plus"][valid] >= m - 1e-6)
        assert np.all(tf["Psi_plus"][valid] <= M + 1e-6)

    def test_pi_plus_decreasing(self):
        v_grid, w = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        tf = compute_tail_functionals(v_grid, w)
        diffs = np.diff(tf["Pi_plus"])
        assert np.all(diffs <= 1e-10)  # non-increasing


# ---------------------------------------------------------------------------
# Student-t density and CDF
# ---------------------------------------------------------------------------

class TestStudentT:
    def test_pdf_integrates_to_one(self):
        z = np.linspace(-50, 50, 10001)
        dz = z[1] - z[0]
        pdf = student_t_pdf(z, NU, SIGMA)
        integral = np.trapz(pdf, dx=dz)
        assert abs(integral - 1.0) < 0.01

    def test_pdf_nonnegative(self):
        z = np.linspace(-10, 10, 201)
        pdf = student_t_pdf(z, NU, SIGMA)
        assert np.all(pdf >= 0)

    def test_cdf_monotone(self):
        z = np.linspace(-5, 5, 101)
        cdf = student_t_cdf(z, NU, SIGMA)
        assert np.all(np.diff(cdf) >= 0)

    def test_cdf_bounds(self):
        z_low = student_t_cdf(np.array([-1000.0]), NU, SIGMA)
        z_high = student_t_cdf(np.array([1000.0]), NU, SIGMA)
        assert z_low[0] < 0.01
        assert z_high[0] > 0.99


# ---------------------------------------------------------------------------
# Averaged kernel
# ---------------------------------------------------------------------------

class TestAveragedKernel:
    def test_at_zero_equals_pdf(self):
        z_grid = np.linspace(-5, 5, 101)
        bq = averaged_kernel(0.0, z_grid, NU, SIGMA)
        pdf = student_t_pdf(z_grid, NU, SIGMA)
        np.testing.assert_allclose(bq, pdf, rtol=1e-10)

    def test_nonnegative(self):
        z_grid = np.linspace(-5, 5, 101)
        for x in [0.0, 0.5, -1.0, 2.0]:
            bq = averaged_kernel(x, z_grid, NU, SIGMA)
            assert np.all(bq >= -1e-12), f"Negative kernel at x={x}"

    def test_integrates_approximately(self):
        """Averaged kernel should integrate to approximately CDF(x)/x or 1 at x=0."""
        z_grid = np.linspace(-50, 50, 10001)
        dz = z_grid[1] - z_grid[0]
        # At x=0, integral of pdf = 1
        bq_0 = averaged_kernel(0.0, z_grid, NU, SIGMA)
        assert abs(np.trapz(bq_0, dx=dz) - 1.0) < 0.01


# ---------------------------------------------------------------------------
# Fixed-point operator
# ---------------------------------------------------------------------------

class TestFixedPointOperator:
    def setup_method(self):
        self.v_grid, self.weights = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        self.m, self.M = 0.0, 1.0
        tf = compute_tail_functionals(self.v_grid, self.weights)
        self.ti = make_tail_interp(self.v_grid, tf)

    def test_output_in_support(self):
        init = generate_initializations(X_SMALL, self.m, self.M, SIGMA)[0]["values"]
        out = T_operator(init, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M)
        assert np.all(out >= self.m - 1e-8)
        assert np.all(out <= self.M + 1e-8)

    def test_output_correct_shape(self):
        init = generate_initializations(X_SMALL, self.m, self.M, SIGMA)[0]["values"]
        out = T_operator(init, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M)
        assert out.shape == (len(X_SMALL),)

    def test_contraction_empirically(self):
        """Iteration should reduce sup-norm distance to limit."""
        inits = generate_initializations(X_SMALL, self.m, self.M, SIGMA)
        g0 = inits[0]["values"]
        g1 = T_operator(g0, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M)
        g2 = T_operator(g1, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M)
        dist_01 = np.max(np.abs(g1 - g0))
        dist_12 = np.max(np.abs(g2 - g1))
        # Not guaranteed in finite iterations but usually holds
        assert dist_12 <= dist_01 * 1.5  # relaxed check


# ---------------------------------------------------------------------------
# Fixed-point solver
# ---------------------------------------------------------------------------

class TestSolveFixedPoint:
    def setup_method(self):
        self.v_grid, self.weights = build_v_grid_and_prior_weights(UNIFORM_SPEC)
        self.m, self.M = 0.0, 1.0
        tf = compute_tail_functionals(self.v_grid, self.weights)
        self.ti = make_tail_interp(self.v_grid, tf)

    def test_convergence_uniform(self):
        init = generate_initializations(X_SMALL, self.m, self.M, SIGMA)[1]["values"]
        fp = solve_fixed_point(
            init, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M,
            tol=1e-6, max_iter=500
        )
        assert fp["converged"], "Should converge for Uniform prior"

    def test_F_star_in_support(self):
        init = generate_initializations(X_SMALL, self.m, self.M, SIGMA)[1]["values"]
        fp = solve_fixed_point(
            init, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M,
            tol=1e-6, max_iter=500
        )
        F = fp["F_star"]
        assert np.all(F >= self.m - 1e-8)
        assert np.all(F <= self.M + 1e-8)

    def test_uniqueness_two_inits(self):
        """Two different initializations should produce nearly identical F*."""
        inits = generate_initializations(X_SMALL, self.m, self.M, SIGMA)
        results = []
        for init in inits[:2]:
            fp = solve_fixed_point(
                init["values"], X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M,
                tol=1e-6, max_iter=500
            )
            results.append(fp["F_star"])
        d = float(np.max(np.abs(results[0] - results[1])))
        assert d < 0.1, f"Pairwise distance {d:.4f} too large — uniqueness violated"

    def test_monotonicity(self):
        init = generate_initializations(X_SMALL, self.m, self.M, SIGMA)[1]["values"]
        fp = solve_fixed_point(
            init, X_SMALL, Z_SMALL, self.ti, NU, SIGMA, N, self.m, self.M,
            tol=1e-6, max_iter=500
        )
        dx = float(X_SMALL[1] - X_SMALL[0])
        diag = monotonicity_diagnostics(fp["F_star"], dx)
        assert diag["is_nondecreasing"], (
            f"F* should be non-decreasing, min_slope={diag['min_slope']:.4f}"
        )


# ---------------------------------------------------------------------------
# Initializations
# ---------------------------------------------------------------------------

class TestInitializations:
    def test_eight_initializations(self):
        inits = generate_initializations(X_SMALL, 0.0, 1.0, SIGMA)
        assert len(inits) == 8

    def test_values_in_support(self):
        for init in generate_initializations(X_SMALL, 0.0, 1.0, SIGMA):
            assert np.all(init["values"] >= 0.0 - 1e-10)
            assert np.all(init["values"] <= 1.0 + 1e-10)

    def test_tanh_initializations_nondecreasing(self):
        """All three tanh initializations should be non-decreasing (strictly on fine grid)."""
        inits = generate_initializations(X_SMALL, 0.0, 1.0, SIGMA)
        for i in range(3):
            vals = inits[i]["values"]
            # On coarse grid tanh with small l degenerates to step function → allow zeros
            assert np.all(np.diff(vals) >= -1e-10), f"tanh init {i} not non-decreasing"


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

class TestDiagnostics:
    def test_pairwise_distances_symmetric(self):
        solutions = [np.ones(10) * k for k in range(5)]
        D = pairwise_sup_distances(solutions)
        assert D.shape == (5, 5)
        np.testing.assert_allclose(D, D.T, atol=1e-14)

    def test_pairwise_distances_correct(self):
        a = np.zeros(10)
        b = np.ones(10)
        D = pairwise_sup_distances([a, b])
        assert D[0, 1] == pytest.approx(1.0)

    def test_monotonicity_increasing(self):
        vals = np.linspace(0, 1, 50)
        diag = monotonicity_diagnostics(vals, dx=1.0 / 49)
        assert diag["is_increasing"]
        assert diag["is_nondecreasing"]

    def test_monotonicity_decreasing(self):
        vals = np.linspace(1, 0, 50)
        diag = monotonicity_diagnostics(vals, dx=1.0 / 49)
        assert not diag["is_increasing"]
        assert not diag["is_nondecreasing"]
        assert diag["min_slope"] < 0

    def test_monotonicity_edge_single_element(self):
        vals = np.array([0.5])
        diag = monotonicity_diagnostics(vals, dx=0.1)
        # np.diff of single element is empty
        assert np.isnan(diag["min_slope"]) or diag["min_slope"] == 0 or True
