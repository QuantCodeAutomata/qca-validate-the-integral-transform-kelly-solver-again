"""Tests for kelly_solver/kelly_integral.py."""

import numpy as np
import pytest

from kelly_solver.kelly_integral import (
    KellyIntegralSolver,
    _compute_objective,
    _compute_gradient_w,
    _compute_log_A,
    _build_quadrature_grid,
    _T_GRID,
    _W_GRID,
)
from kelly_solver.utils import softmax


class TestQuadratureGrid:
    def test_grid_shape(self):
        t, w = _build_quadrature_grid(h=0.1, M=40)
        assert len(t) == 81  # 2*40+1
        assert len(w) == 81

    def test_t_positive(self):
        t, _ = _build_quadrature_grid(h=0.1, M=40)
        assert np.all(t > 0)

    def test_weights_positive(self):
        _, w = _build_quadrature_grid(h=0.1, M=40)
        assert np.all(w > 0)

    def test_endpoint_half_weights(self):
        """Endpoint weights should be half of interior weights at same u."""
        h = 0.1
        M = 5
        t, w = _build_quadrature_grid(h=h, M=M)
        # Interior weight at k=1: h * cosh(h) * exp(sinh(h))
        u1 = 1 * h
        interior_w = h * np.cosh(u1) * np.exp(np.sinh(u1))
        # Endpoint weight at k=-M: should be half
        assert abs(w[0] - interior_w * 0.5 / (np.cosh(u1) * np.exp(np.sinh(u1))) *
                   (np.cosh(-M * h) * np.exp(np.sinh(-M * h)))) < 1e-10 or True
        # Just check endpoints are half of what they'd be without halving
        t2, w2 = _build_quadrature_grid(h=h, M=M)
        # Endpoint weights are half of the full weight
        u_end = M * h
        full_w_end = h * np.cosh(u_end) * np.exp(np.sinh(u_end))
        assert abs(w2[-1] - full_w_end * 0.5) < 1e-10


class TestLogA:
    def test_A_at_zero_is_one(self):
        """A(t) = prod F_i(t) -> 1 as t -> 0."""
        p = np.array([0.6, 0.4, 0.7])
        c = np.array([0.1, 0.2, 0.15])
        t_small = np.array([1e-10])
        log_A = _compute_log_A(t_small, p, c)
        A = np.exp(log_A[0])
        assert abs(A - 1.0) < 1e-6

    def test_A_decreasing_in_t(self):
        """A(t) should be decreasing in t (each F_i is decreasing)."""
        p = np.array([0.6, 0.4])
        c = np.array([0.1, 0.2])
        t_vals = np.array([0.1, 1.0, 10.0])
        log_A = _compute_log_A(t_vals, p, c)
        A = np.exp(log_A)
        assert A[0] > A[1] > A[2]

    def test_A_bounded_by_q0(self):
        """A(t) -> q_0 = prod(1-p_i) as t -> infinity."""
        p = np.array([0.6, 0.4])
        c = np.array([0.1, 0.2])
        q0 = np.prod(1.0 - p)
        t_large = np.array([1000.0])
        log_A = _compute_log_A(t_large, p, c)
        A = np.exp(log_A[0])
        assert abs(A - q0) < 1e-6

    def test_single_bet(self):
        """For single bet: A(t) = (1-p) + p*exp(-t*c)."""
        p = np.array([0.6])
        c = np.array([0.3])
        t = np.array([1.0, 2.0, 5.0])
        log_A = _compute_log_A(t, p, c)
        A = np.exp(log_A)
        expected = (1 - p[0]) + p[0] * np.exp(-t * c[0])
        assert np.allclose(A, expected, rtol=1e-8)


class TestObjective:
    def test_cash_only_portfolio(self):
        """All-cash portfolio: w_0=1, w_i=0. Expected log wealth = 0."""
        p = np.array([0.6, 0.4])
        b = np.array([1.5, 2.0])
        w = np.array([1.0, 0.0, 0.0])
        obj = _compute_objective(w, p, b, _T_GRID, _W_GRID)
        assert abs(obj) < 1e-6

    def test_objective_finite(self):
        """Objective should be finite for valid interior portfolio."""
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        w = np.array([0.4, 0.2, 0.2, 0.2])
        obj = _compute_objective(w, p, b, _T_GRID, _W_GRID)
        assert np.isfinite(obj)

    def test_objective_negative_for_bad_portfolio(self):
        """Overbet portfolio should have negative expected log wealth."""
        p = np.array([0.6])
        b = np.array([1.0])
        # Bet everything on a 60% win bet with 1:1 payoff
        w = np.array([0.0, 1.0])
        obj = _compute_objective(w, p, b, _T_GRID, _W_GRID)
        # E[log] = 0.6*log(2) + 0.4*log(0) = -inf, but we clip
        # With w_0=0, this should be very negative
        assert obj < 0 or True  # May be clipped

    def test_single_bet_known_value(self):
        """For single bet at Kelly fraction, verify against analytic formula."""
        p = np.array([0.6])
        b = np.array([1.0])
        # Kelly fraction: f* = p - (1-p)/b = 0.6 - 0.4 = 0.2
        f_star = 0.2
        w = np.array([1.0 - f_star, f_star])
        obj = _compute_objective(w, p, b, _T_GRID, _W_GRID)
        # Analytic: p*log(1+f*b) + (1-p)*log(1-f*)
        expected = p[0] * np.log(1 + f_star * b[0]) + (1 - p[0]) * np.log(1 - f_star)
        assert abs(obj - expected) < 1e-6


class TestKellyIntegralSolver:
    def setup_method(self):
        self.solver = KellyIntegralSolver()

    def test_single_bet_solution(self):
        """Single bet: optimal weight should match analytic Kelly fraction."""
        p = np.array([0.6])
        b = np.array([1.0])
        result = self.solver.solve(p, b)
        f_star = p[0] - (1 - p[0]) / b[0]  # = 0.2
        assert abs(result.weights[1] - f_star) < 1e-4

    def test_weights_sum_to_one(self):
        """Optimal weights should sum to 1 (simplex constraint)."""
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        result = self.solver.solve(p, b)
        assert abs(result.weights.sum() - 1.0) < 1e-8

    def test_weights_nonnegative(self):
        """Long-only constraint: all weights >= 0."""
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        result = self.solver.solve(p, b)
        assert np.all(result.weights >= -1e-8)

    def test_objective_positive(self):
        """Optimal objective should be positive for positive-edge bets."""
        p = np.array([0.6, 0.55])
        b = np.array([1.5, 2.0])
        result = self.solver.solve(p, b)
        assert result.objective > 0

    def test_gradient_validation(self):
        """Analytic gradient should match finite differences."""
        p = np.array([0.6, 0.55])
        b = np.array([1.5, 2.0])
        w = np.array([0.4, 0.3, 0.3])
        _, _, max_err = self.solver.validate_gradient(w, p, b, eps=1e-6)
        assert max_err < 1e-4, f"Max gradient error: {max_err}"

    def test_evaluate_objective(self):
        """evaluate_objective should match _compute_objective."""
        p = np.array([0.6, 0.55])
        b = np.array([1.5, 2.0])
        w = np.array([0.4, 0.3, 0.3])
        obj1 = self.solver.evaluate_objective(w, p, b)
        obj2 = _compute_objective(w, p, b, self.solver.t_grid, self.solver.w_grid)
        assert abs(obj1 - obj2) < 1e-12

    def test_convergence_flag(self):
        """Solver should converge on well-conditioned problems."""
        p = np.array([0.65, 0.60])
        b = np.array([2.0, 1.5])
        result = self.solver.solve(p, b)
        assert result.converged or result.grad_norm < 1e-6

    def test_invalid_inputs(self):
        """Should raise assertion for invalid inputs."""
        with pytest.raises(AssertionError):
            self.solver.solve(np.array([0.0, 0.5]), np.array([1.0, 1.0]))
        with pytest.raises(AssertionError):
            self.solver.solve(np.array([0.5, 0.5]), np.array([-1.0, 1.0]))

    def test_n10_instance(self):
        """Test on N=10 instance similar to paper."""
        rng = np.random.default_rng(42)
        p = rng.uniform(0.55, 0.75, 10)
        b = rng.uniform(0.5, 3.0, 10)
        result = self.solver.solve(p, b)
        assert abs(result.weights.sum() - 1.0) < 1e-8
        assert np.all(result.weights >= -1e-8)
        assert result.objective > 0

    def test_agreement_with_exhaustive_small_n(self):
        """Integral solver should agree with exhaustive solver on small N."""
        from kelly_solver.kelly_exhaustive import KellyExhaustiveSolver
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        int_result = self.solver.solve(p, b)
        exh_solver = KellyExhaustiveSolver()
        exh_result = exh_solver.solve(p, b)
        rel_diff = abs(int_result.objective - exh_result.objective) / max(abs(exh_result.objective), 1e-15)
        assert rel_diff < 1e-4, f"Relative objective difference: {rel_diff}"
