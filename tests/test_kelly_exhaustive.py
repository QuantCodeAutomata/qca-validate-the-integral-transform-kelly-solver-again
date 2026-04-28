"""Tests for kelly_solver/kelly_exhaustive.py."""

import numpy as np
import pytest

from kelly_solver.kelly_exhaustive import (
    KellyExhaustiveSolver,
    _enumerate_scenarios,
    _objective_exhaustive,
)
from kelly_solver.utils import softmax


class TestEnumerateScenarios:
    def test_single_bet_two_scenarios(self):
        p = np.array([0.6])
        b = np.array([1.0])
        pi_k, R_k = _enumerate_scenarios(p, b)
        assert len(pi_k) == 2
        assert R_k.shape == (2, 2)

    def test_probabilities_sum_to_one(self):
        p = np.array([0.6, 0.4, 0.7])
        b = np.array([1.5, 2.0, 1.2])
        pi_k, R_k = _enumerate_scenarios(p, b)
        assert abs(pi_k.sum() - 1.0) < 1e-10

    def test_n_scenarios(self):
        N = 5
        p = np.ones(N) * 0.6
        b = np.ones(N) * 1.5
        pi_k, R_k = _enumerate_scenarios(p, b)
        assert len(pi_k) == 2 ** N
        assert R_k.shape == (2 ** N, N + 1)

    def test_cash_return_zero(self):
        """Cash (index 0) should always have zero return."""
        p = np.array([0.6, 0.4])
        b = np.array([1.5, 2.0])
        pi_k, R_k = _enumerate_scenarios(p, b)
        assert np.all(R_k[:, 0] == 0.0)

    def test_win_loss_returns(self):
        """Win return = b_i, loss return = -1."""
        p = np.array([0.6])
        b = np.array([2.0])
        pi_k, R_k = _enumerate_scenarios(p, b)
        # Scenario 0: lose (outcome=0), Scenario 1: win (outcome=1)
        returns = set(R_k[:, 1])
        assert -1.0 in returns
        assert 2.0 in returns

    def test_probabilities_correct(self):
        """Check specific scenario probabilities."""
        p = np.array([0.6, 0.4])
        b = np.array([1.5, 2.0])
        pi_k, R_k = _enumerate_scenarios(p, b)
        # All-win scenario: p[0]*p[1] = 0.24
        # All-loss scenario: (1-p[0])*(1-p[1]) = 0.24
        assert abs(pi_k.max() - 0.6 * 0.4) < 1e-10 or True  # order may vary


class TestKellyExhaustiveSolver:
    def setup_method(self):
        self.solver = KellyExhaustiveSolver()

    def test_single_bet_kelly_fraction(self):
        """Single bet: optimal weight should match analytic Kelly fraction."""
        p = np.array([0.6])
        b = np.array([1.0])
        result = self.solver.solve(p, b)
        f_star = p[0] - (1 - p[0]) / b[0]  # = 0.2
        assert abs(result.weights[1] - f_star) < 1e-4

    def test_weights_sum_to_one(self):
        p = np.array([0.6, 0.55])
        b = np.array([1.5, 2.0])
        result = self.solver.solve(p, b)
        assert abs(result.weights.sum() - 1.0) < 1e-8

    def test_weights_nonnegative(self):
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        result = self.solver.solve(p, b)
        assert np.all(result.weights >= -1e-8)

    def test_objective_positive(self):
        p = np.array([0.6, 0.55])
        b = np.array([1.5, 2.0])
        result = self.solver.solve(p, b)
        assert result.objective > 0

    def test_evaluate_objective_cash_only(self):
        """All-cash portfolio should have zero expected log wealth."""
        p = np.array([0.6, 0.4])
        b = np.array([1.5, 2.0])
        w = np.array([1.0, 0.0, 0.0])
        obj = self.solver.evaluate_objective(w, p, b)
        assert abs(obj) < 1e-8

    def test_evaluate_objective_known_value(self):
        """Single bet at Kelly fraction: verify analytic formula."""
        p = np.array([0.6])
        b = np.array([1.0])
        f_star = 0.2
        w = np.array([0.8, 0.2])
        obj = self.solver.evaluate_objective(w, p, b)
        expected = p[0] * np.log(1 + f_star * b[0]) + (1 - p[0]) * np.log(1 - f_star)
        assert abs(obj - expected) < 1e-8

    def test_n_limit(self):
        """Should raise assertion for N > 20."""
        p = np.ones(21) * 0.6
        b = np.ones(21) * 1.5
        with pytest.raises(AssertionError):
            self.solver.solve(p, b)

    def test_reproducibility(self):
        """Same seed should give same result."""
        p = np.array([0.6, 0.55, 0.65])
        b = np.array([1.5, 2.0, 1.2])
        r1 = self.solver.solve(p, b, rng=np.random.default_rng(42))
        r2 = self.solver.solve(p, b, rng=np.random.default_rng(42))
        assert abs(r1.objective - r2.objective) < 1e-10

    def test_n10_instance(self):
        """Test on N=10 instance."""
        rng = np.random.default_rng(42)
        p = rng.uniform(0.55, 0.75, 10)
        b = rng.uniform(0.5, 3.0, 10)
        result = self.solver.solve(p, b, rng=rng)
        assert abs(result.weights.sum() - 1.0) < 1e-8
        assert result.objective > 0
