"""Tests for kelly_solver/bounds.py."""

import numpy as np
import pytest

from kelly_solver.data_gen import generate_instance
from kelly_solver.bounds import (
    greedy_lower_bound,
    stepwise_lower_bound,
    upper_bound,
    compute_bound_curve,
)
from kelly_solver.kelly_integral import KellyIntegralSolver


@pytest.fixture
def small_instance():
    rng = np.random.default_rng(42)
    return generate_instance(10, "gnd2", 0.025, "medium", 0, rng)


@pytest.fixture
def solver():
    return KellyIntegralSolver()


class TestGreedyLowerBound:
    def test_basic(self, small_instance, solver):
        obj, weights, selected = greedy_lower_bound(small_instance, 3, solver)
        assert len(selected) == 3
        assert len(weights) == 4  # n+1 (cash + 3 risky)
        assert abs(weights.sum() - 1.0) < 1e-8

    def test_selects_top_n_by_U_star(self, small_instance, solver):
        """Greedy should select top n bets by U_star_i."""
        n = 4
        obj, weights, selected = greedy_lower_bound(small_instance, n, solver)
        ranking = np.argsort(-small_instance.U_star_i)
        expected_selected = set(ranking[:n])
        assert set(selected) == expected_selected

    def test_nondecreasing_in_n(self, small_instance, solver):
        """Greedy lower bound should be nondecreasing in n."""
        objs = []
        for n in [2, 4, 6, 8]:
            obj, _, _ = greedy_lower_bound(small_instance, n, solver)
            objs.append(obj)
        for i in range(len(objs) - 1):
            assert objs[i] <= objs[i + 1] + 1e-6, \
                f"Non-monotone: obj[{i}]={objs[i]:.6f} > obj[{i+1}]={objs[i+1]:.6f}"

    def test_n_equals_N(self, small_instance, solver):
        """n=N should use all bets."""
        N = small_instance.N
        obj, weights, selected = greedy_lower_bound(small_instance, N, solver)
        assert len(selected) == N
        assert len(weights) == N + 1

    def test_n_equals_1(self, small_instance, solver):
        """n=1 should select the best single bet."""
        obj, weights, selected = greedy_lower_bound(small_instance, 1, solver)
        assert len(selected) == 1
        best_idx = int(np.argmax(small_instance.U_star_i))
        assert selected[0] == best_idx


class TestStepwiseLowerBound:
    def test_basic(self, small_instance, solver):
        obj, weights, selected = stepwise_lower_bound(small_instance, 3, solver)
        assert len(selected) == 3
        assert len(weights) == 4

    def test_stepwise_geq_greedy(self, small_instance, solver):
        """Stepwise should be >= greedy (up to numerical tolerance)."""
        for n in [2, 4, 6]:
            obj_step, _, _ = stepwise_lower_bound(small_instance, n, solver)
            obj_greedy, _, _ = greedy_lower_bound(small_instance, n, solver)
            assert obj_step >= obj_greedy - 1e-6, \
                f"n={n}: stepwise={obj_step:.6f} < greedy={obj_greedy:.6f}"

    def test_n_equals_1(self, small_instance, solver):
        """n=1 should select the best single bet."""
        obj, weights, selected = stepwise_lower_bound(small_instance, 1, solver)
        assert len(selected) == 1
        best_idx = int(np.argmax(small_instance.U_star_i))
        assert selected[0] == best_idx


class TestUpperBound:
    def test_basic(self, small_instance, solver):
        ub = upper_bound(small_instance, 3, solver)
        assert np.isfinite(ub)

    def test_upper_geq_lower(self, small_instance, solver):
        """Upper bound should be >= lower bound."""
        for n in [2, 4, 6, 8]:
            lb, _, _ = greedy_lower_bound(small_instance, n, solver)
            ub = upper_bound(small_instance, n, solver)
            assert ub >= lb - 1e-4, \
                f"n={n}: upper={ub:.6f} < lower={lb:.6f}"

    def test_n_equals_1(self, small_instance, solver):
        """n=1 upper bound: log(1 + mu_(1))."""
        ub = upper_bound(small_instance, 1, solver)
        mu_max = np.max(small_instance.mu_i)
        expected = np.log(1.0 + mu_max)
        assert abs(ub - expected) < 1e-6


class TestBoundCurve:
    def test_y_ratio_in_range(self, small_instance, solver):
        """y = f_lower/f_upper should be in (0, 1]."""
        n_values = [2, 4, 6, 8]
        f_lower, f_upper, y_ratio = compute_bound_curve(small_instance, n_values, solver)
        assert np.all(y_ratio >= 0)
        assert np.all(y_ratio <= 1.0 + 1e-6)

    def test_y_generally_increasing(self, small_instance, solver):
        """y ratio should generally increase with n."""
        n_values = [2, 4, 6, 8]
        f_lower, f_upper, y_ratio = compute_bound_curve(small_instance, n_values, solver)
        # Not strictly required but generally expected
        assert y_ratio[-1] >= y_ratio[0] - 0.1

    def test_f_lower_nondecreasing(self, small_instance, solver):
        """Lower bound should be nondecreasing in n."""
        n_values = [2, 4, 6, 8]
        f_lower, f_upper, y_ratio = compute_bound_curve(small_instance, n_values, solver)
        for i in range(len(f_lower) - 1):
            assert f_lower[i] <= f_lower[i + 1] + 1e-6
