"""Tests for kelly_solver/utils.py."""

import numpy as np
import pytest
from scipy.special import gamma

from kelly_solver.utils import (
    softmax,
    softmax_jacobian,
    log_sum_exp,
    softplus,
    inv_softplus,
    gennorm_variance,
    calibrate_gennorm_scale,
    sample_gennorm,
    compute_bet_quantities,
)


class TestSoftmax:
    def test_sums_to_one(self):
        theta = np.array([1.0, 2.0, 3.0, 0.5])
        w = softmax(theta)
        assert abs(w.sum() - 1.0) < 1e-12

    def test_all_positive(self):
        theta = np.array([-10.0, 0.0, 10.0])
        w = softmax(theta)
        assert np.all(w > 0)

    def test_numerical_stability_large_values(self):
        theta = np.array([1000.0, 1001.0, 999.0])
        w = softmax(theta)
        assert abs(w.sum() - 1.0) < 1e-10
        assert np.all(np.isfinite(w))

    def test_uniform_for_equal_theta(self):
        theta = np.zeros(5)
        w = softmax(theta)
        assert np.allclose(w, 0.2)

    def test_single_element(self):
        theta = np.array([5.0])
        w = softmax(theta)
        assert abs(w[0] - 1.0) < 1e-12


class TestSoftmaxJacobian:
    def test_shape(self):
        w = softmax(np.array([1.0, 2.0, 3.0]))
        J = softmax_jacobian(w)
        assert J.shape == (3, 3)

    def test_rows_sum_to_zero(self):
        """Each row of Jacobian sums to zero (softmax constraint)."""
        w = softmax(np.array([0.5, 1.0, -0.5, 2.0]))
        J = softmax_jacobian(w)
        assert np.allclose(J.sum(axis=1), 0.0, atol=1e-12)

    def test_finite_difference_agreement(self):
        """Jacobian matches finite-difference approximation."""
        theta = np.array([0.5, 1.0, -0.5])
        w = softmax(theta)
        J = softmax_jacobian(w)
        eps = 1e-7
        J_fd = np.zeros_like(J)
        for j in range(len(theta)):
            theta_p = theta.copy()
            theta_p[j] += eps
            theta_m = theta.copy()
            theta_m[j] -= eps
            J_fd[:, j] = (softmax(theta_p) - softmax(theta_m)) / (2 * eps)
        assert np.allclose(J, J_fd, atol=1e-6)


class TestSoftplus:
    def test_positive_output(self):
        for x in [-10.0, -1.0, 0.0, 1.0, 10.0]:
            assert softplus(x) > 0

    def test_large_x_approx_x(self):
        assert abs(softplus(100.0) - 100.0) < 1e-6

    def test_inverse(self):
        for y in [0.1, 1.0, 5.0, 50.0]:
            assert abs(softplus(inv_softplus(y)) - y) < 1e-10

    def test_inv_softplus_positive_input_required(self):
        """inv_softplus should handle positive inputs."""
        y = 2.0
        x = inv_softplus(y)
        assert abs(softplus(x) - y) < 1e-10


class TestGennorm:
    def test_variance_formula(self):
        """Var = scale^2 * Gamma(3/beta) / Gamma(1/beta)."""
        for beta in [1.0, 2.0, 6.0]:
            scale = 1.0
            var = gennorm_variance(scale, beta)
            expected = gamma(3.0 / beta) / gamma(1.0 / beta)
            assert abs(var - expected) < 1e-10

    def test_calibrate_scale_achieves_target_variance(self):
        """Calibrated scale should give target variance."""
        for beta in [1.0, 2.0, 6.0]:
            for target_var in [0.01, 0.025, 0.05]:
                scale = calibrate_gennorm_scale(target_var, beta)
                actual_var = gennorm_variance(scale, beta)
                assert abs(actual_var - target_var) < 1e-10, \
                    f"beta={beta}, target={target_var}, actual={actual_var}"

    def test_sample_gennorm_shape(self):
        rng = np.random.default_rng(42)
        samples = sample_gennorm(0.0, 1.0, 2.0, 100, rng)
        assert samples.shape == (100,)

    def test_sample_gennorm_mean_near_zero(self):
        """GND with loc=0 should have mean near 0."""
        rng = np.random.default_rng(42)
        samples = sample_gennorm(0.0, 1.0, 2.0, 10000, rng)
        assert abs(np.mean(samples)) < 0.1


class TestComputeBetQuantities:
    def test_positive_edge_bet(self):
        """For a fair coin with 2:1 payoff, Kelly fraction = 0.25."""
        p, b = 0.5, 2.0
        qty = compute_bet_quantities(p, b)
        # f* = p - (1-p)/b = 0.5 - 0.5/2 = 0.25
        assert abs(qty["f_star_i"] - 0.25) < 1e-10

    def test_expected_return(self):
        p, b = 0.6, 1.5
        qty = compute_bet_quantities(p, b)
        expected_mu = p * (1 + b) - 1
        assert abs(qty["mu_i"] - expected_mu) < 1e-10

    def test_variance(self):
        p, b = 0.6, 1.5
        qty = compute_bet_quantities(p, b)
        expected_var = p * (1 - p) * (1 + b) ** 2
        assert abs(qty["sigma2_i"] - expected_var) < 1e-10

    def test_zero_edge_bet(self):
        """Zero-edge bet should have f*=0 and U*=0."""
        p, b = 0.5, 1.0  # fair bet: mu = 0.5*2 - 1 = 0
        qty = compute_bet_quantities(p, b)
        assert qty["f_star_i"] == 0.0
        assert qty["U_star_i"] == 0.0

    def test_U_star_nonnegative(self):
        """Standalone optimal log wealth should be >= 0 for positive-edge bets."""
        p, b = 0.7, 2.0
        qty = compute_bet_quantities(p, b)
        assert qty["U_star_i"] >= 0.0

    def test_log_sum_exp(self):
        vals = np.array([1.0, 2.0, 3.0])
        result = log_sum_exp(vals)
        expected = np.log(np.sum(np.exp(vals)))
        assert abs(result - expected) < 1e-10
