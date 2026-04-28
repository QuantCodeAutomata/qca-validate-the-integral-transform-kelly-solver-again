"""Tests for kelly_solver/sigmoid_fit.py."""

import numpy as np
import pytest

from kelly_solver.sigmoid_fit import (
    sigmoid_model,
    fit_sigmoid,
    predict_sigmoid,
    compute_fit_metrics,
)


class TestSigmoidModel:
    def test_output_in_range(self):
        """y_hat should be in (0, 1) for x in (0, 1)."""
        x = np.linspace(0.05, 0.95, 19)
        y = sigmoid_model(x, Q=1.0, B=1.0, v=1.0)
        assert np.all(y > 0)
        assert np.all(y < 1.0 + 1e-6)

    def test_increasing_in_x(self):
        """Sigmoid should be increasing in x for positive B."""
        x = np.linspace(0.1, 0.9, 20)
        y = sigmoid_model(x, Q=1.0, B=2.0, v=1.0)
        assert np.all(np.diff(y) > 0)

    def test_at_x_half(self):
        """At x=0.5, Logit(0.5)=0, so y_hat = (1+Q)^(-1/v)."""
        x = np.array([0.5])
        Q, B, v = 2.0, 1.5, 1.0
        y = sigmoid_model(x, Q, B, v)
        expected = (1.0 + Q) ** (-1.0 / v)
        assert abs(y[0] - expected) < 1e-10

    def test_approaches_one_as_x_approaches_one(self):
        """As x -> 1, Logit(x) -> inf, so y_hat -> 1."""
        x = np.array([0.999])
        y = sigmoid_model(x, Q=1.0, B=1.0, v=1.0)
        assert y[0] > 0.99

    def test_approaches_zero_as_x_approaches_zero(self):
        """As x -> 0, Logit(x) -> -inf, so y_hat -> 0."""
        x = np.array([0.001])
        y = sigmoid_model(x, Q=1.0, B=1.0, v=1.0)
        assert y[0] < 0.1


class TestFitSigmoid:
    def test_perfect_fit_recovery(self):
        """Should recover parameters from noiseless sigmoid data."""
        x = np.linspace(0.05, 0.95, 19)
        Q_true, B_true, v_true = 1.5, 2.0, 0.8
        y_true = sigmoid_model(x, Q_true, B_true, v_true)

        Q_fit, B_fit, v_fit, diag = fit_sigmoid(x, y_true)

        # Check that fitted curve matches true curve
        y_fit = sigmoid_model(x, Q_fit, B_fit, v_fit)
        assert np.allclose(y_fit, y_true, rtol=1e-3), \
            f"Fitted curve doesn't match true curve. Max diff: {np.max(np.abs(y_fit - y_true))}"

    def test_r2_near_one_for_good_fit(self):
        """R^2 should be near 1 for noiseless data."""
        x = np.linspace(0.05, 0.95, 19)
        y = sigmoid_model(x, Q=1.0, B=1.5, v=1.0)
        _, _, _, diag = fit_sigmoid(x, y)
        assert diag["r2"] > 0.99

    def test_parameters_positive(self):
        """Q, B, v should all be positive."""
        x = np.linspace(0.05, 0.95, 19)
        y = sigmoid_model(x, Q=1.0, B=1.5, v=1.0)
        Q, B, v, _ = fit_sigmoid(x, y)
        assert Q > 0
        assert B > 0
        assert v > 0

    def test_mse_nonnegative(self):
        x = np.linspace(0.05, 0.95, 19)
        y = sigmoid_model(x, Q=1.0, B=1.5, v=1.0)
        _, _, _, diag = fit_sigmoid(x, y)
        assert diag["mse"] >= 0
        assert diag["mae"] >= 0

    def test_with_noisy_data(self):
        """Should fit reasonably to noisy sigmoid data."""
        rng = np.random.default_rng(42)
        x = np.linspace(0.05, 0.95, 19)
        y_true = sigmoid_model(x, Q=1.0, B=1.5, v=1.0)
        noise = rng.normal(0, 0.01, len(x))
        y_noisy = np.clip(y_true + noise, 0.01, 0.99)
        _, _, _, diag = fit_sigmoid(x, y_noisy)
        assert diag["r2"] > 0.9


class TestComputeFitMetrics:
    def test_perfect_prediction(self):
        """Perfect prediction should give MSE=0, MAE=0, R^2=1."""
        y = np.array([0.3, 0.5, 0.7, 0.9])
        metrics = compute_fit_metrics(y, y)
        assert abs(metrics["mse"]) < 1e-10
        assert abs(metrics["mae"]) < 1e-10
        assert abs(metrics["r2"] - 1.0) < 1e-10

    def test_r2_between_neg_inf_and_one(self):
        """R^2 should be <= 1."""
        y_true = np.array([0.3, 0.5, 0.7, 0.9])
        y_pred = np.array([0.4, 0.6, 0.8, 0.95])
        metrics = compute_fit_metrics(y_true, y_pred)
        assert metrics["r2"] <= 1.0

    def test_mse_nonnegative(self):
        y_true = np.array([0.3, 0.5, 0.7])
        y_pred = np.array([0.4, 0.6, 0.8])
        metrics = compute_fit_metrics(y_true, y_pred)
        assert metrics["mse"] >= 0
        assert metrics["mae"] >= 0


class TestPredictSigmoid:
    def test_output_shape(self):
        x = np.linspace(0.1, 0.9, 10)
        y = predict_sigmoid(x, Q=1.0, B=1.5, v=1.0)
        assert y.shape == x.shape

    def test_matches_sigmoid_model(self):
        x = np.linspace(0.1, 0.9, 10)
        Q, B, v = 1.5, 2.0, 0.8
        y1 = predict_sigmoid(x, Q, B, v)
        y2 = sigmoid_model(x, Q, B, v)
        assert np.allclose(y1, y2)
