"""Sigmoid model fitting for bound-shortfall curves.

Fits the per-instance sigmoid model:
  y_hat(x) = (1 + Q * exp(-B * Logit(x)))^(-1/v)

where x = n/N is the relative subproblem size.

Optimization: L-BFGS on unconstrained reparameterization:
  qpar = log(Q)       => Q = exp(qpar)
  vpar = inv_softplus(v) => v = softplus(vpar)
  Bpar = inv_softplus(B) => B = softplus(Bpar)

Objective: minimize MSE between log(y) and log(y_hat) over the x grid.

Goodness-of-fit metrics:
  MSE = mean[(log y - log y_hat)^2] over x points
  MAE = mean|log y - log y_hat| over x points
  R^2 = 1 - SSE/SST on log y values
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional
from scipy.optimize import minimize
from scipy.special import logit as scipy_logit

from kelly_solver.utils import softplus, inv_softplus


def sigmoid_model(x: np.ndarray, Q: float, B: float, v: float) -> np.ndarray:
    """Evaluate sigmoid model y_hat(x) = (1 + Q*exp(-B*Logit(x)))^(-1/v).

    Parameters
    ----------
    x : np.ndarray
        Relative subproblem sizes in (0, 1).
    Q : float
        Scale parameter (Q > 0).
    B : float
        Slope parameter (B > 0).
    v : float
        Shape parameter (v > 0).

    Returns
    -------
    np.ndarray
        Predicted y values.
    """
    logit_x = scipy_logit(np.clip(x, 1e-9, 1 - 1e-9))
    exponent = -B * logit_x
    # Clip to avoid overflow
    exponent = np.clip(exponent, -500, 500)
    v_safe = max(float(v), 1e-10)
    return (1.0 + Q * np.exp(exponent)) ** (-1.0 / v_safe)


def _sigmoid_params_from_unconstrained(params: np.ndarray) -> Tuple[float, float, float]:
    """Convert unconstrained parameters to (Q, B, v).

    Parameters
    ----------
    params : np.ndarray, shape (3,)
        [qpar, vpar, Bpar] unconstrained parameters.

    Returns
    -------
    Tuple[float, float, float]
        (Q, B, v) constrained parameters.
    """
    qpar, vpar, Bpar = params
    Q = np.exp(qpar)
    v = softplus(vpar)
    B = softplus(Bpar)
    return Q, B, v


def _sigmoid_loss(
    params: np.ndarray, x: np.ndarray, log_y: np.ndarray
) -> float:
    """MSE loss between log(y) and log(y_hat).

    Parameters
    ----------
    params : np.ndarray, shape (3,)
        Unconstrained parameters [qpar, vpar, Bpar].
    x : np.ndarray
        Relative subproblem sizes.
    log_y : np.ndarray
        Observed log(y) values.

    Returns
    -------
    float
        MSE loss.
    """
    Q, B, v = _sigmoid_params_from_unconstrained(params)
    y_hat = sigmoid_model(x, Q, B, v)
    y_hat = np.maximum(y_hat, 1e-300)
    log_y_hat = np.log(y_hat)
    residuals = log_y - log_y_hat
    return float(np.mean(residuals ** 2))


def _sigmoid_loss_grad(
    params: np.ndarray, x: np.ndarray, log_y: np.ndarray
) -> np.ndarray:
    """Gradient of MSE loss w.r.t. unconstrained parameters.

    Parameters
    ----------
    params : np.ndarray, shape (3,)
        Unconstrained parameters.
    x : np.ndarray
        Relative subproblem sizes.
    log_y : np.ndarray
        Observed log(y) values.

    Returns
    -------
    np.ndarray, shape (3,)
        Gradient.
    """
    qpar, vpar, Bpar = params
    Q = np.exp(qpar)
    v = softplus(vpar)
    B = softplus(Bpar)

    logit_x = scipy_logit(np.clip(x, 1e-9, 1 - 1e-9))
    exponent = np.clip(-B * logit_x, -500, 500)
    inner = 1.0 + Q * np.exp(exponent)
    inner = np.maximum(inner, 1e-300)
    v_safe = max(v, 1e-10)
    y_hat = inner ** (-1.0 / v_safe)
    y_hat = np.maximum(y_hat, 1e-300)
    log_y_hat = np.log(y_hat)

    residuals = log_y - log_y_hat  # shape (K,)
    n_pts = len(x)

    # d(log y_hat)/d(log inner) = -1/v
    # d(log inner)/dQ = exp(exponent) / inner
    # d(log inner)/dB = -Q * logit_x * exp(exponent) / inner
    # d(log inner)/dv = 0 (v only in exponent of inner)

    d_log_yhat_d_log_inner = -1.0 / v_safe
    d_log_inner_dQ = np.exp(exponent) / inner
    d_log_inner_dB = -Q * logit_x * np.exp(exponent) / inner

    # d(log y_hat)/dv = (1/v^2) * log(inner)
    log_inner = np.log(inner)
    d_log_yhat_dv = (1.0 / v_safe ** 2) * log_inner

    # Chain rule: d(loss)/d(param) = -2/n * sum(residuals * d(log y_hat)/d(param))
    # qpar: dQ/d(qpar) = Q
    d_log_yhat_dqpar = d_log_yhat_d_log_inner * d_log_inner_dQ * Q
    # vpar: dv/d(vpar) = sigmoid(vpar); softplus'(x) = sigmoid(x) = 1/(1+exp(-x))
    sigmoid_vpar = 1.0 / (1.0 + np.exp(np.clip(-vpar, -500, 500)))
    d_log_yhat_dvpar = d_log_yhat_dv * sigmoid_vpar
    # Bpar: dB/d(Bpar) = sigmoid(Bpar)
    sigmoid_Bpar = 1.0 / (1.0 + np.exp(np.clip(-Bpar, -500, 500)))
    d_log_yhat_dBpar = d_log_yhat_d_log_inner * d_log_inner_dB * sigmoid_Bpar

    grad_qpar = -2.0 / n_pts * np.sum(residuals * d_log_yhat_dqpar)
    grad_vpar = -2.0 / n_pts * np.sum(residuals * d_log_yhat_dvpar)
    grad_Bpar = -2.0 / n_pts * np.sum(residuals * d_log_yhat_dBpar)

    return np.array([grad_qpar, grad_vpar, grad_Bpar])


def fit_sigmoid(
    x: np.ndarray,
    y: np.ndarray,
    n_restarts: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float, dict]:
    """Fit sigmoid model to bound-shortfall curve.

    Parameters
    ----------
    x : np.ndarray
        Relative subproblem sizes in (0, 1).
    y : np.ndarray
        Observed y = f_lower / f_upper values in (0, 1].
    n_restarts : int
        Number of random restarts.
    rng : np.random.Generator, optional
        Random number generator.

    Returns
    -------
    Tuple[float, float, float, dict]
        (Q, B, v, diagnostics) where diagnostics contains fit metrics.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Clip y to valid range
    y = np.clip(y, 1e-9, 1.0 - 1e-9)
    log_y = np.log(y)

    best_loss = np.inf
    best_params = None

    # Initial guesses
    inits = [
        np.array([0.0, 0.0, 0.0]),  # Q=1, v=log(2), B=log(2)
        np.array([np.log(0.5), 0.0, np.log(2.0)]),
        np.array([np.log(2.0), 0.0, 0.0]),
    ]
    for _ in range(n_restarts - len(inits)):
        inits.append(rng.normal(0, 1, 3))

    for init in inits:
        result = minimize(
            fun=_sigmoid_loss,
            x0=init,
            jac=_sigmoid_loss_grad,
            args=(x, log_y),
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-10},
        )
        if result.fun < best_loss:
            best_loss = result.fun
            best_params = result.x

    Q, B, v = _sigmoid_params_from_unconstrained(best_params)

    # Compute fit metrics
    y_hat = sigmoid_model(x, Q, B, v)
    y_hat = np.maximum(y_hat, 1e-300)
    log_y_hat = np.log(y_hat)

    residuals = log_y - log_y_hat
    mse = float(np.mean(residuals ** 2))
    mae = float(np.mean(np.abs(residuals)))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    ss_res = float(np.sum(residuals ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0

    diagnostics = {
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "best_loss": best_loss,
        "qpar": best_params[0],
        "vpar": best_params[1],
        "Bpar": best_params[2],
    }

    return float(Q), float(B), float(v), diagnostics


def predict_sigmoid(
    x: np.ndarray, Q: float, B: float, v: float
) -> np.ndarray:
    """Predict y values from fitted sigmoid parameters.

    Parameters
    ----------
    x : np.ndarray
        Relative subproblem sizes.
    Q : float
        Fitted Q parameter.
    B : float
        Fitted B parameter.
    v : float
        Fitted v parameter.

    Returns
    -------
    np.ndarray
        Predicted y values.
    """
    return sigmoid_model(x, Q, B, v)


def compute_fit_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Compute goodness-of-fit metrics on log scale.

    Parameters
    ----------
    y_true : np.ndarray
        True y values.
    y_pred : np.ndarray
        Predicted y values.

    Returns
    -------
    dict
        Dictionary with keys: mse, mae, r2.
    """
    y_true = np.clip(y_true, 1e-9, 1.0)
    y_pred = np.clip(y_pred, 1e-9, 1.0)
    log_y = np.log(y_true)
    log_y_hat = np.log(y_pred)
    residuals = log_y - log_y_hat
    mse = float(np.mean(residuals ** 2))
    mae = float(np.mean(np.abs(residuals)))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))
    ss_res = float(np.sum(residuals ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
    return {"mse": mse, "mae": mae, "r2": r2}
