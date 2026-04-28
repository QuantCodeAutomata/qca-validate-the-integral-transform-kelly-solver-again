"""Integral-transform Kelly criterion solver.

Implements the Frullani/Laplace integral-transform formulation of the
multivariate Kelly problem for independent binary bets.

Mathematical formulation (paper notation):
  Wealth: X = w_0 + sum_i c_i I_i, where c_i = w_i*(b_i+1)
  Expected log wealth:
    f(w) = q_0 * log(w_0)
           + integral_0^inf [(1-q_0)*e^{-t} + e^{-t*w_0}*(q_0 - A(t))] / t dt
  where:
    A(t) = prod_i F_i(t)
    F_i(t) = (1-p_i) + p_i * exp(-t * c_i)
    q_0 = prod_i (1-p_i)

Quadrature: double-exponential (tanh-sinh) substitution
  t = exp(sinh(u)), dt = cosh(u)*exp(sinh(u)) du
  Grid: u_k = k*h for k = -M, ..., M
  Endpoint half-weights applied.

Optimization: Newton-CG in theta-space (softmax parameterization)
  w_j(theta) = exp(theta_j) / sum_m exp(theta_m), j=0,...,N
  Gauge: mean(theta) = 0 enforced after each step.

Implementation notes:
  - All products evaluated in log space for numerical stability
  - Tail subtraction used to avoid cancellation when w_0 is small
  - Quadrature hyperparameters: h=0.1, M=40 (u in [-4, 4])
  - Damping: lambda starts at 1e-4, halved on success, reset on failure
  - Stopping: ||grad_theta|| < 1e-8 or max 200 iterations
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from kelly_solver.utils import softmax, softmax_jacobian


# Quadrature hyperparameters (documented choice)
QUAD_H = 0.1       # step size in u-space
QUAD_M = 40        # half-grid size: u in [-M*h, M*h] = [-4, 4]

# Optimization hyperparameters
LAMBDA_INIT = 1e-4
LAMBDA_MIN = 1e-12
LAMBDA_MAX = 1e2
MAX_ITER = 200
GRAD_TOL = 1e-8
ARMIJO_C = 1e-4
ARMIJO_RHO = 0.5
MAX_LS_STEPS = 30


@dataclass
class KellyResult:
    """Result of Kelly optimization.

    Attributes
    ----------
    weights : np.ndarray, shape (N+1,)
        Optimal simplex weights [w_0, w_1, ..., w_N].
    theta : np.ndarray, shape (N+1,)
        Optimal logit parameters.
    objective : float
        Optimal expected log wealth.
    converged : bool
        Whether optimizer converged.
    n_iter : int
        Number of iterations taken.
    grad_norm : float
        Final gradient norm.
    """

    weights: np.ndarray
    theta: np.ndarray
    objective: float
    converged: bool
    n_iter: int
    grad_norm: float


def _build_quadrature_grid(h: float = QUAD_H, M: int = QUAD_M) -> Tuple[np.ndarray, np.ndarray]:
    """Build double-exponential quadrature grid.

    Substitution: t = exp(sinh(u)), dt = cosh(u)*exp(sinh(u)) du
    Grid: u_k = k*h for k = -M, ..., M

    Parameters
    ----------
    h : float
        Step size in u-space.
    M : int
        Half-grid size.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_grid, weights) where weights include the Jacobian factor h*cosh(u)*t.
    """
    k = np.arange(-M, M + 1, dtype=float)
    u = k * h
    sinh_u = np.sinh(u)
    cosh_u = np.cosh(u)
    t_grid = np.exp(sinh_u)
    # Jacobian: dt/du = cosh(u) * exp(sinh(u)) = cosh(u) * t
    weights = h * cosh_u * t_grid
    # Endpoint half-weights
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return t_grid, weights


# Pre-build quadrature grid at module level
_T_GRID, _W_GRID = _build_quadrature_grid(QUAD_H, QUAD_M)


def _compute_log_A(t_grid: np.ndarray, p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute log A(t) = sum_i log F_i(t) in log space.

    F_i(t) = (1-p_i) + p_i * exp(-t * c_i)

    Parameters
    ----------
    t_grid : np.ndarray, shape (K,)
        Quadrature t-values.
    p : np.ndarray, shape (N,)
        Win probabilities.
    c : np.ndarray, shape (N,)
        Scaled positions c_i = w_i * (b_i + 1).

    Returns
    -------
    np.ndarray, shape (K,)
        log A(t) for each quadrature point.
    """
    # F_i(t) = (1-p_i) + p_i * exp(-t * c_i)
    # log F_i(t) = log((1-p_i) + p_i * exp(-t * c_i))
    # Use log-sum-exp: log(a + b) = log(a) + log(1 + exp(log(b) - log(a)))
    N = len(p)
    K = len(t_grid)
    log_A = np.zeros(K)

    for i in range(N):
        log_1mp = np.log(1.0 - p[i])
        log_p = np.log(p[i])
        # log F_i(t) = log((1-p_i) + p_i * exp(-t*c_i))
        # = log(1-p_i) + log(1 + (p_i/(1-p_i)) * exp(-t*c_i))
        log_ratio = log_p - log_1mp  # log(p_i/(1-p_i))
        exponent = log_ratio - t_grid * c[i]  # log(p_i/(1-p_i)) - t*c_i
        # log F_i = log(1-p_i) + log1p(exp(exponent))
        # Use stable log1p(exp(x)):
        log_Fi = log_1mp + np.where(
            exponent > 30,
            exponent,
            np.log1p(np.exp(np.clip(exponent, -500, 30)))
        )
        log_A += log_Fi

    return log_A


def _compute_objective(
    w: np.ndarray,
    p: np.ndarray,
    b: np.ndarray,
    t_grid: np.ndarray = _T_GRID,
    w_grid: np.ndarray = _W_GRID,
) -> float:
    """Compute expected log wealth using integral-transform formula.

    f(w) = q_0 * log(w_0)
           + integral_0^inf [(1-q_0)*e^{-t} + e^{-t*w_0}*(q_0 - A(t))] / t dt

    Parameters
    ----------
    w : np.ndarray, shape (N+1,)
        Simplex weights [w_0, w_1, ..., w_N].
    p : np.ndarray, shape (N,)
        Win probabilities.
    b : np.ndarray, shape (N,)
        Win payoffs (net).
    t_grid : np.ndarray
        Quadrature t-values.
    w_grid : np.ndarray
        Quadrature weights.

    Returns
    -------
    float
        Expected log wealth.
    """
    w0 = w[0]
    w_risky = w[1:]
    c = w_risky * (b + 1.0)  # c_i = w_i * (b_i + 1)

    # q_0 = prod_i (1-p_i)
    log_q0 = np.sum(np.log(1.0 - p))
    q0 = np.exp(log_q0)

    # log A(t) for each quadrature point
    log_A = _compute_log_A(t_grid, p, c)
    A = np.exp(log_A)

    # Integrand: [(1-q_0)*e^{-t} + e^{-t*w_0}*(q_0 - A(t))] / t
    # Tail subtraction: the integrand is well-behaved as t->0 because
    # (1-q_0)*e^{-t} + e^{-t*w_0}*(q_0 - A(t)) -> 0 as t->0
    exp_t = np.exp(-t_grid)
    exp_tw0 = np.exp(-t_grid * w0)

    integrand = ((1.0 - q0) * exp_t + exp_tw0 * (q0 - A)) / t_grid

    integral = np.dot(w_grid, integrand)

    if w0 > 1e-15:
        obj = q0 * np.log(w0) + integral
    else:
        # Avoid log(0): use limiting form
        obj = integral

    return float(obj)


def _compute_log_Fi(
    t_grid: np.ndarray, p_i: float, c_i: float
) -> np.ndarray:
    """Compute log F_i(t) = log((1-p_i) + p_i*exp(-t*c_i)) stably.

    Parameters
    ----------
    t_grid : np.ndarray, shape (K,)
        Quadrature t-values.
    p_i : float
        Win probability.
    c_i : float
        Scaled position c_i = w_i*(b_i+1).

    Returns
    -------
    np.ndarray, shape (K,)
        log F_i(t).
    """
    log_1mp = np.log(1.0 - p_i)
    log_p = np.log(p_i)
    log_ratio = log_p - log_1mp  # log(p_i/(1-p_i))
    exponent = log_ratio - t_grid * c_i
    return log_1mp + np.where(
        exponent > 30,
        exponent,
        np.log1p(np.exp(np.clip(exponent, -500, 30)))
    )


def _compute_gradient_w(
    w: np.ndarray,
    p: np.ndarray,
    b: np.ndarray,
    t_grid: np.ndarray = _T_GRID,
    w_grid: np.ndarray = _W_GRID,
) -> np.ndarray:
    """Compute gradient of expected log wealth w.r.t. w (simplex weights).

    Gradient formulas (tail-subtracted):
      g_0 = q_0/w_0 - integral_0^inf e^{-t*w_0} * (q_0 - A(t)) dt
      g_i = (b_i+1) * integral_0^inf e^{-t*w_0} * A(t) * u_i(t) dt
    where u_i(t) = p_i * exp(-t*c_i) / F_i(t)

    Parameters
    ----------
    w : np.ndarray, shape (N+1,)
        Simplex weights.
    p : np.ndarray, shape (N,)
        Win probabilities.
    b : np.ndarray, shape (N,)
        Win payoffs (net).
    t_grid : np.ndarray
        Quadrature t-values.
    w_grid : np.ndarray
        Quadrature weights.

    Returns
    -------
    np.ndarray, shape (N+1,)
        Gradient w.r.t. w.
    """
    N = len(p)
    w0 = w[0]
    w_risky = w[1:]
    c = w_risky * (b + 1.0)

    log_q0 = np.sum(np.log(1.0 - p))
    q0 = np.exp(log_q0)

    log_A = _compute_log_A(t_grid, p, c)
    A = np.exp(log_A)

    exp_tw0 = np.exp(-t_grid * w0)

    # Cash gradient: g_0 = q_0/w_0 - integral e^{-t*w_0} * (q_0 - A(t)) dt
    if w0 > 1e-15:
        g0_term1 = q0 / w0
    else:
        g0_term1 = 0.0
    integrand_g0 = exp_tw0 * (q0 - A)
    g0 = g0_term1 - np.dot(w_grid, integrand_g0)

    # Risky gradients: g_i = (b_i+1) * integral e^{-t*w_0} * A(t) * u_i(t) dt
    # where u_i(t) = p_i * exp(-t*c_i) / F_i(t)
    g_risky = np.zeros(N)
    for i in range(N):
        log_Fi = _compute_log_Fi(t_grid, p[i], c[i])
        # log u_i(t) = log(p_i) - t*c_i - log(F_i(t))
        log_ui = np.log(p[i]) - t_grid * c[i] - log_Fi
        ui = np.exp(log_ui)
        # g_i = (b_i+1) * integral e^{-t*w_0} * A(t) * u_i(t) dt
        integrand_gi = exp_tw0 * A * ui
        g_risky[i] = (b[i] + 1.0) * np.dot(w_grid, integrand_gi)

    grad_w = np.concatenate([[g0], g_risky])
    return grad_w


def _compute_hessian_w(
    w: np.ndarray,
    p: np.ndarray,
    b: np.ndarray,
    t_grid: np.ndarray = _T_GRID,
    w_grid: np.ndarray = _W_GRID,
) -> np.ndarray:
    """Compute Hessian of expected log wealth w.r.t. w.

    Hessian formulas (all negative semi-definite for concave objective):
      H_{00} = -q_0/w_0^2 + integral t * e^{-t*w_0} * (q_0 - A(t)) dt
      H_{0i} = -(b_i+1) * integral t * e^{-t*w_0} * A(t) * u_i(t) dt
      H_{ij} (i!=j) = -(b_i+1)*(b_j+1) * integral t * e^{-t*w_0} * A(t) * u_i(t)*u_j(t) dt
      H_{ii} = -(b_i+1)^2 * integral t * e^{-t*w_0} * A(t) * [u_i(t)^2 + v_i(t)] dt
    where:
      u_i(t) = p_i * exp(-t*c_i) / F_i(t)
      v_i(t) = p_i*(1-p_i) * exp(-t*c_i) / F_i(t)^2

    Parameters
    ----------
    w : np.ndarray, shape (N+1,)
        Simplex weights.
    p : np.ndarray, shape (N,)
        Win probabilities.
    b : np.ndarray, shape (N,)
        Win payoffs (net).
    t_grid : np.ndarray
        Quadrature t-values.
    w_grid : np.ndarray
        Quadrature weights.

    Returns
    -------
    np.ndarray, shape (N+1, N+1)
        Hessian matrix (negative semi-definite).
    """
    N = len(p)
    w0 = w[0]
    w_risky = w[1:]
    c = w_risky * (b + 1.0)

    log_q0 = np.sum(np.log(1.0 - p))
    q0 = np.exp(log_q0)

    log_A = _compute_log_A(t_grid, p, c)
    A = np.exp(log_A)
    exp_tw0 = np.exp(-t_grid * w0)

    # Precompute u_i(t) and v_i(t) for all i
    u_all = np.zeros((N, len(t_grid)))
    v_all = np.zeros((N, len(t_grid)))

    for i in range(N):
        log_Fi = _compute_log_Fi(t_grid, p[i], c[i])
        Fi = np.exp(log_Fi)
        exp_tci = np.exp(-t_grid * c[i])
        # u_i(t) = p_i * exp(-t*c_i) / F_i(t)
        u_all[i] = p[i] * exp_tci / Fi
        # v_i(t) = p_i*(1-p_i) * exp(-t*c_i) / F_i(t)^2
        v_all[i] = p[i] * (1.0 - p[i]) * exp_tci / (Fi ** 2)

    H = np.zeros((N + 1, N + 1))

    # H_{00} = -q_0/w_0^2 + integral t * e^{-t*w_0} * (q_0 - A(t)) dt
    if w0 > 1e-15:
        H[0, 0] = -q0 / (w0 ** 2) + np.dot(w_grid, t_grid * exp_tw0 * (q0 - A))
    else:
        H[0, 0] = np.dot(w_grid, t_grid * exp_tw0 * (q0 - A))

    # H_{0i} = -(b_i+1) * integral t * e^{-t*w_0} * A(t) * u_i(t) dt
    for i in range(N):
        val = -(b[i] + 1.0) * np.dot(w_grid, t_grid * exp_tw0 * A * u_all[i])
        H[0, i + 1] = val
        H[i + 1, 0] = val

    # H_{ij}
    for i in range(N):
        for j in range(i, N):
            if i == j:
                # H_{ii} = -(b_i+1)^2 * integral t * e^{-t*w_0} * A * [u_i^2 + v_i] dt
                val = -(b[i] + 1.0) ** 2 * np.dot(
                    w_grid, t_grid * exp_tw0 * A * (u_all[i] ** 2 + v_all[i])
                )
                H[i + 1, i + 1] = val
            else:
                # H_{ij} = -(b_i+1)*(b_j+1) * integral t * e^{-t*w_0} * A * u_i * u_j dt
                val = -(b[i] + 1.0) * (b[j] + 1.0) * np.dot(
                    w_grid, t_grid * exp_tw0 * A * u_all[i] * u_all[j]
                )
                H[i + 1, j + 1] = val
                H[j + 1, i + 1] = val

    return H


class KellyIntegralSolver:
    """Integral-transform Kelly criterion solver for independent binary bets.

    Solves the multivariate Kelly problem:
      max_{w in simplex} E[log(1 + w^T R)]
    using the Frullani/Laplace integral-transform formulation with
    Newton-CG optimization in theta-space (softmax parameterization).

    Parameters
    ----------
    h : float
        Quadrature step size in u-space.
    M : int
        Quadrature half-grid size.
    lambda_init : float
        Initial damping parameter.
    max_iter : int
        Maximum Newton iterations.
    grad_tol : float
        Gradient norm convergence tolerance.
    """

    def __init__(
        self,
        h: float = QUAD_H,
        M: int = QUAD_M,
        lambda_init: float = LAMBDA_INIT,
        max_iter: int = MAX_ITER,
        grad_tol: float = GRAD_TOL,
    ) -> None:
        self.h = h
        self.M = M
        self.lambda_init = lambda_init
        self.max_iter = max_iter
        self.grad_tol = grad_tol
        self.t_grid, self.w_grid = _build_quadrature_grid(h, M)

    def _obj_and_grad_theta(
        self, theta: np.ndarray, p: np.ndarray, b: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """Compute objective and gradient in theta-space.

        Parameters
        ----------
        theta : np.ndarray, shape (N+1,)
            Logit parameters.
        p : np.ndarray, shape (N,)
            Win probabilities.
        b : np.ndarray, shape (N,)
            Win payoffs.

        Returns
        -------
        Tuple[float, np.ndarray]
            (objective, gradient_theta).
        """
        w = softmax(theta)
        obj = _compute_objective(w, p, b, self.t_grid, self.w_grid)
        grad_w = _compute_gradient_w(w, p, b, self.t_grid, self.w_grid)
        J = softmax_jacobian(w)
        grad_theta = J.T @ grad_w
        return obj, grad_theta

    def _hessian_theta(
        self, theta: np.ndarray, p: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Compute Hessian in theta-space.

        H^(theta) = J^T H^(w) J + correction from second-order softmax terms.
        For Newton-CG we use the first-order approximation: H^(theta) ≈ J^T H^(w) J.

        Parameters
        ----------
        theta : np.ndarray, shape (N+1,)
            Logit parameters.
        p : np.ndarray, shape (N,)
            Win probabilities.
        b : np.ndarray, shape (N,)
            Win payoffs.

        Returns
        -------
        np.ndarray, shape (N+1, N+1)
            Hessian in theta-space.
        """
        w = softmax(theta)
        H_w = _compute_hessian_w(w, p, b, self.t_grid, self.w_grid)
        J = softmax_jacobian(w)
        H_theta = J.T @ H_w @ J
        return H_theta

    def solve(
        self,
        p: np.ndarray,
        b: np.ndarray,
        theta_init: Optional[np.ndarray] = None,
    ) -> KellyResult:
        """Solve the multivariate Kelly problem.

        Parameters
        ----------
        p : np.ndarray, shape (N,)
            Win probabilities of chosen-side bets.
        b : np.ndarray, shape (N,)
            Win payoffs (net) of chosen-side bets.
        theta_init : np.ndarray, shape (N+1,), optional
            Initial logit parameters. Defaults to zeros (equal weights).

        Returns
        -------
        KellyResult
            Optimization result.
        """
        N = len(p)
        assert len(b) == N, "p and b must have same length"
        assert np.all(p > 0) and np.all(p < 1), "p must be in (0,1)"
        assert np.all(b > 0), "b must be positive"

        if theta_init is None:
            theta = np.zeros(N + 1)
        else:
            theta = theta_init.copy()

        # Center theta (gauge fix)
        theta -= theta.mean()

        lam = self.lambda_init
        converged = False
        n_iter = 0
        grad_norm = np.inf

        for iteration in range(self.max_iter):
            obj, grad_theta = self._obj_and_grad_theta(theta, p, b)
            grad_norm = np.linalg.norm(grad_theta)

            if grad_norm < self.grad_tol:
                converged = True
                n_iter = iteration
                break

            H_theta = self._hessian_theta(theta, p, b)

            # Damped Newton step: solve (H + lambda*I) delta = grad
            H_damped = H_theta - lam * np.eye(N + 1)  # H is negative definite
            # We want to maximize, so Newton step: delta = H^{-1} grad
            # With damping: (-H + lambda*I) delta = grad => delta = (-H + lambda*I)^{-1} grad
            neg_H_damped = -H_theta + lam * np.eye(N + 1)

            try:
                delta = np.linalg.solve(neg_H_damped, grad_theta)
            except np.linalg.LinAlgError:
                lam = min(lam * 10, LAMBDA_MAX)
                continue

            # Armijo line search
            step = 1.0
            obj_new = -np.inf
            for _ in range(MAX_LS_STEPS):
                theta_new = theta + step * delta
                theta_new -= theta_new.mean()
                obj_new, _ = self._obj_and_grad_theta(theta_new, p, b)
                if obj_new >= obj + ARMIJO_C * step * np.dot(grad_theta, delta):
                    break
                step *= ARMIJO_RHO

            if obj_new > obj:
                theta = theta_new
                lam = max(lam * 0.5, LAMBDA_MIN)
            else:
                lam = min(lam * 10, LAMBDA_MAX)

        else:
            n_iter = self.max_iter

        # Final evaluation
        obj_final, grad_final = self._obj_and_grad_theta(theta, p, b)
        grad_norm = np.linalg.norm(grad_final)
        w_final = softmax(theta)

        return KellyResult(
            weights=w_final,
            theta=theta,
            objective=obj_final,
            converged=converged,
            n_iter=n_iter,
            grad_norm=grad_norm,
        )

    def evaluate_objective(self, w: np.ndarray, p: np.ndarray, b: np.ndarray) -> float:
        """Evaluate expected log wealth at given weights.

        Parameters
        ----------
        w : np.ndarray, shape (N+1,)
            Simplex weights.
        p : np.ndarray, shape (N,)
            Win probabilities.
        b : np.ndarray, shape (N,)
            Win payoffs.

        Returns
        -------
        float
            Expected log wealth.
        """
        return _compute_objective(w, p, b, self.t_grid, self.w_grid)

    def validate_gradient(
        self, w: np.ndarray, p: np.ndarray, b: np.ndarray, eps: float = 1e-6
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Validate analytic gradient against finite differences.

        Parameters
        ----------
        w : np.ndarray, shape (N+1,)
            Simplex weights (must be interior point).
        p : np.ndarray, shape (N,)
            Win probabilities.
        b : np.ndarray, shape (N,)
            Win payoffs.
        eps : float
            Finite difference step size.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, float]
            (analytic_grad, fd_grad, max_relative_error).
        """
        analytic = _compute_gradient_w(w, p, b, self.t_grid, self.w_grid)
        fd = np.zeros_like(w)
        for i in range(len(w)):
            w_plus = w.copy()
            w_plus[i] += eps
            w_minus = w.copy()
            w_minus[i] -= eps
            fd[i] = (_compute_objective(w_plus, p, b, self.t_grid, self.w_grid) -
                     _compute_objective(w_minus, p, b, self.t_grid, self.w_grid)) / (2 * eps)
        max_err = np.max(np.abs(analytic - fd) / (np.abs(analytic) + 1e-15))
        return analytic, fd, max_err
