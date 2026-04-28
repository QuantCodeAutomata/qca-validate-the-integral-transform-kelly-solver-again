"""Exhaustive scenario enumeration Kelly solver for small N.

Enumerates all 2^N scenarios for N independent binary bets and optimizes
the exact expected log wealth objective using scipy.optimize.minimize
with softmax parameterization.

Softmax parameterization:
  w_j(theta) = exp(theta_j) / sum_m exp(theta_m), j=0,...,N
  w_0 = cash, w_1,...,w_N = risky weights

Objective:
  U(w) = sum_k pi_k * log(1 + w^T R_k)
where:
  - k indexes all 2^N scenarios
  - pi_k = prod_{i in win_k} p_i * prod_{i in loss_k} (1-p_i)
  - R_k[0] = 0 (cash has zero net return)
  - R_k[i] = b_i if bet i wins, -1 if bet i loses

Convergence verified by objective stability and small gradient norm.
"""

from __future__ import annotations

import numpy as np
from itertools import product as itertools_product
from typing import Optional, Tuple
from dataclasses import dataclass
from scipy.optimize import minimize

from kelly_solver.utils import softmax


@dataclass
class ExhaustiveResult:
    """Result of exhaustive Kelly optimization.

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
        Number of optimizer iterations.
    """

    weights: np.ndarray
    theta: np.ndarray
    objective: float
    converged: bool
    n_iter: int


def _enumerate_scenarios(
    p: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Enumerate all 2^N scenarios for N binary bets.

    Parameters
    ----------
    p : np.ndarray, shape (N,)
        Win probabilities.
    b : np.ndarray, shape (N,)
        Win payoffs (net).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (pi_k, R_k) where:
        - pi_k has shape (2^N,): scenario probabilities
        - R_k has shape (2^N, N+1): return vectors (cash=0, risky=b_i or -1)
    """
    N = len(p)
    n_scenarios = 2 ** N

    pi_k = np.zeros(n_scenarios)
    R_k = np.zeros((n_scenarios, N + 1))

    for k, outcome in enumerate(itertools_product([0, 1], repeat=N)):
        # outcome[i] = 1 means bet i wins, 0 means bet i loses
        log_prob = 0.0
        for i, win in enumerate(outcome):
            if win:
                log_prob += np.log(p[i])
                R_k[k, i + 1] = b[i]
            else:
                log_prob += np.log(1.0 - p[i])
                R_k[k, i + 1] = -1.0
        pi_k[k] = np.exp(log_prob)

    return pi_k, R_k


def _objective_exhaustive(
    theta: np.ndarray, pi_k: np.ndarray, R_k: np.ndarray
) -> float:
    """Negative expected log wealth for minimization.

    Parameters
    ----------
    theta : np.ndarray, shape (N+1,)
        Logit parameters.
    pi_k : np.ndarray, shape (2^N,)
        Scenario probabilities.
    R_k : np.ndarray, shape (2^N, N+1)
        Return vectors.

    Returns
    -------
    float
        Negative expected log wealth (for minimization).
    """
    w = softmax(theta)
    # Portfolio return in each scenario: 1 + w^T R_k
    portfolio_returns = 1.0 + R_k @ w
    # Clip to avoid log(0)
    portfolio_returns = np.maximum(portfolio_returns, 1e-300)
    obj = np.dot(pi_k, np.log(portfolio_returns))
    return -obj  # negative for minimization


def _gradient_exhaustive(
    theta: np.ndarray, pi_k: np.ndarray, R_k: np.ndarray
) -> np.ndarray:
    """Gradient of negative expected log wealth w.r.t. theta.

    Parameters
    ----------
    theta : np.ndarray, shape (N+1,)
        Logit parameters.
    pi_k : np.ndarray, shape (2^N,)
        Scenario probabilities.
    R_k : np.ndarray, shape (2^N, N+1)
        Return vectors.

    Returns
    -------
    np.ndarray, shape (N+1,)
        Gradient of negative objective.
    """
    w = softmax(theta)
    portfolio_returns = 1.0 + R_k @ w
    portfolio_returns = np.maximum(portfolio_returns, 1e-300)

    # Gradient w.r.t. w: sum_k pi_k * R_k[j] / (1 + w^T R_k)
    weights_k = pi_k / portfolio_returns  # shape (2^N,)
    grad_w = R_k.T @ weights_k  # shape (N+1,)

    # Chain rule through softmax: grad_theta = J^T grad_w
    # J[i,j] = w_i*(delta_ij - w_j)
    J = -np.outer(w, w)
    J[np.arange(len(w)), np.arange(len(w))] += w
    grad_theta = J.T @ grad_w

    return -grad_theta  # negative for minimization


class KellyExhaustiveSolver:
    """Exhaustive scenario enumeration Kelly solver for small N.

    Enumerates all 2^N scenarios and optimizes expected log wealth
    using L-BFGS-B with softmax parameterization.

    Parameters
    ----------
    max_iter : int
        Maximum optimizer iterations.
    tol : float
        Convergence tolerance.
    n_restarts : int
        Number of random restarts for robustness.
    """

    def __init__(
        self,
        max_iter: int = 1000,
        tol: float = 1e-12,
        n_restarts: int = 3,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts

    def solve(
        self,
        p: np.ndarray,
        b: np.ndarray,
        theta_init: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> ExhaustiveResult:
        """Solve the multivariate Kelly problem by exhaustive enumeration.

        Parameters
        ----------
        p : np.ndarray, shape (N,)
            Win probabilities.
        b : np.ndarray, shape (N,)
            Win payoffs (net).
        theta_init : np.ndarray, shape (N+1,), optional
            Initial logit parameters.
        rng : np.random.Generator, optional
            Random number generator for restarts.

        Returns
        -------
        ExhaustiveResult
            Optimization result.
        """
        N = len(p)
        assert len(b) == N
        assert N <= 20, f"Exhaustive enumeration only feasible for N<=20, got N={N}"

        pi_k, R_k = _enumerate_scenarios(p, b)

        if rng is None:
            rng = np.random.default_rng(42)

        best_obj = -np.inf
        best_result = None

        # Multiple restarts
        inits = []
        if theta_init is not None:
            inits.append(theta_init.copy())
        inits.append(np.zeros(N + 1))
        for _ in range(self.n_restarts - len(inits)):
            inits.append(rng.normal(0, 0.1, N + 1))

        for init in inits:
            result = minimize(
                fun=_objective_exhaustive,
                x0=init,
                jac=_gradient_exhaustive,
                args=(pi_k, R_k),
                method="L-BFGS-B",
                options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": self.tol},
            )
            obj = -result.fun
            if obj > best_obj:
                best_obj = obj
                best_result = result

        w_opt = softmax(best_result.x)
        return ExhaustiveResult(
            weights=w_opt,
            theta=best_result.x,
            objective=best_obj,
            converged=best_result.success,
            n_iter=best_result.nit,
        )

    def evaluate_objective(self, w: np.ndarray, p: np.ndarray, b: np.ndarray) -> float:
        """Evaluate expected log wealth at given weights using exact enumeration.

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
        pi_k, R_k = _enumerate_scenarios(p, b)
        portfolio_returns = 1.0 + R_k @ w
        portfolio_returns = np.maximum(portfolio_returns, 1e-300)
        return float(np.dot(pi_k, np.log(portfolio_returns)))
