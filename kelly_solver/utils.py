"""Shared utility functions for Kelly solver experiments."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import gennorm
from scipy.optimize import brentq
from typing import Tuple


def softmax(theta: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over theta vector.

    Parameters
    ----------
    theta : np.ndarray, shape (N+1,)
        Logit parameters; index 0 is cash.

    Returns
    -------
    np.ndarray, shape (N+1,)
        Simplex weights summing to 1.
    """
    shifted = theta - np.max(theta)
    exp_t = np.exp(shifted)
    return exp_t / exp_t.sum()


def softmax_jacobian(w: np.ndarray) -> np.ndarray:
    """Jacobian dw/dtheta for softmax parameterization.

    Parameters
    ----------
    w : np.ndarray, shape (N+1,)
        Softmax weights.

    Returns
    -------
    np.ndarray, shape (N+1, N+1)
        Jacobian matrix J[i,j] = dw_i/dtheta_j = w_i*(delta_ij - w_j).
    """
    n = len(w)
    J = -np.outer(w, w)
    J[np.arange(n), np.arange(n)] += w
    return J


def log_sum_exp(log_vals: np.ndarray) -> float:
    """Numerically stable log-sum-exp.

    Parameters
    ----------
    log_vals : np.ndarray
        Array of log values.

    Returns
    -------
    float
        log(sum(exp(log_vals))).
    """
    max_val = np.max(log_vals)
    return max_val + np.log(np.sum(np.exp(log_vals - max_val)))


def softplus(x: float) -> float:
    """Softplus activation: log(1 + exp(x)), numerically stable.

    Parameters
    ----------
    x : float
        Input value.

    Returns
    -------
    float
        softplus(x) > 0.
    """
    if x > 30:
        return x
    return np.log1p(np.exp(x))


def inv_softplus(y: float) -> float:
    """Inverse softplus: log(exp(y) - 1).

    Parameters
    ----------
    y : float
        Positive input value.

    Returns
    -------
    float
        x such that softplus(x) = y.
    """
    if y > 30:
        return y
    return np.log(np.expm1(y))


def gennorm_variance(scale: float, beta: float) -> float:
    """Variance of generalized normal distribution GND(0, scale, beta).

    Var = scale^2 * Gamma(3/beta) / Gamma(1/beta)

    Parameters
    ----------
    scale : float
        Scale parameter.
    beta : float
        Shape parameter.

    Returns
    -------
    float
        Variance.
    """
    from scipy.special import gamma
    return scale**2 * gamma(3.0 / beta) / gamma(1.0 / beta)


def calibrate_gennorm_scale(target_var: float, beta: float) -> float:
    """Calibrate generalized normal scale so variance equals target_var.

    Var = scale^2 * Gamma(3/beta) / Gamma(1/beta)
    => scale = sqrt(target_var * Gamma(1/beta) / Gamma(3/beta))

    Parameters
    ----------
    target_var : float
        Target variance for epsilon.
    beta : float
        Shape parameter of generalized normal.

    Returns
    -------
    float
        Calibrated scale parameter.
    """
    from scipy.special import gamma
    ratio = gamma(1.0 / beta) / gamma(3.0 / beta)
    return np.sqrt(target_var * ratio)


def sample_gennorm(loc: float, scale: float, beta: float, size: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Sample from generalized normal distribution.

    Uses scipy.stats.gennorm which parameterizes as GND(beta, loc, scale).
    Note: scipy's gennorm uses shape parameter beta directly.

    Parameters
    ----------
    loc : float
        Location (mean).
    scale : float
        Scale parameter.
    beta : float
        Shape parameter (beta=1 -> Laplace, beta=2 -> Normal, beta->inf -> Uniform).
    size : int
        Number of samples.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray
        Samples of shape (size,).
    """
    # scipy.stats.gennorm(beta, loc, scale) matches GND(loc, scale, beta)
    u = rng.random(size)
    return gennorm.ppf(u, beta, loc=loc, scale=scale)


def calibrate_beta_params(q: float, target_var_logit: float) -> Tuple[float, float]:
    """Calibrate Beta(a, b) parameters so mode=q and logit-space variance matches target.

    Mode of Beta(a,b) = (a-1)/(a+b-2) for a,b > 1.
    We set mode = q and match the variance of logit(p_raw) to target_var_logit.

    Implementation: fix mode=q, parameterize by concentration kappa = a+b,
    then a = q*(kappa-2)+1, b = (1-q)*(kappa-2)+1.
    Numerically solve for kappa such that Var(logit(Beta(a,b))) = target_var_logit.

    Parameters
    ----------
    q : float
        Market anchor probability (mode target).
    target_var_logit : float
        Target variance of logit(p_raw).

    Returns
    -------
    Tuple[float, float]
        (a, b) parameters for Beta distribution.
    """
    from scipy.stats import beta as beta_dist

    def logit_var_for_kappa(kappa: float) -> float:
        if kappa <= 2.0:
            return np.inf
        a = q * (kappa - 2.0) + 1.0
        b = (1.0 - q) * (kappa - 2.0) + 1.0
        # Monte Carlo estimate of Var(logit(Beta(a,b)))
        samples = beta_dist.rvs(a, b, size=5000, random_state=42)
        samples = np.clip(samples, 1e-9, 1 - 1e-9)
        return np.var(logit(samples))

    # Search for kappa in [2.01, 1000]
    try:
        kappa_opt = brentq(
            lambda k: logit_var_for_kappa(k) - target_var_logit,
            2.01, 1000.0, xtol=1e-6, maxiter=100
        )
    except ValueError:
        # If target variance is too large, use minimum concentration
        kappa_opt = 2.5

    a = q * (kappa_opt - 2.0) + 1.0
    b = (1.0 - q) * (kappa_opt - 2.0) + 1.0
    return a, b


def compute_bet_quantities(p_i: float, b_i: float) -> dict:
    """Compute standard per-bet Kelly quantities.

    Parameters
    ----------
    p_i : float
        Win probability of chosen-side bet.
    b_i : float
        Win payoff (net) of chosen-side bet.

    Returns
    -------
    dict
        Dictionary with keys: mu_i, sigma2_i, f_star_i, U_star_i.
    """
    mu_i = p_i * (1.0 + b_i) - 1.0
    sigma2_i = p_i * (1.0 - p_i) * (1.0 + b_i) ** 2
    # Standalone Kelly fraction: f* = p - (1-p)/b
    f_star_i = p_i - (1.0 - p_i) / b_i
    f_star_i = max(f_star_i, 0.0)  # long-only
    # Standalone optimal expected log wealth
    if f_star_i > 0:
        U_star_i = p_i * np.log(1.0 + f_star_i * b_i) + (1.0 - p_i) * np.log(1.0 - f_star_i)
    else:
        U_star_i = 0.0
    return {"mu_i": mu_i, "sigma2_i": sigma2_i, "f_star_i": f_star_i, "U_star_i": U_star_i}
