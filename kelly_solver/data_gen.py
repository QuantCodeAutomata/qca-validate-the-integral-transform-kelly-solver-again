"""Synthetic binary-bet instance generation for Kelly solver experiments.

Generates N-bet instances with independent binary bets across 4 disagreement
regimes and 3 variance levels as described in the paper.

Regimes:
  - 'gnd1': Logit-offset with GND shape beta=1 (Laplace)
  - 'gnd2': Logit-offset with GND shape beta=2 (Normal)
  - 'gnd6': Logit-offset with GND shape beta=6 (near-uniform)
  - 'beta': Beta-distributed p_raw with mode=q

Variance levels: {0.01, 0.025, 0.05} for Var(epsilon) in logit space.

Implementation notes:
  - Generalized normal: scipy.stats.gennorm(beta, loc=0, scale=s)
  - Scale calibrated analytically: s = sqrt(target_var * Gamma(1/beta) / Gamma(3/beta))
  - Beta regime: mode=q, logit-space variance matched to target via numerical solve
  - Tie handling: if p_raw == q exactly, redraw (rejection sampling, max 100 attempts)
  - Chosen side: if p_raw > q -> YES (p_i=p_raw, b_i=(1-q)/q)
                 if p_raw < q -> NO  (p_i=1-p_raw, b_i=q/(1-q))
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from scipy.special import logit as scipy_logit, expit as scipy_expit

from kelly_solver.utils import (
    calibrate_gennorm_scale,
    sample_gennorm,
    calibrate_beta_params,
    compute_bet_quantities,
)

# Variance levels for logit-offset epsilon
VARIANCE_LEVELS = [0.01, 0.025, 0.05]
VARIANCE_LABELS = ["low", "medium", "high"]

# GND shape parameters for logit-offset regimes
GND_BETAS = {"gnd1": 1.0, "gnd2": 2.0, "gnd6": 6.0}

# All 4 regimes
REGIMES = ["gnd1", "gnd2", "gnd6", "beta"]


@dataclass
class BetInstance:
    """Container for a single N-bet problem instance.

    Attributes
    ----------
    regime : str
        Disagreement regime identifier.
    var_level : float
        Target variance of logit-offset epsilon.
    var_label : str
        Human-readable variance label.
    instance_id : int
        Instance index within the regime/variance bucket.
    N : int
        Number of bets.
    q : np.ndarray, shape (N,)
        Market anchor probabilities.
    p_raw : np.ndarray, shape (N,)
        Raw belief probabilities before side selection.
    p_i : np.ndarray, shape (N,)
        Win probabilities of chosen-side bets.
    b_i : np.ndarray, shape (N,)
        Win payoffs (net) of chosen-side bets.
    mu_i : np.ndarray, shape (N,)
        Expected returns per bet.
    sigma2_i : np.ndarray, shape (N,)
        Variances per bet.
    f_star_i : np.ndarray, shape (N,)
        Standalone Kelly fractions.
    U_star_i : np.ndarray, shape (N,)
        Standalone optimal expected log wealth per bet.
    side : np.ndarray of str, shape (N,)
        'YES' or 'NO' for each bet.
    """

    regime: str
    var_level: float
    var_label: str
    instance_id: int
    N: int
    q: np.ndarray
    p_raw: np.ndarray
    p_i: np.ndarray
    b_i: np.ndarray
    mu_i: np.ndarray
    sigma2_i: np.ndarray
    f_star_i: np.ndarray
    U_star_i: np.ndarray
    side: np.ndarray = field(default_factory=lambda: np.array([]))


def _draw_p_raw_logit_offset(
    q: np.ndarray,
    beta: float,
    scale: float,
    rng: np.random.Generator,
    max_retries: int = 100,
) -> np.ndarray:
    """Draw p_raw from logit-offset model: Logit(p_raw) = Logit(q) + epsilon.

    Parameters
    ----------
    q : np.ndarray, shape (N,)
        Market anchor probabilities.
    beta : float
        GND shape parameter.
    scale : float
        GND scale (calibrated to target variance).
    rng : np.random.Generator
        Random number generator.
    max_retries : int
        Maximum rejection-sampling retries for ties.

    Returns
    -------
    np.ndarray, shape (N,)
        Raw belief probabilities in (0, 1).
    """
    N = len(q)
    logit_q = scipy_logit(q)
    p_raw = np.empty(N)
    for i in range(N):
        for _ in range(max_retries):
            eps = sample_gennorm(0.0, scale, beta, 1, rng)[0]
            p_candidate = scipy_expit(logit_q[i] + eps)
            if abs(p_candidate - q[i]) > 1e-12:
                p_raw[i] = p_candidate
                break
        else:
            # Fallback: use small perturbation
            p_raw[i] = q[i] + 1e-6 if q[i] < 0.5 else q[i] - 1e-6
    return p_raw


def _draw_p_raw_beta(
    q: np.ndarray,
    target_var: float,
    rng: np.random.Generator,
    max_retries: int = 100,
) -> np.ndarray:
    """Draw p_raw from Beta distribution with mode=q and logit-variance=target_var.

    Beta calibration rule:
      - mode = q => a = q*(kappa-2)+1, b = (1-q)*(kappa-2)+1 for kappa > 2
      - kappa chosen so Var(logit(Beta(a,b))) = target_var (numerical solve)
      - Tie handling: redraw if p_raw == q exactly (rejection sampling)

    Parameters
    ----------
    q : np.ndarray, shape (N,)
        Market anchor probabilities.
    target_var : float
        Target variance of logit(p_raw).
    rng : np.random.Generator
        Random number generator.
    max_retries : int
        Maximum rejection-sampling retries for ties.

    Returns
    -------
    np.ndarray, shape (N,)
        Raw belief probabilities in (0, 1).
    """
    from scipy.stats import beta as beta_dist

    N = len(q)
    p_raw = np.empty(N)

    # Cache calibrated (a, b) per unique q value
    _cache: dict = {}

    for i in range(N):
        qi = float(q[i])
        key = round(qi, 6)
        if key not in _cache:
            a, b = calibrate_beta_params(qi, target_var)
            _cache[key] = (a, b)
        a, b = _cache[key]

        for _ in range(max_retries):
            p_candidate = beta_dist.rvs(a, b, random_state=rng.integers(0, 2**31))
            p_candidate = float(np.clip(p_candidate, 1e-9, 1 - 1e-9))
            if abs(p_candidate - qi) > 1e-12:
                p_raw[i] = p_candidate
                break
        else:
            p_raw[i] = qi + 1e-6 if qi < 0.5 else qi - 1e-6

    return p_raw


def _convert_to_chosen_side(
    q: np.ndarray, p_raw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (q, p_raw) pairs to positive-edge chosen-side bets.

    If p_raw > q: choose YES, p_i = p_raw, b_i = (1-q)/q
    If p_raw < q: choose NO,  p_i = 1-p_raw, b_i = q/(1-q)

    Parameters
    ----------
    q : np.ndarray, shape (N,)
        Market anchor probabilities.
    p_raw : np.ndarray, shape (N,)
        Raw belief probabilities.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (p_i, b_i, side) where side is array of 'YES'/'NO' strings.
    """
    N = len(q)
    p_i = np.empty(N)
    b_i = np.empty(N)
    side = np.empty(N, dtype=object)

    for i in range(N):
        if p_raw[i] > q[i]:
            p_i[i] = p_raw[i]
            b_i[i] = (1.0 - q[i]) / q[i]
            side[i] = "YES"
        else:
            p_i[i] = 1.0 - p_raw[i]
            b_i[i] = q[i] / (1.0 - q[i])
            side[i] = "NO"

    return p_i, b_i, side


def generate_instance(
    N: int,
    regime: str,
    var_level: float,
    var_label: str,
    instance_id: int,
    rng: np.random.Generator,
) -> BetInstance:
    """Generate a single N-bet problem instance.

    Parameters
    ----------
    N : int
        Number of bets.
    regime : str
        One of 'gnd1', 'gnd2', 'gnd6', 'beta'.
    var_level : float
        Target variance of logit-offset epsilon.
    var_label : str
        Human-readable variance label.
    instance_id : int
        Instance index.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    BetInstance
        Fully populated bet instance.
    """
    # Draw market anchors
    q = rng.uniform(0.1, 0.9, size=N)

    # Draw p_raw according to regime
    if regime in GND_BETAS:
        beta_shape = GND_BETAS[regime]
        scale = calibrate_gennorm_scale(var_level, beta_shape)
        p_raw = _draw_p_raw_logit_offset(q, beta_shape, scale, rng)
    elif regime == "beta":
        p_raw = _draw_p_raw_beta(q, var_level, rng)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Convert to chosen-side bets
    p_i, b_i, side = _convert_to_chosen_side(q, p_raw)

    # Compute per-bet quantities
    mu_i = np.empty(N)
    sigma2_i = np.empty(N)
    f_star_i = np.empty(N)
    U_star_i = np.empty(N)

    for i in range(N):
        qty = compute_bet_quantities(float(p_i[i]), float(b_i[i]))
        mu_i[i] = qty["mu_i"]
        sigma2_i[i] = qty["sigma2_i"]
        f_star_i[i] = qty["f_star_i"]
        U_star_i[i] = qty["U_star_i"]

    return BetInstance(
        regime=regime,
        var_level=var_level,
        var_label=var_label,
        instance_id=instance_id,
        N=N,
        q=q,
        p_raw=p_raw,
        p_i=p_i,
        b_i=b_i,
        mu_i=mu_i,
        sigma2_i=sigma2_i,
        f_star_i=f_star_i,
        U_star_i=U_star_i,
        side=side,
    )


def generate_instances(
    N: int,
    n_instances: int,
    regime: str,
    var_level: float,
    var_label: str,
    base_seed: int = 42,
) -> List[BetInstance]:
    """Generate multiple N-bet instances for a given regime/variance combination.

    Parameters
    ----------
    N : int
        Number of bets per instance.
    n_instances : int
        Number of instances to generate.
    regime : str
        Disagreement regime.
    var_level : float
        Target variance of logit-offset epsilon.
    var_label : str
        Human-readable variance label.
    base_seed : int
        Base random seed for reproducibility.

    Returns
    -------
    List[BetInstance]
        List of generated instances.
    """
    instances = []
    for i in range(n_instances):
        rng = np.random.default_rng(base_seed + i * 1000)
        inst = generate_instance(N, regime, var_level, var_label, i, rng)
        instances.append(inst)
    return instances


def generate_all_instances(
    N: int,
    n_instances: int,
    base_seed: int = 42,
) -> List[BetInstance]:
    """Generate all 12 regime/variance combinations.

    Parameters
    ----------
    N : int
        Number of bets per instance.
    n_instances : int
        Number of instances per combination.
    base_seed : int
        Base random seed.

    Returns
    -------
    List[BetInstance]
        All instances across all 12 combinations.
    """
    all_instances = []
    combo_idx = 0
    for regime in REGIMES:
        for var_level, var_label in zip(VARIANCE_LEVELS, VARIANCE_LABELS):
            seed = base_seed + combo_idx * n_instances * 1000
            instances = generate_instances(N, n_instances, regime, var_level, var_label, seed)
            all_instances.extend(instances)
            combo_idx += 1
    return all_instances
