"""Feature extraction for sigmoid parameter prediction.

Extracts a 14-dimensional feature vector from each bet instance.
Features are computed strictly from cross-sectional statistics of the
N bets in the instance, using no fitted y-curve values or test-set info.

Feature set (14 features):
  1.  mean(mu_i)                    - mean expected return
  2.  std(mu_i)                     - std of expected returns
  3.  skew(mu_i)                    - skewness of expected returns
  4.  log(kurt(mu_i) + 1)           - log raw kurtosis of expected returns
  5.  mean(sigma2_i)                - mean variance per bet
  6.  std(sigma2_i)                 - std of variances
  7.  mean(U_star_i)                - mean standalone optimal log wealth
  8.  std(U_star_i)                 - std of standalone optimal log wealth
  9.  skew(U_star_i)                - skewness of U_star_i
  10. log(kurt(U_star_i) + 1)       - log raw kurtosis of U_star_i
  11. mean(b_i)                     - mean win payoff
  12. std(b_i)                      - std of win payoffs
  13. mean(p_i)                     - mean win probability
  14. std(p_i)                      - std of win probabilities

Notes:
  - Raw kurtosis (not excess) used; log(kurt+1) ensures positivity before logging
  - All moments computed as sample moments across N bets
  - N is not included as a feature (it's used as a grouping variable)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurtosis
from typing import List

from kelly_solver.data_gen import BetInstance

FEATURE_NAMES: List[str] = [
    "mean_mu",
    "std_mu",
    "skew_mu",
    "log_kurt_mu",
    "mean_sigma2",
    "std_sigma2",
    "mean_U_star",
    "std_U_star",
    "skew_U_star",
    "log_kurt_U_star",
    "mean_b",
    "std_b",
    "mean_p",
    "std_p",
]

N_FEATURES = len(FEATURE_NAMES)
assert N_FEATURES == 14, f"Expected 14 features, got {N_FEATURES}"


def extract_features(instance: BetInstance) -> np.ndarray:
    """Extract 14-dimensional feature vector from a bet instance.

    Parameters
    ----------
    instance : BetInstance
        Problem instance with N bets.

    Returns
    -------
    np.ndarray, shape (14,)
        Feature vector.
    """
    mu = instance.mu_i
    sigma2 = instance.sigma2_i
    U_star = instance.U_star_i
    b = instance.b_i
    p = instance.p_i

    def safe_skew(arr: np.ndarray) -> float:
        if len(arr) < 3 or np.std(arr) < 1e-15:
            return 0.0
        return float(scipy_skew(arr, bias=True))

    def safe_log_kurt(arr: np.ndarray) -> float:
        """Raw kurtosis (not excess), then log(kurt + 1)."""
        if len(arr) < 4 or np.std(arr) < 1e-15:
            return 0.0
        # scipy kurtosis with fisher=False gives raw kurtosis
        kurt = float(scipy_kurtosis(arr, fisher=False, bias=True))
        return float(np.log(max(kurt + 1.0, 1e-9)))

    features = np.array([
        float(np.mean(mu)),           # 1
        float(np.std(mu)),            # 2
        safe_skew(mu),                # 3
        safe_log_kurt(mu),            # 4
        float(np.mean(sigma2)),       # 5
        float(np.std(sigma2)),        # 6
        float(np.mean(U_star)),       # 7
        float(np.std(U_star)),        # 8
        safe_skew(U_star),            # 9
        safe_log_kurt(U_star),        # 10
        float(np.mean(b)),            # 11
        float(np.std(b)),             # 12
        float(np.mean(p)),            # 13
        float(np.std(p)),             # 14
    ])

    assert len(features) == N_FEATURES
    return features


def extract_features_batch(instances: List[BetInstance]) -> np.ndarray:
    """Extract features for a list of instances.

    Parameters
    ----------
    instances : List[BetInstance]
        List of problem instances.

    Returns
    -------
    np.ndarray, shape (len(instances), 14)
        Feature matrix.
    """
    return np.array([extract_features(inst) for inst in instances])
