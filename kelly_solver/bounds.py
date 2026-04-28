"""Lower and upper bound constructions for multivariate Kelly problems.

Lower bound (greedy):
  Rank bets by standalone optimal expected log wealth U_i* (descending).
  For each target size n, select top n bets and solve exact n-bet Kelly subproblem.

Lower bound (stepwise):
  At n=1, select the single bet with highest U_i*.
  At n>1, starting from the (n-1)-bet optimal set, test all N-n+1 ways to add
  one remaining bet, solve each n-bet subproblem, keep the best.

Upper bound:
  Rank bets by expected return mu_i (descending).
  For threshold n, let mu_(n) = n-th highest expected return.
  Replace the n-th ranked lottery by a default-free bond with return mu_(n).
  Redenominate surviving risky bets (top n-1) relative to the bond:
    b_i' = (1+b_i)/(1+mu_(n)) - 1  (win payoff in bond units)
    loss payoff = -1 (lose entire bet in bond units)
  Solve modified Kelly problem over n-1 risky bets + cash (in bond units).
  Add back log(1+mu_(n)) to express in original numeraire.

Implementation notes:
  - Subproblem solver: integral-transform solver (scales to larger n)
  - Consistent solver used for both greedy and stepwise methods
  - All subproblems include cash weight (endogenous cash)
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple

from kelly_solver.kelly_integral import KellyIntegralSolver, KellyResult
from kelly_solver.data_gen import BetInstance


def greedy_lower_bound(
    instance: BetInstance,
    n: int,
    solver: Optional[KellyIntegralSolver] = None,
) -> Tuple[float, np.ndarray, List[int]]:
    """Compute greedy lower bound for subproblem size n.

    Ranks bets by U_i* (descending), selects top n, solves exact n-bet subproblem.

    Parameters
    ----------
    instance : BetInstance
        Problem instance with N bets.
    n : int
        Subproblem size (number of bets to include).
    solver : KellyIntegralSolver, optional
        Solver instance. Created if not provided.

    Returns
    -------
    Tuple[float, np.ndarray, List[int]]
        (objective_value, weights_n+1, selected_indices)
        weights_n+1 has shape (n+1,): [cash, w_1, ..., w_n]
    """
    if solver is None:
        solver = KellyIntegralSolver()

    N = instance.N
    assert 1 <= n <= N, f"n must be in [1, N], got n={n}, N={N}"

    # Rank by U_i* descending
    ranking = np.argsort(-instance.U_star_i)
    selected = list(ranking[:n])

    p_sub = instance.p_i[selected]
    b_sub = instance.b_i[selected]

    result = solver.solve(p_sub, b_sub)
    return result.objective, result.weights, selected


def stepwise_lower_bound(
    instance: BetInstance,
    n: int,
    solver: Optional[KellyIntegralSolver] = None,
) -> Tuple[float, np.ndarray, List[int]]:
    """Compute stepwise optimal lower bound for subproblem size n.

    Recursively builds the optimal n-bet set by starting from the best (n-1)-bet
    set and testing all ways to add one remaining bet.

    Parameters
    ----------
    instance : BetInstance
        Problem instance with N bets.
    n : int
        Subproblem size.
    solver : KellyIntegralSolver, optional
        Solver instance.

    Returns
    -------
    Tuple[float, np.ndarray, List[int]]
        (objective_value, weights_n+1, selected_indices)
    """
    if solver is None:
        solver = KellyIntegralSolver()

    N = instance.N
    assert 1 <= n <= N

    # Step 1: find best single bet
    best_1_idx = int(np.argmax(instance.U_star_i))
    current_set = [best_1_idx]

    if n == 1:
        p_sub = instance.p_i[current_set]
        b_sub = instance.b_i[current_set]
        result = solver.solve(p_sub, b_sub)
        return result.objective, result.weights, current_set

    # Recursively expand
    for target_size in range(2, n + 1):
        remaining = [i for i in range(N) if i not in current_set]
        best_obj = -np.inf
        best_set = None
        best_weights = None

        for candidate in remaining:
            trial_set = current_set + [candidate]
            p_sub = instance.p_i[trial_set]
            b_sub = instance.b_i[trial_set]
            result = solver.solve(p_sub, b_sub)
            if result.objective > best_obj:
                best_obj = result.objective
                best_set = trial_set
                best_weights = result.weights

        current_set = best_set

    # Final solve for the selected set
    p_sub = instance.p_i[current_set]
    b_sub = instance.b_i[current_set]
    result = solver.solve(p_sub, b_sub)
    return result.objective, result.weights, current_set


def upper_bound(
    instance: BetInstance,
    n: int,
    solver: Optional[KellyIntegralSolver] = None,
) -> float:
    """Compute upper bound for subproblem size n.

    Upper bound construction (bond redenomination):
    1. Rank bets by mu_i (descending).
    2. Let mu_(n) = n-th highest expected return.
    3. Replace n-th ranked lottery by default-free bond with return mu_(n).
    4. Redenominate top n-1 bets relative to bond:
       b_i' = (1+b_i)/(1+mu_(n)) - 1  (win payoff in bond units)
       loss payoff = -1 (unchanged in bond units)
    5. Solve modified Kelly problem over n-1 risky bets + cash.
    6. Add log(1+mu_(n)) to express in original numeraire.

    Parameters
    ----------
    instance : BetInstance
        Problem instance with N bets.
    n : int
        Threshold index for upper bound.
    solver : KellyIntegralSolver, optional
        Solver instance.

    Returns
    -------
    float
        Upper bound on optimal expected log wealth.
    """
    if solver is None:
        solver = KellyIntegralSolver()

    N = instance.N
    assert 1 <= n <= N

    # Rank by mu_i descending
    mu_ranking = np.argsort(-instance.mu_i)
    # n-th highest mu (0-indexed: index n-1)
    mu_n = instance.mu_i[mu_ranking[n - 1]]

    # If n == 1, the upper bound is just log(1 + mu_(1)) from the bond
    # (no risky bets survive after redenomination)
    if n == 1 or mu_n <= -1.0:
        return float(np.log(1.0 + max(mu_n, 0.0)))

    # Top n-1 surviving risky bets
    surviving_indices = list(mu_ranking[:n - 1])
    p_surv = instance.p_i[surviving_indices]
    b_surv = instance.b_i[surviving_indices]

    # Redenominate: b_i' = (1+b_i)/(1+mu_n) - 1
    # Win gross return in bond units: (1+b_i)/(1+mu_n)
    # Loss gross return in bond units: 0/(1+mu_n) = 0 => net = -1
    b_prime = (1.0 + b_surv) / (1.0 + mu_n) - 1.0

    # Filter out non-positive-edge bets after redenomination
    # (bets with b_prime <= 0 or negative Kelly fraction)
    valid_mask = b_prime > 0
    if not np.any(valid_mask):
        return float(np.log(1.0 + mu_n))

    p_valid = p_surv[valid_mask]
    b_valid = b_prime[valid_mask]

    # Solve modified Kelly problem
    result = solver.solve(p_valid, b_valid)

    # Add back log(1+mu_n) to convert from bond units to original numeraire
    upper = result.objective + np.log(1.0 + mu_n)
    return float(upper)


def compute_bound_curve(
    instance: BetInstance,
    n_values: List[int],
    solver: Optional[KellyIntegralSolver] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute lower and upper bound curves over a grid of subproblem sizes.

    Parameters
    ----------
    instance : BetInstance
        Problem instance.
    n_values : List[int]
        List of subproblem sizes n.
    solver : KellyIntegralSolver, optional
        Solver instance.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (f_lower, f_upper, y_ratio) arrays of shape (len(n_values),).
    """
    if solver is None:
        solver = KellyIntegralSolver()

    f_lower = np.zeros(len(n_values))
    f_upper = np.zeros(len(n_values))

    for idx, n in enumerate(n_values):
        lb, _, _ = greedy_lower_bound(instance, n, solver)
        ub = upper_bound(instance, n, solver)
        f_lower[idx] = lb
        f_upper[idx] = ub

    # y = f_lower / f_upper, handle edge cases
    y_ratio = np.where(
        f_upper > 1e-15,
        np.clip(f_lower / f_upper, 0.0, 1.0),
        0.0,
    )
    return f_lower, f_upper, y_ratio
