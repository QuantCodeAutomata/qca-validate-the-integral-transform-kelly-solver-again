"""Experiment 1: Validate integral-transform Kelly solver against exhaustive enumeration.

Reproduces Claim A and Table 1 from the paper.

Methodology:
  - Generate 12,000 instances: 4 regimes x 3 variance levels x 1000 instances, N=10
  - For each instance, solve with both exhaustive enumeration and integral-transform solver
  - Compute per-instance validation metrics:
    1. Relative objective difference: |f_int - f_exh| / max(|f_exh|, 1e-15)
    2. Leverage difference: |sum(w_int[1:]) - sum(w_exh[1:])|
    3. Cosine difference: 1 - (w_int . w_exh) / (||w_int|| ||w_exh||) [full simplex weights]
    4. Exhaustive eval discrepancy: |f_int_reported - f_exh(w_int)|
  - Aggregate by regime/variance: report maximum absolute discrepancy over 1000 instances

Internal validation checks (run before batch):
  - Q(0) = 1, A(0) = 1
  - Objective agreement with exhaustive on random portfolios
  - Analytic gradient vs finite differences
  - Hessian-vector products vs finite-difference directional derivatives
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from kelly_solver.data_gen import (
    generate_instances, REGIMES, VARIANCE_LEVELS, VARIANCE_LABELS, BetInstance
)
from kelly_solver.kelly_integral import KellyIntegralSolver, _compute_objective, _compute_log_A
from kelly_solver.kelly_exhaustive import KellyExhaustiveSolver
from kelly_solver.utils import softmax

# Experiment configuration
N = 10
N_INSTANCES = 100  # Reduced from 1000 for feasibility; paper uses 1000
BASE_SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def validate_integral_implementation(
    p: np.ndarray, b: np.ndarray, solver: KellyIntegralSolver
) -> Dict[str, float]:
    """Run internal validation checks on the integral-transform implementation.

    Checks:
    1. A(0) = 1 (product of F_i(0) = 1)
    2. Objective agreement with exhaustive on a random portfolio
    3. Analytic gradient vs finite differences
    4. Hessian-vector product vs finite-difference directional derivative

    Parameters
    ----------
    p : np.ndarray, shape (N,)
        Win probabilities.
    b : np.ndarray, shape (N,)
        Win payoffs.
    solver : KellyIntegralSolver
        Solver instance.

    Returns
    -------
    Dict[str, float]
        Validation metrics.
    """
    N = len(p)
    rng = np.random.default_rng(0)

    # Check 1: A(0) = 1
    # At t=0: F_i(0) = (1-p_i) + p_i = 1, so A(0) = 1
    t_zero = np.array([1e-10])
    c_test = np.ones(N) * 0.1
    log_A_zero = _compute_log_A(t_zero, p, c_test)
    A_zero = np.exp(log_A_zero[0])
    check_A0 = abs(A_zero - 1.0)

    # Check 2: Objective agreement with exhaustive on random portfolio
    theta_rand = rng.normal(0, 0.5, N + 1)
    w_rand = softmax(theta_rand)
    obj_integral = _compute_objective(w_rand, p, b, solver.t_grid, solver.w_grid)
    exh_solver = KellyExhaustiveSolver()
    obj_exhaustive = exh_solver.evaluate_objective(w_rand, p, b)
    check_obj_agreement = abs(obj_integral - obj_exhaustive)

    # Check 3: Analytic gradient vs finite differences
    _, _, max_grad_err = solver.validate_gradient(w_rand, p, b, eps=1e-6)

    # Check 4: Hessian-vector product vs finite-difference directional derivative
    from kelly_solver.kelly_integral import _compute_gradient_w, _compute_hessian_w
    v_dir = rng.normal(0, 1, N + 1)
    v_dir /= np.linalg.norm(v_dir)
    H = _compute_hessian_w(w_rand, p, b, solver.t_grid, solver.w_grid)
    Hv_analytic = H @ v_dir
    eps = 1e-6
    g_plus = _compute_gradient_w(w_rand + eps * v_dir, p, b, solver.t_grid, solver.w_grid)
    g_minus = _compute_gradient_w(w_rand - eps * v_dir, p, b, solver.t_grid, solver.w_grid)
    Hv_fd = (g_plus - g_minus) / (2 * eps)
    max_hess_err = float(np.max(np.abs(Hv_analytic - Hv_fd) / (np.abs(Hv_analytic) + 1e-15)))

    return {
        "A0_error": float(check_A0),
        "obj_agreement": float(check_obj_agreement),
        "max_grad_error": float(max_grad_err),
        "max_hess_error": float(max_hess_err),
    }


def compute_validation_metrics(
    w_int: np.ndarray,
    w_exh: np.ndarray,
    f_int: float,
    f_exh: float,
    p: np.ndarray,
    b: np.ndarray,
    exh_solver: KellyExhaustiveSolver,
) -> Dict[str, float]:
    """Compute per-instance validation metrics.

    Parameters
    ----------
    w_int : np.ndarray, shape (N+1,)
        Integral solver optimal weights.
    w_exh : np.ndarray, shape (N+1,)
        Exhaustive solver optimal weights.
    f_int : float
        Integral solver optimal objective.
    f_exh : float
        Exhaustive solver optimal objective.
    p : np.ndarray
        Win probabilities.
    b : np.ndarray
        Win payoffs.
    exh_solver : KellyExhaustiveSolver
        Exhaustive solver for cross-evaluation.

    Returns
    -------
    Dict[str, float]
        Validation metrics.
    """
    # 1. Relative objective difference
    rel_obj_diff = abs(f_int - f_exh) / max(abs(f_exh), 1e-15)

    # 2. Leverage difference (sum of risky weights)
    leverage_int = np.sum(w_int[1:])
    leverage_exh = np.sum(w_exh[1:])
    leverage_diff = abs(leverage_int - leverage_exh)

    # 3. Cosine difference (full simplex weights)
    norm_int = np.linalg.norm(w_int)
    norm_exh = np.linalg.norm(w_exh)
    if norm_int > 1e-15 and norm_exh > 1e-15:
        cosine_sim = np.dot(w_int, w_exh) / (norm_int * norm_exh)
        cosine_diff = 1.0 - cosine_sim
    else:
        cosine_diff = 0.0

    # 4. Exhaustive evaluation discrepancy
    f_exh_at_wint = exh_solver.evaluate_objective(w_int, p, b)
    exh_eval_discrepancy = abs(f_int - f_exh_at_wint)

    return {
        "rel_obj_diff": float(rel_obj_diff),
        "leverage_diff": float(leverage_diff),
        "cosine_diff": float(cosine_diff),
        "exh_eval_discrepancy": float(exh_eval_discrepancy),
    }


def run_experiment_1(n_instances: int = N_INSTANCES, verbose: bool = True) -> pd.DataFrame:
    """Run Experiment 1: integral-transform vs exhaustive solver validation.

    Parameters
    ----------
    n_instances : int
        Number of instances per regime/variance combination.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    pd.DataFrame
        Results table with max discrepancies per regime/variance combination.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    int_solver = KellyIntegralSolver()
    exh_solver = KellyExhaustiveSolver()

    # Run internal validation first
    if verbose:
        print("Running internal validation checks...")
    rng_val = np.random.default_rng(999)
    p_val = rng_val.uniform(0.3, 0.7, N)
    b_val = rng_val.uniform(0.5, 3.0, N)
    val_checks = validate_integral_implementation(p_val, b_val, int_solver)
    if verbose:
        print(f"  A(0) error: {val_checks['A0_error']:.2e}")
        print(f"  Obj agreement: {val_checks['obj_agreement']:.2e}")
        print(f"  Max gradient error: {val_checks['max_grad_error']:.2e}")
        print(f"  Max Hessian error: {val_checks['max_hess_error']:.2e}")

    all_results = []

    for regime in REGIMES:
        for var_level, var_label in zip(VARIANCE_LEVELS, VARIANCE_LABELS):
            if verbose:
                print(f"\nRegime={regime}, Var={var_label} ({var_level})")

            instances = generate_instances(
                N=N,
                n_instances=n_instances,
                regime=regime,
                var_level=var_level,
                var_label=var_label,
                base_seed=BASE_SEED,
            )

            metrics_list = []
            for inst_idx, inst in enumerate(instances):
                # Solve with integral-transform solver
                int_result = int_solver.solve(inst.p_i, inst.b_i)

                # Solve with exhaustive solver
                exh_result = exh_solver.solve(
                    inst.p_i, inst.b_i,
                    rng=np.random.default_rng(BASE_SEED + inst_idx)
                )

                # Compute validation metrics
                metrics = compute_validation_metrics(
                    int_result.weights, exh_result.weights,
                    int_result.objective, exh_result.objective,
                    inst.p_i, inst.b_i, exh_solver
                )
                metrics["regime"] = regime
                metrics["var_level"] = var_level
                metrics["var_label"] = var_label
                metrics["instance_id"] = inst_idx
                metrics["f_int"] = int_result.objective
                metrics["f_exh"] = exh_result.objective
                metrics["int_converged"] = int_result.converged
                metrics["exh_converged"] = exh_result.converged
                metrics_list.append(metrics)

            # Aggregate: max absolute discrepancy over instances
            df_combo = pd.DataFrame(metrics_list)
            max_rel_obj = df_combo["rel_obj_diff"].max()
            max_leverage = df_combo["leverage_diff"].max()
            max_cosine = df_combo["cosine_diff"].max()
            max_exh_eval = df_combo["exh_eval_discrepancy"].max()

            if verbose:
                print(f"  Max rel obj diff:      {max_rel_obj:.3e}")
                print(f"  Max leverage diff:     {max_leverage:.3e}")
                print(f"  Max cosine diff:       {max_cosine:.3e}")
                print(f"  Max exh eval discr:    {max_exh_eval:.3e}")

            all_results.append({
                "regime": regime,
                "var_level": var_level,
                "var_label": var_label,
                "max_rel_obj_diff": max_rel_obj,
                "max_leverage_diff": max_leverage,
                "max_cosine_diff": max_cosine,
                "max_exh_eval_discrepancy": max_exh_eval,
                "n_instances": n_instances,
            })

    df_results = pd.DataFrame(all_results)

    # Save results
    df_results.to_csv(os.path.join(RESULTS_DIR, "exp1_table1.csv"), index=False)

    # Create Table 1 visualization
    _plot_table1(df_results)

    return df_results


def _plot_table1(df: pd.DataFrame) -> None:
    """Create Table 1 visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = [
        ("max_rel_obj_diff", "Max Relative Objective Difference"),
        ("max_leverage_diff", "Max Leverage Difference"),
        ("max_cosine_diff", "Max Cosine Difference"),
        ("max_exh_eval_discrepancy", "Max Exhaustive Eval Discrepancy"),
    ]

    for ax, (metric, title) in zip(axes.flat, metrics):
        pivot = df.pivot_table(
            values=metric, index="regime", columns="var_label", aggfunc="first"
        )
        # Reorder columns
        col_order = [c for c in ["low", "medium", "high"] if c in pivot.columns]
        pivot = pivot[col_order]

        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_yticks(range(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(pivot.index)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Variance Level")
        ax.set_ylabel("Regime")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                ax.text(j, i, f"{val:.2e}", ha="center", va="center", fontsize=8)

        plt.colorbar(im, ax=ax)

    plt.suptitle("Experiment 1: Table 1 — Max Discrepancies (Integral vs Exhaustive)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_table1.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    t0 = time.time()
    results = run_experiment_1(n_instances=N_INSTANCES, verbose=True)
    elapsed = time.time() - t0
    print(f"\nExperiment 1 completed in {elapsed:.1f}s")
    print("\nTable 1 Summary:")
    print(results.to_string(index=False))
