"""Experiment 3: Sigmoid scaling law for lower-to-upper bound shortfall curves.

Reproduces Claim C, Table 3, and bound-curve analysis from the paper.

Methodology:
  - Generate instances for N in {20,40,...,200}, 4 regimes x 3 variance levels x 1000 instances
  - For each instance, compute y(n) = f_lower(n) / f_upper(n) over x = n/N grid
  - Fit per-instance sigmoid: y_hat(x) = (1 + Q*exp(-B*Logit(x)))^(-1/v)
  - Report goodness-of-fit: mean MSE, median MAE, median R^2 on log y
  - Reproduce Table 3 structure

Note: Reduced instance counts for feasibility (paper uses 1000 per combination).
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple

from kelly_solver.data_gen import (
    generate_instances, REGIMES, VARIANCE_LEVELS, VARIANCE_LABELS
)
from kelly_solver.kelly_integral import KellyIntegralSolver
from kelly_solver.bounds import greedy_lower_bound, upper_bound
from kelly_solver.sigmoid_fit import fit_sigmoid, sigmoid_model

# Experiment configuration
N_VALUES = [20, 40, 60, 80, 100]  # Reduced from {20,...,200} for feasibility
N_INSTANCES = 20  # Reduced from 1000 for feasibility
BASE_SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def compute_bound_curve_for_instance(
    inst,
    n_values: List[int],
    solver: KellyIntegralSolver,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute lower bound, upper bound, and y-ratio curves for one instance.

    Parameters
    ----------
    inst : BetInstance
        Problem instance.
    n_values : List[int]
        Subproblem sizes to evaluate.
    solver : KellyIntegralSolver
        Solver instance.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        (f_lower, f_upper, y_ratio) arrays.
    """
    f_lower = np.zeros(len(n_values))
    f_upper = np.zeros(len(n_values))

    for idx, n in enumerate(n_values):
        lb, _, _ = greedy_lower_bound(inst, n, solver)
        ub = upper_bound(inst, n, solver)
        f_lower[idx] = lb
        f_upper[idx] = max(ub, 1e-15)

    y_ratio = np.clip(f_lower / f_upper, 1e-9, 1.0 - 1e-9)
    return f_lower, f_upper, y_ratio


def run_experiment_3(
    n_instances: int = N_INSTANCES,
    n_values_list: List[int] = N_VALUES,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Experiment 3: sigmoid scaling law.

    Parameters
    ----------
    n_instances : int
        Number of instances per combination.
    n_values_list : List[int]
        Problem sizes N to evaluate.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (instance_results, table3_summary).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    solver = KellyIntegralSolver()
    all_instance_results = []
    table3_rows = []

    for N_prob in n_values_list:
        # x grid: n/N for n = N/20, 2N/20, ..., 19N/20
        # N must be divisible by 20 for integer n values
        n_grid_values = [int(k * N_prob / 20) for k in range(1, 20)]
        x_grid = np.array([n / N_prob for n in n_grid_values])

        if verbose:
            print(f"\nN={N_prob}, n_grid={n_grid_values[:3]}...{n_grid_values[-3:]}")

        mse_list, mae_list, r2_list = [], [], []

        for regime in REGIMES:
            for var_level, var_label in zip(VARIANCE_LEVELS, VARIANCE_LABELS):
                instances = generate_instances(
                    N=N_prob,
                    n_instances=n_instances,
                    regime=regime,
                    var_level=var_level,
                    var_label=var_label,
                    base_seed=BASE_SEED + N_prob * 100,
                )

                for inst_idx, inst in enumerate(instances):
                    f_lower, f_upper, y_ratio = compute_bound_curve_for_instance(
                        inst, n_grid_values, solver
                    )

                    # Fit sigmoid
                    Q, B, v, diag = fit_sigmoid(x_grid, y_ratio)

                    mse_list.append(diag["mse"])
                    mae_list.append(diag["mae"])
                    r2_list.append(diag["r2"])

                    all_instance_results.append({
                        "N": N_prob,
                        "regime": regime,
                        "var_level": var_level,
                        "var_label": var_label,
                        "instance_id": inst_idx,
                        "Q": Q,
                        "B": B,
                        "v": v,
                        "mse": diag["mse"],
                        "mae": diag["mae"],
                        "r2": diag["r2"],
                        "f_lower_max": float(np.max(f_lower)),
                        "f_upper_min": float(np.min(f_upper)),
                        "y_min": float(np.min(y_ratio)),
                        "y_max": float(np.max(y_ratio)),
                    })

        # Table 3 row for this N
        table3_rows.append({
            "N": N_prob,
            "mean_mse": float(np.mean(mse_list)),
            "median_mae": float(np.median(mae_list)),
            "median_r2": float(np.median(r2_list)),
            "n_instances_total": len(mse_list),
        })

        if verbose:
            print(f"  Mean MSE: {np.mean(mse_list):.3e}")
            print(f"  Median MAE: {np.median(mae_list):.3e}")
            print(f"  Median R^2: {np.median(r2_list):.6f}")

    df_instances = pd.DataFrame(all_instance_results)
    df_table3 = pd.DataFrame(table3_rows)

    # Save results
    df_instances.to_csv(os.path.join(RESULTS_DIR, "exp3_instances.csv"), index=False)
    df_table3.to_csv(os.path.join(RESULTS_DIR, "exp3_table3.csv"), index=False)

    # Create plots
    _plot_exp3(df_instances, df_table3, n_values_list)

    return df_instances, df_table3


def _plot_exp3(
    df_instances: pd.DataFrame,
    df_table3: pd.DataFrame,
    n_values_list: List[int],
) -> None:
    """Create Experiment 3 visualizations."""
    # Figure 1: Goodness-of-fit metrics by N
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(df_table3["N"], df_table3["mean_mse"], "o-", color="steelblue")
    axes[0].set_xlabel("Problem Size N")
    axes[0].set_ylabel("Mean MSE (log y)")
    axes[0].set_title("Sigmoid Fit: Mean MSE by N")
    axes[0].set_yscale("log")

    axes[1].plot(df_table3["N"], df_table3["median_mae"], "o-", color="darkorange")
    axes[1].set_xlabel("Problem Size N")
    axes[1].set_ylabel("Median MAE (log y)")
    axes[1].set_title("Sigmoid Fit: Median MAE by N")
    axes[1].set_yscale("log")

    axes[2].plot(df_table3["N"], df_table3["median_r2"], "o-", color="green")
    axes[2].set_xlabel("Problem Size N")
    axes[2].set_ylabel("Median R^2 (log y)")
    axes[2].set_title("Sigmoid Fit: Median R^2 by N")
    axes[2].set_ylim([0.9, 1.01])

    plt.suptitle("Experiment 3: Sigmoid Scaling Law Goodness-of-Fit", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_fit_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 2: Example y-curves and sigmoid fits for one N
    if len(n_values_list) > 0:
        N_example = n_values_list[min(2, len(n_values_list) - 1)]
        df_ex = df_instances[df_instances["N"] == N_example].head(6)

        if len(df_ex) > 0:
            fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
            x_plot = np.linspace(0.05, 0.95, 100)

            for ax, (_, row) in zip(axes2.flat, df_ex.iterrows()):
                y_hat = sigmoid_model(x_plot, row["Q"], row["B"], row["v"])
                ax.plot(x_plot, y_hat, "b-", label="Sigmoid fit")
                ax.set_xlabel("x = n/N")
                ax.set_ylabel("y = f_lower/f_upper")
                ax.set_title(f"N={N_example}, {row['regime']}/{row['var_label']}\nR²={row['r2']:.4f}")
                ax.legend(fontsize=8)
                ax.set_ylim([0, 1.05])

            plt.suptitle(f"Experiment 3: Example Sigmoid Fits (N={N_example})", fontsize=13)
            plt.tight_layout()
            plt.savefig(os.path.join(RESULTS_DIR, "exp3_example_curves.png"), dpi=150, bbox_inches="tight")
            plt.close()

    # Figure 3: Distribution of sigmoid parameters
    fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5))
    for ax, param, label in zip(axes3, ["Q", "B", "v"], ["Q", "B", "v"]):
        for N_val in n_values_list[:3]:
            df_n = df_instances[df_instances["N"] == N_val][param]
            ax.hist(df_n, bins=20, alpha=0.5, label=f"N={N_val}", density=True)
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(f"Distribution of {label}")
        ax.legend()

    plt.suptitle("Experiment 3: Sigmoid Parameter Distributions", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_param_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    t0 = time.time()
    df_inst, df_table3 = run_experiment_3(
        n_instances=N_INSTANCES,
        n_values_list=N_VALUES,
        verbose=True,
    )
    elapsed = time.time() - t0
    print(f"\nExperiment 3 completed in {elapsed:.1f}s")
    print("\nTable 3 Summary:")
    print(df_table3.to_string(index=False))
