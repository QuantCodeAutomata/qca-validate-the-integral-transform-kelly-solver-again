"""Experiment 2: Compare greedy and stepwise lower-bound constructions.

Reproduces Claim B and Table 2 from the paper.

Methodology:
  - Generate 12,000 instances: 4 regimes x 3 variance levels x 1000 instances, N=10
  - For each instance and n in {2,4,6,8}:
    * Compute stepwise optimal lower bound (recursive best-subset expansion)
    * Compute greedy lower bound (rank by U_i*, take top n)
  - Relative difference: |f_step - f_greedy| / max(|f_step|, 1e-15)
  - Report 90th percentile of relative difference across 1000 instances per bucket

Internal validity checks:
  - greedy <= stepwise (up to numerical tolerance)
  - Both lower bounds nondecreasing in n
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List

from kelly_solver.data_gen import (
    generate_instances, REGIMES, VARIANCE_LEVELS, VARIANCE_LABELS
)
from kelly_solver.kelly_integral import KellyIntegralSolver
from kelly_solver.bounds import greedy_lower_bound, stepwise_lower_bound

# Experiment configuration
N = 10
N_INSTANCES = 50  # Reduced from 1000 for feasibility; paper uses 1000
N_VALUES = [2, 4, 6, 8]
BASE_SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def run_experiment_2(n_instances: int = N_INSTANCES, verbose: bool = True) -> pd.DataFrame:
    """Run Experiment 2: greedy vs stepwise lower-bound comparison.

    Parameters
    ----------
    n_instances : int
        Number of instances per regime/variance combination.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    pd.DataFrame
        Results table with 90th percentile relative differences.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    solver = KellyIntegralSolver()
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

            # Per-instance results for each n
            instance_metrics: Dict[int, List[float]] = {n: [] for n in N_VALUES}
            monotone_violations = 0

            for inst_idx, inst in enumerate(instances):
                prev_greedy = -np.inf
                prev_step = -np.inf

                for n in N_VALUES:
                    # Greedy lower bound
                    f_greedy, _, _ = greedy_lower_bound(inst, n, solver)

                    # Stepwise lower bound
                    f_step, _, _ = stepwise_lower_bound(inst, n, solver)

                    # Relative difference
                    rel_diff = abs(f_step - f_greedy) / max(abs(f_step), 1e-15)
                    instance_metrics[n].append(rel_diff)

                    # Validity check: greedy <= stepwise (up to tolerance)
                    if f_greedy > f_step + 1e-8:
                        monotone_violations += 1

                    # Monotonicity check
                    if f_greedy < prev_greedy - 1e-8:
                        monotone_violations += 1
                    if f_step < prev_step - 1e-8:
                        monotone_violations += 1

                    prev_greedy = f_greedy
                    prev_step = f_step

            if verbose and monotone_violations > 0:
                print(f"  Warning: {monotone_violations} monotonicity/ordering violations")

            # Aggregate: 90th percentile of relative difference
            for n in N_VALUES:
                p90 = float(np.percentile(instance_metrics[n], 90))
                if verbose:
                    print(f"  n={n}: 90th pct rel diff = {p90:.3e}")
                all_results.append({
                    "regime": regime,
                    "var_level": var_level,
                    "var_label": var_label,
                    "n": n,
                    "p90_rel_diff": p90,
                    "mean_rel_diff": float(np.mean(instance_metrics[n])),
                    "max_rel_diff": float(np.max(instance_metrics[n])),
                    "n_instances": n_instances,
                })

    df_results = pd.DataFrame(all_results)

    # Save results
    df_results.to_csv(os.path.join(RESULTS_DIR, "exp2_table2.csv"), index=False)

    # Create Table 2 visualization
    _plot_table2(df_results)

    return df_results


def _plot_table2(df: pd.DataFrame) -> None:
    """Create Table 2 visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, n_val in zip(axes.flat, N_VALUES):
        df_n = df[df["n"] == n_val]
        pivot = df_n.pivot_table(
            values="p90_rel_diff", index="regime", columns="var_label", aggfunc="first"
        )
        col_order = [c for c in ["low", "medium", "high"] if c in pivot.columns]
        pivot = pivot[col_order]

        im = ax.imshow(pivot.values, aspect="auto", cmap="Blues")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_yticks(range(len(pivot.index)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"n={n_val}: 90th Pct Relative Difference", fontsize=11)
        ax.set_xlabel("Variance Level")
        ax.set_ylabel("Regime")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                ax.text(j, i, f"{val:.2e}", ha="center", va="center", fontsize=8)

        plt.colorbar(im, ax=ax)

    plt.suptitle("Experiment 2: Table 2 — Greedy vs Stepwise Lower Bound (90th Pct Rel Diff)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_table2.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Also plot by n
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    for regime in df["regime"].unique():
        df_r = df[df["regime"] == regime]
        for var_label in ["low", "medium", "high"]:
            df_rv = df_r[df_r["var_label"] == var_label]
            if len(df_rv) > 0:
                ax2.plot(
                    df_rv["n"], df_rv["p90_rel_diff"],
                    marker="o", label=f"{regime}/{var_label}", alpha=0.7
                )
    ax2.set_xlabel("Subproblem Size n")
    ax2.set_ylabel("90th Pct Relative Difference")
    ax2.set_title("Greedy vs Stepwise Lower Bound: 90th Pct Rel Diff by n")
    ax2.set_yscale("log")
    ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_by_n.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    t0 = time.time()
    results = run_experiment_2(n_instances=N_INSTANCES, verbose=True)
    elapsed = time.time() - t0
    print(f"\nExperiment 2 completed in {elapsed:.1f}s")
    print("\nTable 2 Summary (90th pct relative difference):")
    pivot = results.pivot_table(
        values="p90_rel_diff", index=["regime", "var_label"], columns="n", aggfunc="first"
    )
    print(pivot.to_string())
