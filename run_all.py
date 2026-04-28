"""Master runner for all Kelly solver experiments.

Runs all 4 experiments and saves results to results/RESULTS.md.

Usage:
    python run_all.py [--fast]

Options:
    --fast    Use minimal instance counts for quick validation
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(__file__))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def run_all_experiments(fast: bool = False) -> None:
    """Run all experiments and save results.

    Parameters
    ----------
    fast : bool
        If True, use minimal instance counts for quick validation.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Configuration
    if fast:
        exp1_instances = 10
        exp2_instances = 5
        exp3_instances = 2
        exp3_N_values = [20]
        exp4_instances = 3
        exp4_N_values = [20]
    else:
        exp1_instances = 100
        exp2_instances = 50
        exp3_instances = 20
        exp3_N_values = [20, 40, 60, 80, 100]
        exp4_instances = 15
        exp4_N_values = [20, 40, 60, 80, 100]

    results_summary = {}
    total_start = time.time()

    # =========================================================================
    # Experiment 1: Integral-transform vs exhaustive solver validation
    # =========================================================================
    print("=" * 70)
    print("EXPERIMENT 1: Integral-Transform vs Exhaustive Solver Validation")
    print("=" * 70)
    t0 = time.time()

    from experiments.exp1_solver_validation import run_experiment_1
    df_exp1 = run_experiment_1(n_instances=exp1_instances, verbose=True)
    exp1_time = time.time() - t0

    results_summary["exp1"] = {
        "df": df_exp1,
        "time": exp1_time,
        "mean_rel_obj_diff": df_exp1["max_rel_obj_diff"].mean(),
        "mean_leverage_diff": df_exp1["max_leverage_diff"].mean(),
        "mean_cosine_diff": df_exp1["max_cosine_diff"].mean(),
        "mean_exh_eval_discr": df_exp1["max_exh_eval_discrepancy"].mean(),
    }
    print(f"Experiment 1 completed in {exp1_time:.1f}s")

    # =========================================================================
    # Experiment 2: Greedy vs stepwise lower-bound comparison
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Greedy vs Stepwise Lower-Bound Comparison")
    print("=" * 70)
    t0 = time.time()

    from experiments.exp2_bound_comparison import run_experiment_2
    df_exp2 = run_experiment_2(n_instances=exp2_instances, verbose=True)
    exp2_time = time.time() - t0

    results_summary["exp2"] = {
        "df": df_exp2,
        "time": exp2_time,
        "mean_p90_rel_diff": df_exp2["p90_rel_diff"].mean(),
        "max_p90_rel_diff": df_exp2["p90_rel_diff"].max(),
    }
    print(f"Experiment 2 completed in {exp2_time:.1f}s")

    # =========================================================================
    # Experiment 3: Sigmoid scaling law
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Sigmoid Scaling Law for Bound Curves")
    print("=" * 70)
    t0 = time.time()

    from experiments.exp3_sigmoid_scaling import run_experiment_3
    df_exp3_inst, df_exp3_table3 = run_experiment_3(
        n_instances=exp3_instances,
        n_values_list=exp3_N_values,
        verbose=True,
    )
    exp3_time = time.time() - t0

    results_summary["exp3"] = {
        "df_table3": df_exp3_table3,
        "time": exp3_time,
        "mean_mse": df_exp3_table3["mean_mse"].mean(),
        "median_mae": df_exp3_table3["median_mae"].median(),
        "median_r2": df_exp3_table3["median_r2"].median(),
    }
    print(f"Experiment 3 completed in {exp3_time:.1f}s")

    # =========================================================================
    # Experiment 4: Linear prediction of sigmoid parameters
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Linear Prediction of Sigmoid Parameters")
    print("=" * 70)
    t0 = time.time()

    from experiments.exp4_linear_prediction import run_experiment_4
    df_exp4_overall, df_exp4_table4, df_exp4_table5 = run_experiment_4(
        n_instances=exp4_instances,
        n_values_list=exp4_N_values,
        verbose=True,
    )
    exp4_time = time.time() - t0

    results_summary["exp4"] = {
        "df_overall": df_exp4_overall,
        "df_table4": df_exp4_table4,
        "df_table5": df_exp4_table5,
        "time": exp4_time,
        "mean_mse": df_exp4_overall["mean_mse"].mean(),
        "median_mae": df_exp4_overall["median_mae"].median(),
        "median_r2": df_exp4_overall["median_r2"].median(),
    }
    print(f"Experiment 4 completed in {exp4_time:.1f}s")

    total_time = time.time() - total_start
    print(f"\nAll experiments completed in {total_time:.1f}s")

    # =========================================================================
    # Save RESULTS.md
    # =========================================================================
    _save_results_md(results_summary, total_time, fast)
    print(f"\nResults saved to {RESULTS_DIR}/RESULTS.md")


def _save_results_md(results: dict, total_time: float, fast: bool) -> None:
    """Save experiment results to RESULTS.md."""
    lines = []
    lines.append("# Experiment Results: Kelly Solver Validation\n")
    lines.append(f"**Run mode**: {'fast (reduced instances)' if fast else 'full'}\n")
    lines.append(f"**Total runtime**: {total_time:.1f}s\n")
    lines.append(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append("\n---\n")

    # Experiment 1
    lines.append("## Experiment 1: Integral-Transform vs Exhaustive Solver Validation\n")
    lines.append("**Claim A**: The integral-transform solver matches exhaustive enumeration to near machine precision.\n\n")
    lines.append(f"**Runtime**: {results['exp1']['time']:.1f}s\n\n")
    lines.append("### Table 1: Maximum Discrepancies (Integral vs Exhaustive)\n\n")
    df1 = results["exp1"]["df"]
    lines.append(df1[["regime", "var_label", "max_rel_obj_diff", "max_leverage_diff",
                        "max_cosine_diff", "max_exh_eval_discrepancy"]].to_markdown(index=False))
    lines.append("\n\n")
    lines.append(f"**Mean max relative objective difference**: {results['exp1']['mean_rel_obj_diff']:.3e}\n")
    lines.append(f"**Mean max leverage difference**: {results['exp1']['mean_leverage_diff']:.3e}\n")
    lines.append(f"**Mean max cosine difference**: {results['exp1']['mean_cosine_diff']:.3e}\n")
    lines.append(f"**Mean max exhaustive eval discrepancy**: {results['exp1']['mean_exh_eval_discr']:.3e}\n")
    lines.append("\n**Expected (paper)**: rel obj diff ~4.45e-8 to 3.92e-7, leverage diff ~1.03e-4 to 2.39e-4\n")
    lines.append("\n---\n")

    # Experiment 2
    lines.append("## Experiment 2: Greedy vs Stepwise Lower-Bound Comparison\n")
    lines.append("**Claim B**: Greedy lower bounds are empirically indistinguishable from stepwise optimal.\n\n")
    lines.append(f"**Runtime**: {results['exp2']['time']:.1f}s\n\n")
    lines.append("### Table 2: 90th Percentile Relative Difference (Greedy vs Stepwise)\n\n")
    df2 = results["exp2"]["df"]
    pivot2 = df2.pivot_table(
        values="p90_rel_diff", index=["regime", "var_label"], columns="n", aggfunc="first"
    )
    lines.append(pivot2.to_markdown())
    lines.append("\n\n")
    lines.append(f"**Mean 90th pct relative difference**: {results['exp2']['mean_p90_rel_diff']:.3e}\n")
    lines.append(f"**Max 90th pct relative difference**: {results['exp2']['max_p90_rel_diff']:.3e}\n")
    lines.append("\n**Expected (paper)**: ~1e-15 to 1e-13 (near machine precision)\n")
    lines.append("\n---\n")

    # Experiment 3
    lines.append("## Experiment 3: Sigmoid Scaling Law for Bound Curves\n")
    lines.append("**Claim C**: The bound-shortfall ratio y(x) follows a sigmoidal law in Logit(x).\n\n")
    lines.append(f"**Runtime**: {results['exp3']['time']:.1f}s\n\n")
    lines.append("### Table 3: Sigmoid Fit Goodness-of-Fit by N\n\n")
    df3 = results["exp3"]["df_table3"]
    lines.append(df3.to_markdown(index=False))
    lines.append("\n\n")
    lines.append(f"**Overall mean MSE**: {results['exp3']['mean_mse']:.3e}\n")
    lines.append(f"**Overall median MAE**: {results['exp3']['median_mae']:.3e}\n")
    lines.append(f"**Overall median R^2**: {results['exp3']['median_r2']:.6f}\n")
    lines.append("\n**Expected (paper)**: mean MSE ~4.53e-4, median MAE ~3.95e-3, median R^2 ~0.99988\n")
    lines.append("\n---\n")

    # Experiment 4
    lines.append("## Experiment 4: Linear Prediction of Sigmoid Parameters\n")
    lines.append("**Claim D**: 14-feature linear model achieves strong out-of-sample sigmoid prediction.\n\n")
    lines.append(f"**Runtime**: {results['exp4']['time']:.1f}s\n\n")
    lines.append("### Overall Test Performance (5 splits)\n\n")
    df4_overall = results["exp4"]["df_overall"]
    lines.append(df4_overall[["split_seed", "best_alpha", "mean_mse", "median_mae", "median_r2"]].to_markdown(index=False))
    lines.append("\n\n")
    lines.append(f"**Mean test MSE**: {results['exp4']['mean_mse']:.3e}\n")
    lines.append(f"**Median test MAE**: {results['exp4']['median_mae']:.3e}\n")
    lines.append(f"**Median test R^2**: {results['exp4']['median_r2']:.4f}\n")
    lines.append("\n**Expected (paper)**: mean MSE ~3.23e-3, median MAE ~1.34e-2, median R^2 ~0.979\n\n")

    if len(results["exp4"]["df_table4"]) > 0:
        lines.append("### Table 4: Test Performance by Regime/Variance\n\n")
        lines.append(results["exp4"]["df_table4"].to_markdown(index=False))
        lines.append("\n\n")

    if len(results["exp4"]["df_table5"]) > 0:
        lines.append("### Table 5: Test Performance by N\n\n")
        lines.append(results["exp4"]["df_table5"].to_markdown(index=False))
        lines.append("\n\n")

    lines.append("---\n")
    lines.append("## Implementation Notes\n\n")
    lines.append("- **Generalized Normal**: scipy.stats.gennorm(beta, loc=0, scale=s)\n")
    lines.append("- **Scale calibration**: s = sqrt(target_var * Gamma(1/beta) / Gamma(3/beta))\n")
    lines.append("- **Beta regime**: mode=q, logit-space variance matched numerically\n")
    lines.append("- **Tie handling**: rejection sampling (redraw if p_raw == q)\n")
    lines.append("- **Quadrature**: double-exponential, h=0.1, M=40 (u in [-4, 4])\n")
    lines.append("- **Damping**: lambda starts at 1e-4, halved on success\n")
    lines.append("- **Stopping**: ||grad|| < 1e-8 or max 200 iterations\n")
    lines.append("- **Cosine difference**: full simplex weights (cash + risky)\n")
    lines.append("- **Features**: 14 cross-sectional moments of bet distribution\n")
    lines.append("- **Split**: stratified within (regime x variance x N) buckets, 60/25/15\n")

    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all Kelly solver experiments")
    parser.add_argument("--fast", action="store_true", help="Use minimal instance counts")
    args = parser.parse_args()
    run_all_experiments(fast=args.fast)
