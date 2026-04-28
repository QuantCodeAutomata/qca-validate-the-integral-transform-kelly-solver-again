"""Experiment 4: Predict sigmoid scaling-law parameters from instance features.

Reproduces Claim D, Tables 4 and 5 from the paper.

Methodology:
  - Generate 120,000 instances (reduced for feasibility)
  - For each instance: compute y-curve, fit sigmoid (Q, B, v), extract 14 features
  - Fit regularized linear model (Ridge) predicting transformed sigmoid parameters
  - Evaluate out-of-sample accuracy on 5 random train/validation/test splits (60/25/15)
  - Report by regime/variance (Table 4) and by N (Table 5)

Feature set (14 features): see kelly_solver/features.py
Targets: log(Q), inv_softplus(v), inv_softplus(B)
Metrics: mean MSE, median MAE, median R^2 on log y (reconstructed curves)

Split rule: stratified within each (regime x variance x N) bucket to ensure
all categories are represented in train/validation/test.
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from kelly_solver.data_gen import (
    generate_instances, REGIMES, VARIANCE_LEVELS, VARIANCE_LABELS
)
from kelly_solver.kelly_integral import KellyIntegralSolver
from kelly_solver.bounds import greedy_lower_bound, upper_bound
from kelly_solver.sigmoid_fit import fit_sigmoid, sigmoid_model, compute_fit_metrics
from kelly_solver.features import extract_features
from kelly_solver.utils import softplus, inv_softplus

# Experiment configuration
N_VALUES = [20, 40, 60, 80, 100]  # Reduced from {20,...,200}
N_INSTANCES = 15  # Reduced from 1000 for feasibility
N_SPLITS = 5
TRAIN_FRAC = 0.60
VAL_FRAC = 0.25
TEST_FRAC = 0.15
L2_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]
BASE_SEED = 42
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def build_dataset(
    n_instances: int,
    n_values_list: List[int],
    verbose: bool = True,
) -> pd.DataFrame:
    """Build the full supervised learning dataset.

    For each instance: compute y-curve, fit sigmoid, extract features.

    Parameters
    ----------
    n_instances : int
        Instances per combination.
    n_values_list : List[int]
        Problem sizes N.
    verbose : bool
        Print progress.

    Returns
    -------
    pd.DataFrame
        Dataset with features, sigmoid parameters, and metadata.
    """
    solver = KellyIntegralSolver()
    rows = []

    for N_prob in n_values_list:
        n_grid_values = [int(k * N_prob / 20) for k in range(1, 20)]
        x_grid = np.array([n / N_prob for n in n_grid_values])

        if verbose:
            print(f"  Building dataset for N={N_prob}...")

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
                    # Compute y-curve
                    f_lower = np.zeros(len(n_grid_values))
                    f_upper = np.zeros(len(n_grid_values))
                    for idx, n in enumerate(n_grid_values):
                        lb, _, _ = greedy_lower_bound(inst, n, solver)
                        ub = upper_bound(inst, n, solver)
                        f_lower[idx] = lb
                        f_upper[idx] = max(ub, 1e-15)
                    y_ratio = np.clip(f_lower / f_upper, 1e-9, 1.0 - 1e-9)

                    # Fit sigmoid
                    Q, B, v, diag = fit_sigmoid(x_grid, y_ratio)

                    # Extract features
                    features = extract_features(inst)

                    # Transformed targets
                    target_logQ = np.log(max(Q, 1e-15))
                    target_vpar = inv_softplus(max(v, 1e-6))
                    target_Bpar = inv_softplus(max(B, 1e-6))

                    row = {
                        "N": N_prob,
                        "regime": regime,
                        "var_level": var_level,
                        "var_label": var_label,
                        "instance_id": inst_idx,
                        "Q": Q, "B": B, "v": v,
                        "target_logQ": target_logQ,
                        "target_vpar": target_vpar,
                        "target_Bpar": target_Bpar,
                        "fit_mse": diag["mse"],
                        "fit_r2": diag["r2"],
                    }
                    # Add features
                    from kelly_solver.features import FEATURE_NAMES
                    for fname, fval in zip(FEATURE_NAMES, features):
                        row[f"feat_{fname}"] = fval
                    # Store y-curve
                    for xi, yi in zip(x_grid, y_ratio):
                        row[f"y_{xi:.4f}"] = yi

                    rows.append(row)

    return pd.DataFrame(rows)


def evaluate_predictions(
    df_test: pd.DataFrame,
    y_pred_logQ: np.ndarray,
    y_pred_vpar: np.ndarray,
    y_pred_Bpar: np.ndarray,
    x_grid: np.ndarray,
    y_cols: List[str],
) -> Dict[str, float]:
    """Evaluate prediction accuracy on test set.

    Parameters
    ----------
    df_test : pd.DataFrame
        Test set with true y-curve values.
    y_pred_logQ, y_pred_vpar, y_pred_Bpar : np.ndarray
        Predicted transformed parameters.
    x_grid : np.ndarray
        x values for y-curve.
    y_cols : List[str]
        Column names for y-curve values.

    Returns
    -------
    Dict[str, float]
        Aggregated metrics.
    """
    mse_list, mae_list, r2_list = [], [], []

    for i in range(len(df_test)):
        Q_hat = np.exp(y_pred_logQ[i])
        v_hat = softplus(y_pred_vpar[i])
        B_hat = softplus(y_pred_Bpar[i])

        y_true = df_test.iloc[i][y_cols].values.astype(float)
        y_pred = sigmoid_model(x_grid, Q_hat, B_hat, v_hat)

        metrics = compute_fit_metrics(y_true, y_pred)
        mse_list.append(metrics["mse"])
        mae_list.append(metrics["mae"])
        r2_list.append(metrics["r2"])

    return {
        "mean_mse": float(np.mean(mse_list)),
        "median_mae": float(np.median(mae_list)),
        "median_r2": float(np.median(r2_list)),
    }


def run_experiment_4(
    n_instances: int = N_INSTANCES,
    n_values_list: List[int] = N_VALUES,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Experiment 4: linear prediction of sigmoid parameters.

    Parameters
    ----------
    n_instances : int
        Instances per combination.
    n_values_list : List[int]
        Problem sizes N.
    verbose : bool
        Print progress.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (overall_results, table4_by_regime, table5_by_N).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if verbose:
        print("Building dataset...")
    df = build_dataset(n_instances, n_values_list, verbose)
    df.to_csv(os.path.join(RESULTS_DIR, "exp4_dataset.csv"), index=False)

    if verbose:
        print(f"Dataset size: {len(df)} instances")

    from kelly_solver.features import FEATURE_NAMES
    feat_cols = [f"feat_{f}" for f in FEATURE_NAMES]
    target_cols = ["target_logQ", "target_vpar", "target_Bpar"]

    # Determine x_grid from column names
    y_cols = [c for c in df.columns if c.startswith("y_")]
    x_grid = np.array([float(c[2:]) for c in y_cols])

    all_split_results = []
    table4_data = []
    table5_data = []

    for split_seed in range(N_SPLITS):
        if verbose:
            print(f"\nSplit {split_seed + 1}/{N_SPLITS}...")

        # Stratified split within each (regime x variance x N) bucket
        train_idx, val_idx, test_idx = [], [], []
        rng_split = np.random.default_rng(BASE_SEED + split_seed * 7919)

        for N_prob in n_values_list:
            for regime in REGIMES:
                for var_level in VARIANCE_LEVELS:
                    mask = (
                        (df["N"] == N_prob) &
                        (df["regime"] == regime) &
                        (df["var_level"] == var_level)
                    )
                    idx = df[mask].index.tolist()
                    n_total = len(idx)
                    if n_total < 3:
                        # Too few instances: put all in train
                        train_idx.extend(idx)
                        continue
                    n_train = max(1, int(n_total * TRAIN_FRAC))
                    n_val = max(1, int(n_total * VAL_FRAC))
                    n_test = n_total - n_train - n_val
                    if n_test < 1:
                        # Adjust: reduce val by 1 to ensure at least 1 test
                        n_val = max(1, n_val - 1)
                        n_test = n_total - n_train - n_val
                    if n_test < 1:
                        train_idx.extend(idx)
                        continue

                    perm = rng_split.permutation(idx)
                    train_idx.extend(perm[:n_train].tolist())
                    val_idx.extend(perm[n_train:n_train + n_val].tolist())
                    test_idx.extend(perm[n_train + n_val:].tolist())

        df_train = df.loc[train_idx]
        df_val = df.loc[val_idx] if val_idx else df.iloc[:0]
        df_test = df.loc[test_idx] if test_idx else df.iloc[:0]

        if len(df_test) == 0:
            if verbose:
                print("  Warning: empty test set, skipping split")
            continue

        X_train = df_train[feat_cols].values
        X_test = df_test[feat_cols].values

        # Standardize features using training set
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Select L2 penalty using validation performance (or use default if no val)
        best_alpha = L2_GRID[len(L2_GRID) // 2]  # default: middle of grid
        best_val_mse = np.inf

        if len(df_val) > 0:
            X_val = df_val[feat_cols].values
            X_val_s = scaler.transform(X_val)

            for alpha in L2_GRID:
                models = []
                for target in target_cols:
                    y_t = df_train[target].values
                    model = Ridge(alpha=alpha, fit_intercept=True)
                    model.fit(X_train_s, y_t)
                    models.append(model)

                # Predict on validation
                val_preds = [m.predict(X_val_s) for m in models]
                val_metrics = evaluate_predictions(
                    df_val, val_preds[0], val_preds[1], val_preds[2], x_grid, y_cols
                )
                if val_metrics["mean_mse"] < best_val_mse:
                    best_val_mse = val_metrics["mean_mse"]
                    best_alpha = alpha

        if verbose:
            print(f"  Best alpha: {best_alpha}")

        # Retrain on train+val with best alpha
        train_val_idx = train_idx + val_idx
        df_trainval = df.loc[train_val_idx]
        X_trainval = df_trainval[feat_cols].values
        scaler_final = StandardScaler()
        X_trainval_s = scaler_final.fit_transform(X_trainval)
        X_test_s_final = scaler_final.transform(X_test)

        final_models = []
        for target in target_cols:
            y_t = df_trainval[target].values
            model = Ridge(alpha=best_alpha, fit_intercept=True)
            model.fit(X_trainval_s, y_t)
            final_models.append(model)

        # Predict on test
        test_preds = [m.predict(X_test_s_final) for m in final_models]
        test_metrics = evaluate_predictions(
            df_test, test_preds[0], test_preds[1], test_preds[2], x_grid, y_cols
        )

        if verbose:
            print(f"  Test mean MSE: {test_metrics['mean_mse']:.3e}")
            print(f"  Test median MAE: {test_metrics['median_mae']:.3e}")
            print(f"  Test median R^2: {test_metrics['median_r2']:.4f}")

        all_split_results.append({
            "split_seed": split_seed,
            "best_alpha": best_alpha,
            **test_metrics,
        })

        # Table 4: by regime/variance
        for regime in REGIMES:
            for var_level, var_label in zip(VARIANCE_LEVELS, VARIANCE_LABELS):
                mask = (df_test["regime"] == regime) & (df_test["var_level"] == var_level)
                df_sub = df_test[mask]
                if len(df_sub) == 0:
                    continue
                sub_idx = df_sub.index.tolist()
                sub_pos = [list(df_test.index).index(i) for i in sub_idx if i in df_test.index]
                if len(sub_pos) == 0:
                    continue
                sub_preds = [p[sub_pos] for p in test_preds]
                sub_metrics = evaluate_predictions(
                    df_sub, sub_preds[0], sub_preds[1], sub_preds[2], x_grid, y_cols
                )
                table4_data.append({
                    "split_seed": split_seed,
                    "regime": regime,
                    "var_level": var_level,
                    "var_label": var_label,
                    **sub_metrics,
                })

        # Table 5: by N
        for N_prob in n_values_list:
            mask = df_test["N"] == N_prob
            df_sub = df_test[mask]
            if len(df_sub) == 0:
                continue
            sub_idx = df_sub.index.tolist()
            sub_pos = [list(df_test.index).index(i) for i in sub_idx if i in df_test.index]
            if len(sub_pos) == 0:
                continue
            sub_preds = [p[sub_pos] for p in test_preds]
            sub_metrics = evaluate_predictions(
                df_sub, sub_preds[0], sub_preds[1], sub_preds[2], x_grid, y_cols
            )
            table5_data.append({
                "split_seed": split_seed,
                "N": N_prob,
                **sub_metrics,
            })

    df_overall = pd.DataFrame(all_split_results)
    df_table4 = pd.DataFrame(table4_data).groupby(["regime", "var_label"]).agg(
        mean_mse=("mean_mse", "mean"),
        median_mae=("median_mae", "median"),
        median_r2=("median_r2", "median"),
    ).reset_index()
    df_table5 = pd.DataFrame(table5_data).groupby("N").agg(
        mean_mse=("mean_mse", "mean"),
        median_mae=("median_mae", "median"),
        median_r2=("median_r2", "median"),
    ).reset_index()

    # Save results
    df_overall.to_csv(os.path.join(RESULTS_DIR, "exp4_overall.csv"), index=False)
    df_table4.to_csv(os.path.join(RESULTS_DIR, "exp4_table4.csv"), index=False)
    df_table5.to_csv(os.path.join(RESULTS_DIR, "exp4_table5.csv"), index=False)

    # Create plots
    _plot_exp4(df_overall, df_table4, df_table5)

    return df_overall, df_table4, df_table5


def _plot_exp4(
    df_overall: pd.DataFrame,
    df_table4: pd.DataFrame,
    df_table5: pd.DataFrame,
) -> None:
    """Create Experiment 4 visualizations."""
    # Figure 1: Overall test metrics across splits
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = ["mean_mse", "median_mae", "median_r2"]
    labels = ["Mean MSE", "Median MAE", "Median R^2"]

    for ax, metric, label in zip(axes, metrics, labels):
        ax.bar(range(len(df_overall)), df_overall[metric], color="steelblue", alpha=0.7)
        ax.axhline(df_overall[metric].mean(), color="red", linestyle="--", label=f"Mean={df_overall[metric].mean():.3e}")
        ax.set_xlabel("Split")
        ax.set_ylabel(label)
        ax.set_title(f"Test {label} by Split")
        ax.legend()

    plt.suptitle("Experiment 4: Overall Test Performance Across Splits", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_overall.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 2: Table 5 - metrics by N
    if len(df_table5) > 0:
        fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
        for ax, metric, label in zip(axes2, metrics, labels):
            ax.plot(df_table5["N"], df_table5[metric], "o-", color="darkorange")
            ax.set_xlabel("Problem Size N")
            ax.set_ylabel(label)
            ax.set_title(f"Test {label} by N")
            if metric != "median_r2":
                ax.set_yscale("log")

        plt.suptitle("Experiment 4: Table 5 — Test Performance by N", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "exp4_table5.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Figure 3: Table 4 - metrics by regime/variance
    if len(df_table4) > 0:
        fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5))
        for ax, metric, label in zip(axes3, metrics, labels):
            pivot = df_table4.pivot_table(
                values=metric, index="regime", columns="var_label", aggfunc="first"
            )
            col_order = [c for c in ["low", "medium", "high"] if c in pivot.columns]
            pivot = pivot[col_order]
            im = ax.imshow(pivot.values, aspect="auto", cmap="YlGn")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_yticks(range(len(pivot.index)))
            ax.set_xticklabels(pivot.columns)
            ax.set_yticklabels(pivot.index)
            ax.set_title(f"Test {label} by Regime/Variance")
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    val = pivot.values[i, j]
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)
            plt.colorbar(im, ax=ax)

        plt.suptitle("Experiment 4: Table 4 — Test Performance by Regime/Variance", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "exp4_table4.png"), dpi=150, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    t0 = time.time()
    df_overall, df_table4, df_table5 = run_experiment_4(
        n_instances=N_INSTANCES,
        n_values_list=N_VALUES,
        verbose=True,
    )
    elapsed = time.time() - t0
    print(f"\nExperiment 4 completed in {elapsed:.1f}s")
    print("\nOverall test performance:")
    print(df_overall[["split_seed", "mean_mse", "median_mae", "median_r2"]].to_string(index=False))
    print("\nTable 4 (by regime/variance):")
    print(df_table4.to_string(index=False))
    print("\nTable 5 (by N):")
    print(df_table5.to_string(index=False))
