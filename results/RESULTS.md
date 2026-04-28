# Experiment Results: Kelly Solver Validation

**Run mode**: fast (reduced instances)

**Total runtime**: 198.9s

**Date**: 2026-04-28 10:58:48


---

## Experiment 1: Integral-Transform vs Exhaustive Solver Validation

**Claim A**: The integral-transform solver matches exhaustive enumeration to near machine precision.


**Runtime**: 21.0s


### Table 1: Maximum Discrepancies (Integral vs Exhaustive)


| regime   | var_label   |   max_rel_obj_diff |   max_leverage_diff |   max_cosine_diff |   max_exh_eval_discrepancy |
|:---------|:------------|-------------------:|--------------------:|------------------:|---------------------------:|
| gnd1     | low         |        2.44933e-08 |         1.48756e-05 |       1.87155e-10 |                1.41366e-13 |
| gnd1     | medium      |        3.53622e-10 |         8.28638e-06 |       3.41073e-11 |                3.81861e-13 |
| gnd1     | high        |        4.37552e-10 |         3.88824e-06 |       4.23672e-11 |                1.46887e-12 |
| gnd2     | low         |        9.37793e-09 |         1.22054e-05 |       1.20995e-10 |                1.04392e-13 |
| gnd2     | medium      |        1.08729e-10 |         3.41236e-06 |       2.73851e-11 |                3.13582e-13 |
| gnd2     | high        |        8.7032e-11  |         3.12862e-06 |       1.96722e-11 |                2.27936e-12 |
| gnd6     | low         |        1.31069e-09 |         8.77092e-06 |       8.14391e-11 |                7.24594e-14 |
| gnd6     | medium      |        3.06459e-10 |         3.74714e-06 |       2.19942e-11 |                1.94331e-13 |
| gnd6     | high        |        1.12044e-11 |         2.10576e-06 |       1.69336e-11 |                5.87114e-13 |
| beta     | low         |        2.66778e-10 |         3.00808e-06 |       1.64064e-11 |                4.20985e-12 |
| beta     | medium      |        1.43771e-10 |         3.01848e-06 |       3.40029e-11 |                1.84269e-13 |
| beta     | high        |        8.48469e-11 |         1.49488e-06 |       6.54754e-12 |                6.63827e-12 |



**Mean max relative objective difference**: 3.082e-09

**Mean max leverage difference**: 5.662e-06

**Mean max cosine difference**: 5.075e-11

**Mean max exhaustive eval discrepancy**: 1.381e-12


**Expected (paper)**: rel obj diff ~4.45e-8 to 3.92e-7, leverage diff ~1.03e-4 to 2.39e-4


---

## Experiment 2: Greedy vs Stepwise Lower-Bound Comparison

**Claim B**: Greedy lower bounds are empirically indistinguishable from stepwise optimal.


**Runtime**: 70.7s


### Table 2: 90th Percentile Relative Difference (Greedy vs Stepwise)


|                    |   2 |           4 |           6 |           8 |
|:-------------------|----:|------------:|------------:|------------:|
| ('beta', 'high')   |   0 | 0           | 5.86554e-15 | 1.04167e-15 |
| ('beta', 'low')    |   0 | 0           | 0           | 0           |
| ('beta', 'medium') |   0 | 0           | 0           | 0           |
| ('gnd1', 'high')   |   0 | 0           | 0           | 0           |
| ('gnd1', 'low')    |   0 | 0           | 0           | 0           |
| ('gnd1', 'medium') |   0 | 0           | 0           | 0           |
| ('gnd2', 'high')   |   0 | 0           | 0           | 0           |
| ('gnd2', 'low')    |   0 | 0           | 0           | 0           |
| ('gnd2', 'medium') |   0 | 0           | 0           | 4.63657e-15 |
| ('gnd6', 'high')   |   0 | 2.87183e-15 | 1.41719e-15 | 2.61678e-15 |
| ('gnd6', 'low')    |   0 | 0           | 0           | 0           |
| ('gnd6', 'medium') |   0 | 0           | 0           | 0           |



**Mean 90th pct relative difference**: 3.844e-16

**Max 90th pct relative difference**: 5.866e-15


**Expected (paper)**: ~1e-15 to 1e-13 (near machine precision)


---

## Experiment 3: Sigmoid Scaling Law for Bound Curves

**Claim C**: The bound-shortfall ratio y(x) follows a sigmoidal law in Logit(x).


**Runtime**: 44.0s


### Table 3: Sigmoid Fit Goodness-of-Fit by N


|   N |   mean_mse |   median_mae |   median_r2 |   n_instances_total |
|----:|-----------:|-------------:|------------:|--------------------:|
|  20 | 0.00356071 |     0.043348 |    0.993737 |                  24 |



**Overall mean MSE**: 3.561e-03

**Overall median MAE**: 4.335e-02

**Overall median R^2**: 0.993737


**Expected (paper)**: mean MSE ~4.53e-4, median MAE ~3.95e-3, median R^2 ~0.99988


---

## Experiment 4: Linear Prediction of Sigmoid Parameters

**Claim D**: 14-feature linear model achieves strong out-of-sample sigmoid prediction.


**Runtime**: 63.3s


### Overall Test Performance (5 splits)


|   split_seed |   best_alpha |   mean_mse |   median_mae |   median_r2 |
|-------------:|-------------:|-----------:|-------------:|------------:|
|            0 |       0.0001 |  0.0621618 |    0.0759713 |    0.978365 |
|            1 |      10      |  0.046003  |    0.0814396 |    0.976322 |
|            2 |       0.1    |  0.0135814 |    0.0552994 |    0.986932 |
|            3 |       0.01   |  0.0422451 |    0.0718206 |    0.980831 |
|            4 |      10      |  0.062252  |    0.106884  |    0.955956 |



**Mean test MSE**: 4.525e-02

**Median test MAE**: 7.597e-02

**Median test R^2**: 0.9784


**Expected (paper)**: mean MSE ~3.23e-3, median MAE ~1.34e-2, median R^2 ~0.979


### Table 4: Test Performance by Regime/Variance


| regime   | var_label   |   mean_mse |   median_mae |   median_r2 |
|:---------|:------------|-----------:|-------------:|------------:|
| beta     | high        | 0.0977052  |    0.056341  |    0.981697 |
| beta     | low         | 0.179592   |    0.359915  |    0.745472 |
| beta     | medium      | 0.0451807  |    0.0990306 |    0.973914 |
| gnd1     | high        | 0.0181677  |    0.0640499 |    0.964692 |
| gnd1     | low         | 0.0883464  |    0.24064   |    0.909288 |
| gnd1     | medium      | 0.0252194  |    0.13747   |    0.96854  |
| gnd2     | high        | 0.00413242 |    0.038095  |    0.988786 |
| gnd2     | low         | 0.0429074  |    0.187951  |    0.935675 |
| gnd2     | medium      | 0.00235396 |    0.0300593 |    0.996787 |
| gnd6     | high        | 0.00902946 |    0.083225  |    0.979338 |
| gnd6     | low         | 0.0267263  |    0.101548  |    0.985354 |
| gnd6     | medium      | 0.00362348 |    0.0446967 |    0.995537 |



### Table 5: Test Performance by N


|   N |   mean_mse |   median_mae |   median_r2 |
|----:|-----------:|-------------:|------------:|
|  20 |  0.0452487 |    0.0759713 |    0.978365 |



---

## Implementation Notes


- **Generalized Normal**: scipy.stats.gennorm(beta, loc=0, scale=s)

- **Scale calibration**: s = sqrt(target_var * Gamma(1/beta) / Gamma(3/beta))

- **Beta regime**: mode=q, logit-space variance matched numerically

- **Tie handling**: rejection sampling (redraw if p_raw == q)

- **Quadrature**: double-exponential, h=0.1, M=40 (u in [-4, 4])

- **Damping**: lambda starts at 1e-4, halved on success

- **Stopping**: ||grad|| < 1e-8 or max 200 iterations

- **Cosine difference**: full simplex weights (cash + risky)

- **Features**: 14 cross-sectional moments of bet distribution

- **Split**: stratified within (regime x variance x N) buckets, 60/25/15
