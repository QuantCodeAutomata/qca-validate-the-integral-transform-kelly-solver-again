# Repository: qca-validate-the-integral-transform-kelly-solver-again

## Purpose
Implements and validates the integral-transform Kelly criterion solver from the paper,
comparing it against exhaustive scenario enumeration and studying bound-shortfall sigmoid
scaling laws for large multivariate Kelly problems.

## Structure
- `kelly_solver/` — Core library modules
  - `data_gen.py` — Synthetic binary-bet instance generation
  - `kelly_integral.py` — Integral-transform Kelly solver (Frullani/Laplace + Newton-CG)
  - `kelly_exhaustive.py` — Exhaustive 2^N scenario enumeration solver
  - `bounds.py` — Greedy/stepwise lower bounds and upper bound construction
  - `sigmoid_fit.py` — Per-instance sigmoid y(x) fitting
  - `features.py` — 14-dimensional feature extraction from bet instances
  - `utils.py` — Shared utilities (softmax, log-sum-exp, generalized normal)
- `experiments/` — Experiment scripts
  - `exp1_solver_validation.py` — Exp 1: integral vs exhaustive
  - `exp2_bound_comparison.py` — Exp 2: greedy vs stepwise
  - `exp3_sigmoid_scaling.py` — Exp 3: sigmoid scaling law
  - `exp4_linear_prediction.py` — Exp 4: linear prediction model
- `tests/` — pytest test suite
- `results/` — Output metrics and figures
- `run_all.py` — Master runner

## Key Implementation Choices
- **Generalized Normal**: scipy.stats.gennorm with shape=beta; scale calibrated so Var(epsilon)=target
- **Beta regime**: mode=q, variance matched to logit-offset low/medium/high via numerical solve
- **Tie handling**: if p_raw==q exactly, redraw (rejection sampling)
- **Quadrature**: double-exponential (tanh-sinh) with h=0.1, M=40 (u in [-4,4])
- **Damping**: lambda starts at 1e-4, halved on success, reset to 1e-4 on failure
- **Stopping**: gradient norm < 1e-8 or max 200 iterations
- **Cosine difference**: uses full simplex weights (cash + risky)
- **Relative objective difference**: |f_int - f_exh| / max(|f_exh|, 1e-15)
- **Leverage difference**: |sum(w_int[1:]) - sum(w_exh[1:])|
- **Exhaustive eval discrepancy**: |f_int_reported - f_exh(w_int)|

## Data API
Uses `massive` library with MASSIVE_TOKEN env variable for any real data needs.
All experiments use synthetic data only.

## Run Instructions
```bash
python run_all.py
pytest tests/ -v
```
