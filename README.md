# Student-t Sequential Equilibrium Fixed-Point Reproduction

Reproduction of the numerical fixed-point equilibrium results for the sequential competitive limit-order-book model with asymmetric information and Student-t uninformed liquidity demand.

## Experiments

| ID | Title | Data |
|----|-------|------|
| exp_1 | Fixed-Point Uniqueness, Monotonicity, and Convergence | Synthetic |
| exp_2 | Sequential Learning over 5 Trading Rounds | Synthetic |
| exp_3 | Tail Asymptotics and Power-Law Price Impact | Synthetic |
| exp_4 | LOBSTER Regime Construction (AAPL, MSFT, INTC) | LOBSTER (synthetic fallback) |
| exp_5 | AAPL Price Discovery and Spread Persistence Regressions | LOBSTER (synthetic fallback) |
| exp_6 | Cross-Stock Robustness: MSFT and INTC | LOBSTER (synthetic fallback) |

## Repository Structure

```
├── data/                   # Data loading / synthetic generation
│   └── synthetic_lobster.py
├── src/                    # Core implementations
│   ├── fixed_point.py          # Fixed-point operator T_nu, solver, diagnostics
│   ├── sequential_learning.py  # Period-by-period Bayesian posterior + equilibrium
│   ├── tail_asymptotics.py     # Log-log tail fitting, exponent panel
│   ├── lobster_preprocessing.py # LOBSTER event parsing → 5-second panel
│   ├── regime_construction.py  # Hill estimator, regime assignment
│   └── empirical_regressions.py # Return & spread regressions with HAC SEs
├── exp/                    # Experiment runner scripts
│   ├── exp_1_fixed_point.py
│   ├── exp_2_sequential_learning.py
│   ├── exp_3_tail_asymptotics.py
│   ├── exp_4_regime_construction.py
│   ├── exp_5_aapl_regressions.py
│   └── exp_6_robustness.py
├── tests/                  # pytest test suite (71 tests)
│   ├── test_fixed_point.py
│   ├── test_sequential_learning.py
│   └── test_lobster.py
├── results/                # Output artifacts
│   └── RESULTS.md          # Summary of all findings
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# All experiments sequentially
python exp/exp_1_fixed_point.py
python exp/exp_2_sequential_learning.py
python exp/exp_3_tail_asymptotics.py
python exp/exp_4_regime_construction.py
python exp/exp_5_aapl_regressions.py
python exp/exp_6_robustness.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Key Results

- **Exp 1**: Unique monotone fixed-point recovered across all 8 initializations for all 7 priors and N∈{2,3,5,10}; max pairwise sup-norm distance < 4e-10.
- **Exp 2**: Posterior means converge to true v₀ in ≤5 rounds; larger N accelerates learning 10–17×.
- **Exp 3**: Log-log R² > 0.94 throughout; exponents decay over time, heavier noise flattens impact more.
- **Exp 4–6**: Regime pipeline validated on synthetic LOBSTER data; real LOBSTER subscription required for exact paper table replication.

See `results/RESULTS.md` for detailed numerical tables and figures.

## Data Note

Experiments 1–3 require no external data. Experiments 4–6 use synthetic LOBSTER-format data by default. To use real LOBSTER data, replace outputs from `data/synthetic_lobster.py` with actual LOBSTER message and order-book files, then re-run `exp/exp_4_regime_construction.py`.

## Environment

- Python ≥ 3.10
- Core dependencies: numpy, scipy, pandas, statsmodels, matplotlib, seaborn
- Full list in `requirements.txt`
