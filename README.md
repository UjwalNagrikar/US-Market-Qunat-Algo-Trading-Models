# Institutional Walk-Forward Quantitative Futures Framework

This project refactors the original single-file research script into a layered, production-oriented
S&P 500 futures backtesting framework.

## Data Contract

Place your CSV in one of these locations:

- `sp500_2016_2025_ohlcv.csv`
- `data/sp500_2016_2025_ohlcv.csv`
- `data/SP500_2016_2025_OHLCV.csv`

Required columns:

- `date` or `datetime` or `timestamp`
- `open`
- `high`
- `low`
- `close`
- `volume`

The default configuration expects:

- Training: `2016-01-01` through `2023-12-31`
- Testing: `2024-01-01` through `2025-12-31`
- Initial capital: `$20,000`
- Futures proxy: Micro E-mini S&P 500 (`MES`)

## Architecture

- `quant_framework/data.py` - data loading, validation, CSV discovery
- `quant_framework/features.py` - vectorized feature engine and distribution analysis
- `quant_framework/regime.py` - rolling regime engine with rules, GMM, HMM fallback, and Bayesian detection
- `quant_framework/signals.py` - conditional probability and strategy ensemble
- `quant_framework/risk.py` - Kelly, volatility targeting, margin-aware futures sizing
- `quant_framework/execution.py` - next-open execution, slippage, commission, trade ledger
- `quant_framework/portfolio.py` - expanding-window walk-forward orchestration
- `quant_framework/analytics.py` - trade summary, institutional metrics, Monte Carlo simulation, charts
- `config/default.json` - deployment configuration
- `tests/test_framework.py` - unit tests

## Leakage Controls

- Walk-forward training uses only rows strictly before each out-of-sample fold.
- Probabilities are estimated inside each fold from historical training rows only.
- Signals are delayed one bar: prior close information executes at the next session open.
- Regime models are refit per fold, then applied only to that fold's out-of-sample rows.
- Forward returns are used only as supervised labels inside historical training windows.

## Run

Use a Python environment with `numpy`, `pandas`, `scipy`, and `matplotlib`.

```powershell
python main.py
```

In the Codex desktop runtime used for verification:

```powershell
& 'C:\Users\ujjwa\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B main.py
```

## Test

```powershell
python -m unittest discover -s tests -v
```

Codex desktop verified with:

```powershell
& 'C:\Users\ujjwa\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B -m unittest discover -s tests -v
```

## Outputs

The framework prints:

- Every executed trade in professional multiline format
- Trade summary
- Institutional performance report
- Training-only statistical report
- Monte Carlo report with at least 10,000 simulations

Charts are saved to `results/`:

- `walk_forward_equity_curve.png`
- `monte_carlo_equity_curves.png`

Logs are written to `logs/framework.log` with rotation.
