from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathsConfig:
    data_candidates: list[str] = field(default_factory=lambda: ["sp500_2016_2025_ohlcv.csv"])
    results_dir: str = "results"
    log_dir: str = "logs"


@dataclass(frozen=True)
class FuturesConfig:
    symbol: str = "MES"
    description: str = "Micro E-mini S&P 500 futures proxy"
    point_value: float = 5.0
    tick_size: float = 0.25
    tick_value: float = 1.25
    commission_per_contract: float = 1.20
    slippage_ticks: float = 1.0
    initial_margin_per_contract: float = 1320.0
    maintenance_margin_per_contract: float = 1200.0


@dataclass(frozen=True)
class RiskConfig:
    max_risk_per_trade: float = 0.01
    annual_volatility_target: float = 0.12
    kelly_fraction: float = 0.25
    max_contracts: int = 10
    max_margin_usage: float = 0.75
    min_edge_probability: float = 0.505


@dataclass(frozen=True)
class RegimeConfig:
    lookback: int = 60
    n_states: int = 5
    bayesian_update_rate: float = 0.12


@dataclass(frozen=True)
class FrameworkConfig:
    initial_capital: float = 20000.0
    risk_free_rate: float = 0.02
    training_start: str = "2016-01-01"
    training_end: str = "2023-12-31"
    testing_start: str = "2024-01-01"
    testing_end: str = "2025-12-31"
    walk_forward_retrain_days: int = 63
    monte_carlo_simulations: int = 10000
    random_seed: int = 42
    logging_level: str = "INFO"
    paths: PathsConfig = field(default_factory=PathsConfig)
    futures: FuturesConfig = field(default_factory=FuturesConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _default_dict() -> dict[str, Any]:
    return {
        "initial_capital": 20000.0,
        "risk_free_rate": 0.02,
        "training_start": "2016-01-01",
        "training_end": "2023-12-31",
        "testing_start": "2024-01-01",
        "testing_end": "2025-12-31",
        "walk_forward_retrain_days": 63,
        "monte_carlo_simulations": 10000,
        "random_seed": 42,
        "logging_level": "INFO",
        "paths": PathsConfig().__dict__,
        "futures": FuturesConfig().__dict__,
        "risk": RiskConfig().__dict__,
        "regime": RegimeConfig().__dict__,
    }


def load_config(path: Path | str | None = None) -> FrameworkConfig:
    """Load JSON configuration with validated defaults."""
    raw = _default_dict()
    if path is not None and Path(path).exists():
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = _merge(raw, json.load(handle))

    if raw["initial_capital"] <= 0:
        raise ValueError("initial_capital must be positive")
    if raw["walk_forward_retrain_days"] < 2:
        raise ValueError("walk_forward_retrain_days must be at least 2")
    if raw["monte_carlo_simulations"] < 10000:
        raise ValueError("monte_carlo_simulations must be at least 10000")

    return FrameworkConfig(
        initial_capital=float(raw["initial_capital"]),
        risk_free_rate=float(raw["risk_free_rate"]),
        training_start=raw["training_start"],
        training_end=raw["training_end"],
        testing_start=raw["testing_start"],
        testing_end=raw["testing_end"],
        walk_forward_retrain_days=int(raw["walk_forward_retrain_days"]),
        monte_carlo_simulations=int(raw["monte_carlo_simulations"]),
        random_seed=int(raw["random_seed"]),
        logging_level=str(raw["logging_level"]),
        paths=PathsConfig(**raw["paths"]),
        futures=FuturesConfig(**raw["futures"]),
        risk=RiskConfig(**raw["risk"]),
        regime=RegimeConfig(**raw["regime"]),
    )
