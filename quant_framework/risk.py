from __future__ import annotations

import math

from .config import FrameworkConfig


class RiskEngine:
    """Risk-adjusted futures position sizing with margin, Kelly, and volatility target limits."""

    def __init__(self, config: FrameworkConfig):
        self.config = config

    def contracts(
        self,
        equity: float,
        price: float,
        direction: int,
        confidence: float,
        vol_daily: float,
        edge_probability: float,
    ) -> int:
        if direction == 0 or equity <= 0 or price <= 0:
            return 0

        futures = self.config.futures
        risk = self.config.risk
        one_sigma_contract_risk = max(price * max(vol_daily, 0.0001) * futures.point_value, futures.tick_value)

        risk_budget = equity * risk.max_risk_per_trade * max(confidence, 0.1)
        by_trade_risk = math.floor(risk_budget / one_sigma_contract_risk)

        daily_target = risk.annual_volatility_target / math.sqrt(252)
        by_vol_target = math.floor((equity * daily_target) / one_sigma_contract_risk)

        p = min(max(edge_probability if direction > 0 else 1.0 - edge_probability, 0.0), 1.0)
        kelly_full = max((2.0 * p) - 1.0, 0.0)
        by_kelly = math.floor((equity * kelly_full * risk.kelly_fraction) / one_sigma_contract_risk)

        by_margin = math.floor((equity * risk.max_margin_usage) / futures.initial_margin_per_contract)
        contracts = max(0, min(by_trade_risk, by_vol_target, by_kelly, by_margin, risk.max_contracts))
        return int(contracts)

    def round_trip_cost(self, contracts: int) -> float:
        return 2.0 * self.side_cost(contracts)

    def side_cost(self, contracts: int) -> float:
        futures = self.config.futures
        slippage = futures.slippage_ticks * futures.tick_value
        return float(contracts * (futures.commission_per_contract + slippage))
