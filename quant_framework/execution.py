from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FrameworkConfig
from .risk import RiskEngine


@dataclass(frozen=True)
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    strategy: str
    regime: str
    direction: str
    entry_price: float
    exit_price: float
    holding_period: int
    position_size: int
    pnl_dollars: float
    pnl_pct: float
    running_equity: float
    drawdown: float


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    daily_returns: pd.Series
    trades: list[Trade]


class ExecutionEngine:
    """Daily futures execution at next-session open with explicit costs."""

    def __init__(self, config: FrameworkConfig):
        self.config = config
        self.risk = RiskEngine(config)

    def run(self, df: pd.DataFrame, signals: pd.DataFrame) -> BacktestResult:
        data = df.join(signals, how="left").copy()
        data[["final_signal", "confidence", "edge_probability", "vol_daily"]] = data[
            ["final_signal", "confidence", "edge_probability", "vol_daily"]
        ].fillna({"final_signal": 0, "confidence": 0.0, "edge_probability": 0.5, "vol_daily": 0.01})
        data["strategy"] = data["strategy"].fillna("Flat")
        data["regime"] = data["regime"].fillna("Sideways")

        cash = float(self.config.initial_capital)
        peak = cash
        position_direction = 0
        contracts = 0
        entry_price = 0.0
        entry_date: pd.Timestamp | None = None
        entry_strategy = "Flat"
        entry_regime = "Sideways"
        entry_cost = 0.0
        equity_values: list[float] = []
        trades: list[Trade] = []

        for i, (date, row) in enumerate(data.iterrows()):
            if i == 0:
                equity_values.append(cash)
                continue

            # One-bar signal delay: yesterday's close decides today's open execution.
            prev = data.iloc[i - 1]
            target_direction = int(prev["final_signal"])
            open_price = float(row["open"])
            close_price = float(row["close"])

            marked_equity = self._mark_to_market(cash, position_direction, contracts, entry_price, close_price)
            target_contracts = self.risk.contracts(
                equity=marked_equity,
                price=open_price,
                direction=target_direction,
                confidence=float(prev["confidence"]),
                vol_daily=float(prev["vol_daily"]),
                edge_probability=float(prev["edge_probability"]),
            )
            if target_contracts == 0:
                target_direction = 0

            if target_direction != position_direction or target_contracts != contracts:
                if position_direction != 0 and contracts > 0 and entry_date is not None:
                    exit_cost = self.risk.side_cost(contracts)
                    gross = (open_price - entry_price) * position_direction * contracts * self.config.futures.point_value
                    pnl = gross - entry_cost - exit_cost
                    cash += pnl
                    peak = max(peak, cash)
                    drawdown = (cash / peak) - 1.0 if peak > 0 else 0.0
                    notional = entry_price * contracts * self.config.futures.point_value
                    pnl_pct = pnl / notional if notional else 0.0
                    trades.append(
                        Trade(
                            entry_date=entry_date,
                            exit_date=pd.Timestamp(date),
                            strategy=entry_strategy,
                            regime=entry_regime,
                            direction="LONG" if position_direction > 0 else "SHORT",
                            entry_price=entry_price,
                            exit_price=open_price,
                            holding_period=max(1, len(data.loc[entry_date:date]) - 1),
                            position_size=contracts,
                            pnl_dollars=float(pnl),
                            pnl_pct=float(pnl_pct),
                            running_equity=float(cash),
                            drawdown=float(drawdown),
                        )
                    )

                position_direction = target_direction
                contracts = target_contracts
                if position_direction != 0 and contracts > 0:
                    entry_price = open_price
                    entry_date = pd.Timestamp(date)
                    entry_strategy = str(prev["strategy"])
                    entry_regime = str(prev["regime"])
                    entry_cost = self.risk.side_cost(contracts)
                else:
                    entry_price = 0.0
                    entry_date = None
                    entry_cost = 0.0

            equity = self._mark_to_market(cash, position_direction, contracts, entry_price, close_price)
            peak = max(peak, equity)
            equity_values.append(float(equity))

        if position_direction != 0 and contracts > 0 and entry_date is not None:
            date = data.index[-1]
            exit_price = float(data["close"].iloc[-1])
            exit_cost = self.risk.side_cost(contracts)
            gross = (exit_price - entry_price) * position_direction * contracts * self.config.futures.point_value
            pnl = gross - entry_cost - exit_cost
            cash += pnl
            peak = max(peak, cash)
            drawdown = (cash / peak) - 1.0 if peak > 0 else 0.0
            notional = entry_price * contracts * self.config.futures.point_value
            trades.append(
                Trade(
                    entry_date=entry_date,
                    exit_date=pd.Timestamp(date),
                    strategy=entry_strategy,
                    regime=entry_regime,
                    direction="LONG" if position_direction > 0 else "SHORT",
                    entry_price=entry_price,
                    exit_price=exit_price,
                    holding_period=max(1, len(data.loc[entry_date:date]) - 1),
                    position_size=contracts,
                    pnl_dollars=float(pnl),
                    pnl_pct=float(pnl / notional if notional else 0.0),
                    running_equity=float(cash),
                    drawdown=float(drawdown),
                )
            )
            equity_values[-1] = float(cash)

        equity_curve = pd.Series(equity_values, index=data.index, name="equity")
        returns = equity_curve.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return BacktestResult(equity_curve=equity_curve, daily_returns=returns, trades=trades)

    def _mark_to_market(
        self,
        cash: float,
        direction: int,
        contracts: int,
        entry_price: float,
        mark_price: float,
    ) -> float:
        if direction == 0 or contracts == 0:
            return float(cash)
        unrealized = (mark_price - entry_price) * direction * contracts * self.config.futures.point_value
        return float(cash + unrealized)
