from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import FrameworkConfig
from .execution import BacktestResult, ExecutionEngine, Trade
from .features import build_features, distribution_report
from .logging_utils import get_logger
from .regime import RegimeEngine
from .signals import SignalEngine

logger = get_logger(__name__)


@dataclass
class PortfolioResult:
    equity_curve: pd.Series
    daily_returns: pd.Series
    trades: list[Trade]
    signals: pd.DataFrame
    statistical_report: dict[str, float]


class PortfolioEngine:
    """Coordinates data, features, regimes, signals, risk, and execution."""

    def __init__(self, config: FrameworkConfig):
        self.config = config

    def run_walk_forward(self, df: pd.DataFrame) -> PortfolioResult:
        start = pd.Timestamp(self.config.training_start)
        train_end = pd.Timestamp(self.config.training_end)
        test_start = pd.Timestamp(self.config.testing_start)
        test_end = pd.Timestamp(self.config.testing_end)
        research_df = df.loc[(df.index >= start) & (df.index <= test_end)].copy()

        if research_df.index.min() > start or research_df.index.max() < test_start:
            raise ValueError("Input data does not cover the configured train/test range")

        test_index = research_df.loc[(research_df.index >= test_start) & (research_df.index <= test_end)].index
        if test_index.empty:
            raise ValueError("No testing rows found for 2024-2025")

        all_signals = []
        fold_start_pos = 0
        fold = 1
        while fold_start_pos < len(test_index):
            segment_index = test_index[fold_start_pos : fold_start_pos + self.config.walk_forward_retrain_days]
            segment_start = segment_index[0]
            segment_end = segment_index[-1]
            train_df = research_df.loc[(research_df.index >= start) & (research_df.index < segment_start)]
            if train_df.index.max() < train_end and segment_start >= test_start:
                raise ValueError("Configured initial training window is incomplete")

            combined_df = research_df.loc[(research_df.index >= start) & (research_df.index <= segment_end)]
            train_features = build_features(train_df)
            combined_features = build_features(combined_df)

            regime_engine = RegimeEngine(self.config).fit(train_features)
            train_regimes = regime_engine.detect(train_features)
            combined_regimes = regime_engine.detect(combined_features)

            signal_engine = SignalEngine(self.config).fit(train_df, train_features, train_regimes)
            combined_signals = signal_engine.generate(combined_features, combined_regimes)
            segment_signals = combined_signals.loc[segment_index].copy()
            all_signals.append(segment_signals)

            logger.info(
                "Walk-forward fold %d | train end %s | OOS %s to %s | rows %d",
                fold,
                train_df.index.max().date(),
                segment_start.date(),
                segment_end.date(),
                len(segment_signals),
            )
            fold += 1
            fold_start_pos += self.config.walk_forward_retrain_days

        signals = pd.concat(all_signals).sort_index()
        test_df = research_df.loc[signals.index]
        execution = ExecutionEngine(self.config)
        backtest: BacktestResult = execution.run(test_df, signals)

        stats = distribution_report(
            research_df.loc[research_df.index <= train_end, "close"].pct_change(),
            research_df.loc[research_df.index <= train_end, "close"],
        )

        return PortfolioResult(
            equity_curve=backtest.equity_curve,
            daily_returns=backtest.daily_returns,
            trades=backtest.trades,
            signals=signals,
            statistical_report=stats,
        )
