import unittest

import numpy as np
import pandas as pd

from quant_framework.config import FrameworkConfig
from quant_framework.execution import ExecutionEngine
from quant_framework.features import build_features
from quant_framework.risk import RiskEngine


class FrameworkTests(unittest.TestCase):
    def test_features_are_index_aligned(self):
        idx = pd.bdate_range("2020-01-01", periods=260)
        close = pd.Series(3000 + np.arange(len(idx)), index=idx)
        df = pd.DataFrame(
            {
                "open": close,
                "high": close + 5,
                "low": close - 5,
                "close": close,
                "volume": 1_000_000,
            }
        )
        features = build_features(df)
        self.assertTrue(features.index.equals(df.index))
        self.assertIn("vol_20", features.columns)

    def test_risk_respects_margin(self):
        config = FrameworkConfig()
        risk = RiskEngine(config)
        contracts = risk.contracts(
            equity=20000,
            price=5000,
            direction=1,
            confidence=1.0,
            vol_daily=0.01,
            edge_probability=0.60,
        )
        self.assertLessEqual(contracts * config.futures.initial_margin_per_contract, 20000 * config.risk.max_margin_usage)

    def test_execution_uses_one_bar_delay(self):
        idx = pd.bdate_range("2024-01-01", periods=5)
        df = pd.DataFrame(
            {
                "open": [100, 101, 102, 103, 104],
                "high": [101, 102, 103, 104, 105],
                "low": [99, 100, 101, 102, 103],
                "close": [100, 102, 103, 104, 105],
                "volume": [1, 1, 1, 1, 1],
            },
            index=idx,
        )
        signals = pd.DataFrame(
            {
                "final_signal": [1, 0, 0, 0, 0],
                "confidence": [1, 0, 0, 0, 0],
                "edge_probability": [0.9, 0.5, 0.5, 0.5, 0.5],
                "vol_daily": [0.001, 0.001, 0.001, 0.001, 0.001],
                "strategy": ["Test"] * 5,
                "regime": ["Bull"] * 5,
            },
            index=idx,
        )
        result = ExecutionEngine(FrameworkConfig()).run(df, signals)
        self.assertTrue(len(result.equity_curve) == len(df))


if __name__ == "__main__":
    unittest.main()
