from __future__ import annotations

import sys
from pathlib import Path

from quant_framework.analytics import AnalyticsEngine
from quant_framework.config import load_config
from quant_framework.data import DataLayer
from quant_framework.logging_utils import configure_logging, get_logger
from quant_framework.portfolio import PortfolioEngine


def main() -> int:
    """Run the production walk-forward research pipeline."""
    config = load_config(Path("config/default.json"))
    configure_logging(config.paths.log_dir, config.logging_level)
    logger = get_logger(__name__)

    try:
        print("\n" + "=" * 96)
        print("INSTITUTIONAL WALK-FORWARD QUANTITATIVE FUTURES FRAMEWORK".center(96))
        print("S&P 500 OHLCV Daily Data | Training 2016-2023 | Testing 2024-2025".center(96))
        print("=" * 96)

        data_layer = DataLayer(config)
        df = data_layer.load()

        portfolio = PortfolioEngine(config)
        result = portfolio.run_walk_forward(df)

        analytics = AnalyticsEngine(config)
        analytics.print_executed_trades(result.trades)
        analytics.print_trade_summary(result.trades)
        analytics.print_performance_report(result.equity_curve, result.daily_returns, result.trades)
        analytics.print_statistical_report(result.statistical_report)
        mc_report = analytics.run_monte_carlo(result.daily_returns, result.trades)
        analytics.print_monte_carlo_report(mc_report)
        analytics.save_charts(result.equity_curve, mc_report)

        print("\nOutput files written to:")
        print(f"  {Path(config.paths.results_dir).resolve()}")
        print(f"  {Path(config.paths.log_dir).resolve()}")
        return 0
    except Exception as exc:
        logger.exception("Framework execution failed")
        print(f"\nFAILED: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
