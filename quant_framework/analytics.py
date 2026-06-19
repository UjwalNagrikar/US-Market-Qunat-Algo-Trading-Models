from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FrameworkConfig
from .execution import Trade


@dataclass
class MonteCarloReport:
    terminal_equity: np.ndarray
    paths: np.ndarray
    probability_profit: float
    probability_ruin: float
    worst_case: float
    best_case: float
    pct_5: float
    pct_50: float
    pct_95: float


class AnalyticsEngine:
    def __init__(self, config: FrameworkConfig):
        self.config = config
        Path(config.paths.results_dir).mkdir(parents=True, exist_ok=True)

    def print_executed_trades(self, trades: list[Trade]) -> None:
        print("\n" + "=" * 96)
        print("EXECUTED TRADES")
        print("=" * 96)
        if not trades:
            print("No executed trades.")
            return
        for trade in trades:
            sign = "+" if trade.pnl_dollars >= 0 else ""
            print(
                f"{trade.exit_date.date()}\n"
                f"{trade.strategy}\n"
                f"{trade.regime}\n"
                f"{trade.direction}\n"
                f"{trade.entry_price:.2f}\n"
                f"{trade.exit_price:.2f}\n"
                f"{trade.holding_period} Days\n"
                f"{trade.position_size} Contracts\n"
                f"{sign}${trade.pnl_dollars:,.2f}\n"
                f"{sign}{trade.pnl_pct:.2%}\n"
                f"${trade.running_equity:,.2f}\n"
                f"{trade.drawdown:.2%}\n"
                + "-" * 48
            )

    def print_trade_summary(self, trades: list[Trade]) -> None:
        pnls = np.asarray([t.pnl_dollars for t in trades], dtype=float)
        winners = pnls[pnls > 0]
        losers = pnls[pnls < 0]
        gross_profit = winners.sum() if len(winners) else 0.0
        gross_loss = abs(losers.sum()) if len(losers) else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf if gross_profit > 0 else 0.0

        print("\n" + "=" * 96)
        print("TRADE SUMMARY")
        print("=" * 96)
        print(f"Total Trades:       {len(pnls)}")
        print(f"Winning Trades:     {len(winners)}")
        print(f"Losing Trades:      {len(losers)}")
        print(f"Win Rate:           {(len(winners) / len(pnls)) if len(pnls) else 0:.2%}")
        print(f"Profit Factor:      {profit_factor:.2f}")
        print(f"Average Win:        ${winners.mean() if len(winners) else 0:,.2f}")
        print(f"Average Loss:       ${losers.mean() if len(losers) else 0:,.2f}")
        print(f"Largest Win:        ${winners.max() if len(winners) else 0:,.2f}")
        print(f"Largest Loss:       ${losers.min() if len(losers) else 0:,.2f}")
        print(f"Expectancy:         ${pnls.mean() if len(pnls) else 0:,.2f}")

    def print_performance_report(self, equity: pd.Series, returns: pd.Series, trades: list[Trade]) -> None:
        metrics = self.performance_metrics(equity, returns, trades)
        print("\n" + "=" * 96)
        print("INSTITUTIONAL PERFORMANCE REPORT")
        print("=" * 96)
        money_keys = {"Initial Capital", "Final Capital", "Value at Risk (VaR)", "Conditional VaR (CVaR)"}
        percent_keys = {"Total Return", "CAGR", "Max Drawdown"}
        for key, value in metrics.items():
            if key in money_keys:
                print(f"{key:<28} ${value:,.2f}")
            elif key in percent_keys:
                print(f"{key:<28} {value:.2%}")
            else:
                print(f"{key:<28} {value:.4f}")

    def performance_metrics(self, equity: pd.Series, returns: pd.Series, trades: list[Trade]) -> dict[str, float]:
        clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
        initial = float(self.config.initial_capital)
        final = float(equity.iloc[-1]) if len(equity) else initial
        years = max(len(clean) / 252.0, 1 / 252)
        total_return = final / initial - 1.0
        cagr = (final / initial) ** (1.0 / years) - 1.0 if final > 0 else -1.0
        ann_vol = clean.std(ddof=1) * np.sqrt(252) if len(clean) > 1 else 0.0
        excess = clean - self.config.risk_free_rate / 252.0
        sharpe = excess.mean() / clean.std(ddof=1) * np.sqrt(252) if clean.std(ddof=1) > 0 else 0.0
        downside = clean[clean < 0].std(ddof=1)
        sortino = excess.mean() / downside * np.sqrt(252) if downside and downside > 0 else 0.0
        running_max = equity.cummax()
        drawdown = equity / running_max - 1.0
        max_dd = float(drawdown.min()) if len(drawdown) else 0.0
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
        benchmark = pd.Series(0.0, index=clean.index)
        active = clean - benchmark
        info = active.mean() / active.std(ddof=1) * np.sqrt(252) if active.std(ddof=1) > 0 else 0.0
        var_ret = float(clean.quantile(0.05)) if len(clean) else 0.0
        cvar_ret = float(clean[clean <= var_ret].mean()) if (clean <= var_ret).any() else var_ret
        gains = clean[clean > 0]
        losses = clean[clean < 0]
        omega = gains.sum() / abs(losses.sum()) if abs(losses.sum()) > 0 else np.inf if gains.sum() > 0 else 0.0
        tail_ratio = abs(clean.quantile(0.95) / clean.quantile(0.05)) if len(clean) and clean.quantile(0.05) != 0 else 0.0

        return {
            "Initial Capital": initial,
            "Final Capital": final,
            "Total Return": total_return,
            "CAGR": cagr,
            "Sharpe Ratio": float(sharpe),
            "Sortino Ratio": float(sortino),
            "Calmar Ratio": float(calmar),
            "Information Ratio": float(info),
            "Max Drawdown": max_dd,
            "Value at Risk (VaR)": initial * var_ret,
            "Conditional VaR (CVaR)": initial * cvar_ret,
            "Omega Ratio": float(omega),
            "Tail Ratio": float(tail_ratio),
        }

    def print_statistical_report(self, report: dict[str, float]) -> None:
        print("\n" + "=" * 96)
        print("ADVANCED STATISTICAL ANALYSIS - TRAINING DATA ONLY")
        print("=" * 96)
        for key, value in report.items():
            print(f"{key:<44} {value:.6f}")

    def run_monte_carlo(self, returns: pd.Series, trades: list[Trade]) -> MonteCarloReport:
        rng = np.random.default_rng(self.config.random_seed)
        clean = returns.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        clean = clean[np.isfinite(clean)]
        if clean.size == 0:
            clean = np.array([0.0])
        n_sims = self.config.monte_carlo_simulations
        horizon = max(len(clean), 252)
        sampled = rng.choice(clean, size=(n_sims, horizon), replace=True)
        paths = self.config.initial_capital * np.cumprod(1.0 + sampled, axis=1)
        terminal = paths[:, -1]
        ruin_level = self.config.initial_capital * 0.5
        return MonteCarloReport(
            terminal_equity=terminal,
            paths=paths,
            probability_profit=float(np.mean(terminal > self.config.initial_capital)),
            probability_ruin=float(np.mean(np.min(paths, axis=1) <= ruin_level)),
            worst_case=float(np.min(terminal)),
            best_case=float(np.max(terminal)),
            pct_5=float(np.percentile(terminal, 5)),
            pct_50=float(np.percentile(terminal, 50)),
            pct_95=float(np.percentile(terminal, 95)),
        )

    def print_monte_carlo_report(self, report: MonteCarloReport) -> None:
        print("\n" + "=" * 96)
        print(f"MONTE CARLO SIMULATION ({self.config.monte_carlo_simulations:,} PATHS)")
        print("=" * 96)
        print(f"Probability of Profit:       {report.probability_profit:.2%}")
        print(f"Probability of Ruin:         {report.probability_ruin:.2%}")
        print(f"Worst Case:                  ${report.worst_case:,.2f}")
        print(f"Best Case:                   ${report.best_case:,.2f}")
        print(f"5th Percentile Outcome:      ${report.pct_5:,.2f}")
        print(f"50th Percentile Outcome:     ${report.pct_50:,.2f}")
        print(f"95th Percentile Outcome:     ${report.pct_95:,.2f}")

    def save_charts(self, equity: pd.Series, report: MonteCarloReport) -> None:
        try:
            import matplotlib.pyplot as plt

            results_dir = Path(self.config.paths.results_dir)
            plt.figure(figsize=(12, 6))
            plt.plot(equity.index, equity.values, linewidth=2.0, label="Walk-forward equity")
            plt.axhline(self.config.initial_capital, color="black", linestyle="--", linewidth=1.0)
            plt.title("Walk-forward Equity Curve")
            plt.ylabel("Equity ($)")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(results_dir / "walk_forward_equity_curve.png", dpi=140)
            plt.close()

            plt.figure(figsize=(12, 6))
            sample_count = min(200, report.paths.shape[0])
            for path in report.paths[:sample_count]:
                plt.plot(path, color="steelblue", alpha=0.05)
            plt.plot(np.percentile(report.paths, 50, axis=0), color="black", linewidth=2.0, label="Median")
            plt.plot(np.percentile(report.paths, 5, axis=0), color="crimson", linewidth=1.5, label="5th percentile")
            plt.plot(np.percentile(report.paths, 95, axis=0), color="seagreen", linewidth=1.5, label="95th percentile")
            plt.title("Monte Carlo Equity Curves")
            plt.ylabel("Equity ($)")
            plt.xlabel("Simulated Trading Day")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(results_dir / "monte_carlo_equity_curves.png", dpi=140)
            plt.close()
        except Exception as exc:
            print(f"Chart generation skipped: {exc}")
