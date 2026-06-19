from __future__ import annotations

import numpy as np
import pandas as pd


def hurst_exponent(values: np.ndarray, max_lag: int = 100) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < max_lag + 10:
        return float("nan")
    lags = np.arange(10, max_lag, 5)
    tau = []
    for lag in lags:
        diff = values[lag:] - values[:-lag]
        tau.append(np.sqrt(np.nanmean(diff * diff)))
    tau = np.asarray(tau)
    valid = (tau > 0) & np.isfinite(tau)
    if valid.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(lags[valid]), np.log(tau[valid]), 1)[0])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free rolling features from historical OHLCV bars."""
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    out["return_1d"] = close.pct_change()
    out["log_ret"] = np.log(close).diff()
    out["range_pct"] = (high - low) / close
    out["volume_z"] = (volume - volume.rolling(60, min_periods=20).mean()) / volume.rolling(
        60, min_periods=20
    ).std()

    for window in (5, 10, 20, 40, 60, 120):
        out[f"mom_{window}"] = close.pct_change(window)
        out[f"vol_{window}"] = out["log_ret"].rolling(window, min_periods=max(5, window // 2)).std() * np.sqrt(252)

    sma20 = close.rolling(20, min_periods=10).mean()
    sma50 = close.rolling(50, min_periods=25).mean()
    sma200 = close.rolling(200, min_periods=100).mean()
    out["trend_20_50"] = (sma20 / sma50) - 1.0
    out["trend_50_200"] = (sma50 / sma200) - 1.0
    out["vol_ratio"] = out["vol_20"] / out["vol_120"]

    mean40 = close.rolling(40, min_periods=20).mean()
    std40 = close.rolling(40, min_periods=20).std()
    out["zscore_40"] = (close - mean40) / std40

    # Pandas rolling correlation is vectorized Cython and avoids slow rolling apply lambdas.
    out["autocorr_20"] = out["return_1d"].rolling(20, min_periods=10).corr(out["return_1d"].shift(1))
    out["downside_vol_20"] = out["log_ret"].clip(upper=0).rolling(20, min_periods=10).std() * np.sqrt(252)

    return out.replace([np.inf, -np.inf], np.nan)


def distribution_report(returns: pd.Series, prices: pd.Series) -> dict[str, float]:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {}
    try:
        from scipy import stats

        skew = float(stats.skew(clean))
        kurt = float(stats.kurtosis(clean))
        jb_stat, jb_p = stats.jarque_bera(clean)
    except Exception:
        skew = float(clean.skew())
        kurt = float(clean.kurtosis())
        jb_stat, jb_p = float("nan"), float("nan")

    abs_ret = clean.abs()
    vol_cluster = float(abs_ret.autocorr(1)) if len(abs_ret) > 2 else float("nan")
    var_95 = float(clean.quantile(0.05))
    cvar_95 = float(clean[clean <= var_95].mean()) if (clean <= var_95).any() else var_95

    return {
        "mean_daily_return": float(clean.mean()),
        "annual_volatility": float(clean.std(ddof=1) * np.sqrt(252)),
        "skewness": skew,
        "excess_kurtosis": kurt,
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_pvalue": float(jb_p),
        "autocorrelation_1d": float(clean.autocorr(1)) if len(clean) > 2 else float("nan"),
        "volatility_clustering_abs_return_autocorr": vol_cluster,
        "hurst_exponent": hurst_exponent(np.log(prices.dropna().to_numpy())),
        "var_95_daily": var_95,
        "cvar_95_daily": cvar_95,
        "tail_ratio_95_5": float(abs(clean.quantile(0.95) / clean.quantile(0.05)))
        if clean.quantile(0.05) != 0
        else float("nan"),
    }
