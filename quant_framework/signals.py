from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FrameworkConfig


@dataclass
class ConditionalProbabilityModel:
    horizon_days: int = 5
    table: dict[tuple[str, str, str], float] | None = None
    global_prob: float = 0.5

    def fit(self, features: pd.DataFrame, regimes: pd.Series, close: pd.Series) -> "ConditionalProbabilityModel":
        future_return = close.pct_change(self.horizon_days).shift(-self.horizon_days)
        frame = pd.DataFrame(index=features.index)
        frame["target_up"] = future_return.gt(0)
        frame["regime"] = regimes.reindex(features.index).fillna("Sideways")
        frame["trend_bin"] = pd.cut(
            features["mom_60"].fillna(0.0),
            bins=[-np.inf, -0.02, 0.02, np.inf],
            labels=["down", "flat", "up"],
        )
        frame["vol_bin"] = pd.cut(
            features["vol_20"].rank(pct=True).fillna(0.5),
            bins=[-np.inf, 0.33, 0.67, np.inf],
            labels=["low", "mid", "high"],
        )
        frame = frame.dropna()
        frame = frame.iloc[:-self.horizon_days] if len(frame) > self.horizon_days else frame.iloc[0:0]

        self.global_prob = float((frame["target_up"].sum() + 1) / (len(frame) + 2)) if len(frame) else 0.5
        table: dict[tuple[str, str, str], float] = {}
        for key, sample in frame.groupby(["regime", "trend_bin", "vol_bin"], observed=True):
            # Laplace smoothing prevents unstable probabilities in sparse regimes.
            table[tuple(str(part) for part in key)] = float((sample["target_up"].sum() + 1) / (len(sample) + 2))
        self.table = table
        return self

    def predict(self, features: pd.DataFrame, regimes: pd.Series) -> pd.Series:
        if self.table is None:
            raise RuntimeError("ConditionalProbabilityModel must be fit before predict")
        trend_bin = pd.cut(
            features["mom_60"].fillna(0.0),
            bins=[-np.inf, -0.02, 0.02, np.inf],
            labels=["down", "flat", "up"],
        )
        vol_bin = pd.cut(
            features["vol_20"].rank(pct=True).fillna(0.5),
            bins=[-np.inf, 0.33, 0.67, np.inf],
            labels=["low", "mid", "high"],
        )
        probs = []
        aligned_regimes = regimes.reindex(features.index).fillna("Sideways")
        for idx in features.index:
            key = (str(aligned_regimes.loc[idx]), str(trend_bin.loc[idx]), str(vol_bin.loc[idx]))
            probs.append(self.table.get(key, self.global_prob))
        return pd.Series(probs, index=features.index, name="edge_probability")


class SignalEngine:
    """Strategy ensemble; fit learns probabilities only from historical training rows."""

    def __init__(self, config: FrameworkConfig):
        self.config = config
        self.conditional = ConditionalProbabilityModel()

    def fit(self, train_df: pd.DataFrame, train_features: pd.DataFrame, train_regimes: pd.DataFrame) -> "SignalEngine":
        self.conditional.fit(train_features, train_regimes["regime"], train_df["close"])
        return self

    def generate(self, features: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
        regime = regimes["regime"].reindex(features.index).fillna("Sideways")
        edge_prob = self.conditional.predict(features, regime)

        mom_score = features["mom_20"].fillna(0.0) + 0.5 * features["trend_20_50"].fillna(0.0)
        mr_score = -features["zscore_40"].fillna(0.0) / 3.0
        vol = features["vol_20"].fillna(features["vol_20"].median()).fillna(0.2)
        vol_penalty = (1.0 / (1.0 + vol)).clip(0.25, 1.0)
        prob_score = (edge_prob - 0.5) * 4.0

        raw = pd.Series(0.0, index=features.index)
        strategy = pd.Series("Flat", index=features.index, dtype=object)

        bull = regime.eq("Bull")
        bear = regime.eq("Bear")
        sideways = regime.eq("Sideways") | regime.eq("Low Volatility")
        high_vol = regime.eq("High Volatility")

        raw[bull] = 0.65 * mom_score[bull] + 0.35 * prob_score[bull]
        strategy[bull] = "Momentum"
        raw[bear] = 0.65 * mom_score[bear] + 0.35 * prob_score[bear]
        strategy[bear] = "Momentum"
        raw[sideways] = 0.65 * mr_score[sideways] + 0.35 * prob_score[sideways]
        strategy[sideways] = "Mean Reversion"
        raw[high_vol] = (0.50 * mom_score[high_vol] + 0.50 * prob_score[high_vol]) * vol_penalty[high_vol]
        strategy[high_vol] = "Volatility Breakout"

        signal = pd.Series(0, index=features.index, dtype=int)
        threshold = 0.035
        signal[(raw > threshold) & (edge_prob >= self.config.risk.min_edge_probability)] = 1
        signal[(raw < -threshold) & (edge_prob <= 1.0 - self.config.risk.min_edge_probability)] = -1

        confidence = raw.abs().clip(0.0, 1.0)
        out = pd.DataFrame(index=features.index)
        out["final_signal"] = signal
        out["confidence"] = confidence
        out["strategy"] = strategy.where(signal.ne(0), "Flat")
        out["edge_probability"] = edge_prob
        out["vol_daily"] = (vol / np.sqrt(252)).clip(lower=0.0001)
        out["regime"] = regime
        return out
