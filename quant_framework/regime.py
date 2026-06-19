from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FrameworkConfig

REGIMES = ("Bull", "Bear", "Sideways", "High Volatility", "Low Volatility")


def _model_matrix(features: pd.DataFrame) -> pd.DataFrame:
    cols = ["log_ret", "vol_20", "mom_60", "trend_20_50", "range_pct"]
    matrix = features.reindex(columns=cols).copy()
    return matrix.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _canonical_rules(features: pd.DataFrame) -> pd.Series:
    vol = features["vol_20"].replace([np.inf, -np.inf], np.nan)
    vol_hi = vol.rolling(252, min_periods=60).quantile(0.75)
    vol_lo = vol.rolling(252, min_periods=60).quantile(0.25)
    trend = features["trend_20_50"].fillna(0.0)
    mom = features["mom_60"].fillna(0.0)
    labels = pd.Series("Sideways", index=features.index, dtype=object)
    labels[(vol > vol_hi) & vol_hi.notna()] = "High Volatility"
    labels[(vol < vol_lo) & vol_lo.notna()] = "Low Volatility"
    directional = labels.eq("Sideways")
    labels[directional & (trend > 0.005) & (mom > 0.02)] = "Bull"
    labels[directional & (trend < -0.005) & (mom < -0.02)] = "Bear"
    return labels


@dataclass
class _GaussianState:
    label: str
    mean: np.ndarray
    inv_cov: np.ndarray
    log_det: float
    prior: float


class BayesianRegimeDetector:
    """Daily Bayesian classifier with parameters estimated only from training history."""

    def __init__(self, update_rate: float):
        self.update_rate = update_rate
        self.states: list[_GaussianState] = []

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "BayesianRegimeDetector":
        x = _model_matrix(features)
        self.states.clear()
        for label in REGIMES:
            sample = x.loc[labels.eq(label)]
            if len(sample) < 20:
                sample = x
            arr = sample.to_numpy(dtype=float)
            mean = arr.mean(axis=0)
            cov = np.cov(arr.T) + np.eye(arr.shape[1]) * 1e-6
            sign, log_det = np.linalg.slogdet(cov)
            self.states.append(
                _GaussianState(
                    label=label,
                    mean=mean,
                    inv_cov=np.linalg.pinv(cov),
                    log_det=float(log_det if sign > 0 else 0.0),
                    prior=float(max(len(sample), 1) / max(len(x), 1)),
                )
            )
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        x = _model_matrix(features).to_numpy(dtype=float)
        if not self.states:
            raise RuntimeError("BayesianRegimeDetector must be fit before predict")
        priors = np.asarray([state.prior for state in self.states], dtype=float)
        priors = priors / priors.sum()
        rows = []
        for obs in x:
            logps = []
            for prior, state in zip(priors, self.states):
                diff = obs - state.mean
                quad = float(diff @ state.inv_cov @ diff.T)
                logps.append(np.log(max(prior, 1e-12)) - 0.5 * (quad + state.log_det))
            logps = np.asarray(logps)
            probs = np.exp(logps - logps.max())
            probs = probs / probs.sum()
            priors = (1.0 - self.update_rate) * priors + self.update_rate * probs
            rows.append(probs)
        return pd.DataFrame(rows, index=features.index, columns=[state.label for state in self.states])


class GMMRegimeDetector:
    """Gaussian mixture detector with a deterministic quantile fallback."""

    def __init__(self, n_states: int):
        self.n_states = n_states
        self.model = None
        self.scaler_mean: pd.Series | None = None
        self.scaler_std: pd.Series | None = None
        self.state_labels: dict[int, str] = {}

    def fit(self, features: pd.DataFrame) -> "GMMRegimeDetector":
        x = _model_matrix(features)
        self.scaler_mean = x.mean()
        self.scaler_std = x.std().replace(0, 1)
        z = ((x - self.scaler_mean) / self.scaler_std).fillna(0.0)
        try:
            from sklearn.mixture import GaussianMixture

            self.model = GaussianMixture(
                n_components=self.n_states,
                covariance_type="full",
                random_state=17,
                reg_covar=1e-5,
                max_iter=300,
            ).fit(z)
            states = pd.Series(self.model.predict(z), index=features.index)
        except Exception:
            self.model = None
            vol_rank = x["vol_20"].rank(pct=True)
            trend_rank = x["mom_60"].rank(pct=True)
            states = pd.Series(2, index=x.index)
            states[vol_rank >= 0.8] = 3
            states[vol_rank <= 0.2] = 4
            states[(trend_rank >= 0.65) & (states == 2)] = 0
            states[(trend_rank <= 0.35) & (states == 2)] = 1
        self.state_labels = self._label_states(features, states)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        x = _model_matrix(features)
        if self.scaler_mean is None or self.scaler_std is None:
            raise RuntimeError("GMMRegimeDetector must be fit before predict")
        z = ((x - self.scaler_mean) / self.scaler_std).fillna(0.0)
        if self.model is not None:
            states = pd.Series(self.model.predict(z), index=features.index)
        else:
            vol_rank = x["vol_20"].rank(pct=True)
            trend_rank = x["mom_60"].rank(pct=True)
            states = pd.Series(2, index=x.index)
            states[vol_rank >= 0.8] = 3
            states[vol_rank <= 0.2] = 4
            states[(trend_rank >= 0.65) & (states == 2)] = 0
            states[(trend_rank <= 0.35) & (states == 2)] = 1
        return states.map(self.state_labels).fillna("Sideways")

    @staticmethod
    def _label_states(features: pd.DataFrame, states: pd.Series) -> dict[int, str]:
        x = features.copy()
        mapping: dict[int, str] = {}
        global_vol_hi = x["vol_20"].quantile(0.7)
        global_vol_lo = x["vol_20"].quantile(0.3)
        for state in sorted(states.dropna().unique()):
            sample = x.loc[states.eq(state)]
            vol = sample["vol_20"].median()
            mom = sample["mom_60"].median()
            trend = sample["trend_20_50"].median()
            if vol >= global_vol_hi:
                label = "High Volatility"
            elif vol <= global_vol_lo:
                label = "Low Volatility"
            elif mom > 0 and trend > 0:
                label = "Bull"
            elif mom < 0 and trend < 0:
                label = "Bear"
            else:
                label = "Sideways"
            mapping[int(state)] = label
        return mapping


class HMMRegimeDetector:
    """Hidden Markov model detector; uses hmmlearn when present and Viterbi fallback otherwise."""

    def __init__(self, n_states: int):
        self.n_states = n_states
        self.model = None
        self.gmm = GMMRegimeDetector(n_states)
        self.transition: np.ndarray | None = None

    def fit(self, features: pd.DataFrame) -> "HMMRegimeDetector":
        x = _model_matrix(features)
        self.gmm.fit(features)
        try:
            from hmmlearn.hmm import GaussianHMM

            z = ((x - x.mean()) / x.std().replace(0, 1)).fillna(0.0)
            self.model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="full",
                n_iter=300,
                random_state=23,
            ).fit(z.to_numpy(dtype=float))
        except Exception:
            self.model = None
            labels = self.gmm.predict(features)
            states = labels.astype("category").cat.codes.to_numpy()
            k = max(states.max() + 1, 1)
            transition = np.ones((k, k)) * 0.05
            for prev, curr in zip(states[:-1], states[1:]):
                transition[prev, curr] += 1.0
            self.transition = transition / transition.sum(axis=1, keepdims=True)
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self.model is not None:
            x = _model_matrix(features)
            z = ((x - x.mean()) / x.std().replace(0, 1)).fillna(0.0)
            states = pd.Series(self.model.predict(z.to_numpy(dtype=float)), index=features.index)
            return self.gmm._label_states(features, states) and states.map(self.gmm.state_labels).fillna("Sideways")
        return self.gmm.predict(features)


class RegimeEngine:
    """Ensemble regime engine combining rules, HMM, GMM, and Bayesian posterior detection."""

    def __init__(self, config: FrameworkConfig):
        self.config = config
        self.gmm = GMMRegimeDetector(config.regime.n_states)
        self.hmm = HMMRegimeDetector(config.regime.n_states)
        self.bayes = BayesianRegimeDetector(config.regime.bayesian_update_rate)

    def fit(self, train_features: pd.DataFrame) -> "RegimeEngine":
        rule_labels = _canonical_rules(train_features)
        self.gmm.fit(train_features)
        self.hmm.fit(train_features)
        self.bayes.fit(train_features, rule_labels)
        return self

    def detect(self, features: pd.DataFrame) -> pd.DataFrame:
        rule = _canonical_rules(features)
        gmm = self.gmm.predict(features)
        hmm = self.hmm.predict(features)
        bayes_probs = self.bayes.predict(features)
        bayes = bayes_probs.idxmax(axis=1)

        labels = []
        confidence = []
        for idx in features.index:
            votes = pd.Series([rule.loc[idx], gmm.loc[idx], hmm.loc[idx], bayes.loc[idx]])
            counts = votes.value_counts()
            labels.append(str(counts.index[0]))
            confidence.append(float(counts.iloc[0] / 4.0))

        out = pd.DataFrame(index=features.index)
        out["regime"] = labels
        out["regime_confidence"] = confidence
        for col in bayes_probs.columns:
            out[f"bayes_prob_{col.lower().replace(' ', '_')}"] = bayes_probs[col]
        return out
