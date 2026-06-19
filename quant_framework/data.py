from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import FrameworkConfig
from .logging_utils import get_logger

logger = get_logger(__name__)


class DataLayer:
    """Load, validate, and split OHLCV data without mutating source files."""

    REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")

    def __init__(self, config: FrameworkConfig):
        self.config = config

    def _find_data_path(self) -> Path:
        for candidate in self.config.paths.data_candidates:
            path = Path(candidate)
            if path.exists():
                return path
        choices = ", ".join(self.config.paths.data_candidates)
        raise FileNotFoundError(f"No input CSV found. Checked: {choices}")

    def load(self) -> pd.DataFrame:
        path = self._find_data_path()
        logger.info("Loading OHLCV data from %s", path)

        try:
            import polars as pl

            raw = pl.read_csv(path).to_pandas()
        except Exception:
            raw = pd.read_csv(path)

        raw.columns = [str(col).strip().lower() for col in raw.columns]
        date_col = next((col for col in ("date", "datetime", "timestamp") if col in raw.columns), None)
        if date_col is None:
            raise ValueError("CSV must contain a date, datetime, or timestamp column")

        raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce", utc=False)
        raw = raw.dropna(subset=[date_col]).set_index(date_col).sort_index()
        raw = raw[~raw.index.duplicated(keep="last")]

        missing = [col for col in self.REQUIRED_COLUMNS if col not in raw.columns]
        if missing:
            raise ValueError(f"CSV missing required OHLCV columns: {missing}")

        df = raw.loc[:, self.REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        self._validate(df)
        logger.info("Loaded %d rows from %s to %s", len(df), df.index.min().date(), df.index.max().date())
        return df

    def _validate(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise ValueError("Input data is empty after cleaning")
        if not df.index.is_monotonic_increasing:
            raise ValueError("Date index must be sorted ascending")
        if (df[["open", "high", "low", "close"]] <= 0).any().any():
            raise ValueError("OHLC prices must be positive")
        if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
            raise ValueError("High price cannot be below open, close, or low")
        if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
            raise ValueError("Low price cannot be above open, close, or high")
        if (df["volume"] < 0).any():
            raise ValueError("Volume cannot be negative")

        start = pd.Timestamp(self.config.training_start)
        end = pd.Timestamp(self.config.testing_end)
        window = df.loc[(df.index >= start) & (df.index <= end)]
        if len(window) < 252:
            raise ValueError("Not enough rows in configured research window")
