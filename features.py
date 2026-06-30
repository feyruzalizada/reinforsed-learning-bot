"""Utility functions for enriching OHLCV data with technical indicators."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

# Small epsilon for numerical stability in divisions
_EPS = 1e-10

INDICATOR_COLUMNS: tuple[str, ...] = (
    "return_1",
    "return_5",
    "sma_10_ratio",
    "sma_20_ratio",
    "ema_21_ratio",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_14",
    "vol_ma_ratio",
)


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = set(columns) - {c.lower() for c in df.columns}
    if missing:
        raise ValueError(f"DataFrame must contain columns: {sorted(missing)}")


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.replace(0, np.nan).fillna(_EPS)
    return numerator / denom


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = _safe_divide(avg_gain, avg_loss)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* enriched with handcrafted technical indicators."""
    _require_columns(df, ("open", "high", "low", "close", "volume"))

    data = df.rename(columns=str.lower).copy()

    close = data["close"]
    high = data["high"]
    low = data["low"]
    volume = data["volume"]

    data["return_1"] = close.pct_change()
    data["return_5"] = close.pct_change(periods=5)

    sma_10 = close.rolling(window=10, min_periods=10).mean()
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    data["sma_10_ratio"] = _safe_divide(sma_10, close) - 1.0
    data["sma_20_ratio"] = _safe_divide(sma_20, close) - 1.0

    ema_21 = close.ewm(span=21, min_periods=21, adjust=False).mean()
    data["ema_21_ratio"] = _safe_divide(ema_21, close) - 1.0

    rsi_14 = _compute_rsi(close, period=14)
    data["rsi_14"] = rsi_14 / 100.0

    ema_fast = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=9, min_periods=9, adjust=False).mean()
    data["macd"] = _safe_divide(macd_line, close)
    data["macd_signal"] = _safe_divide(signal_line, close)
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    prev_close = close.shift(1)
    tr_components = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    true_range = tr_components.max(axis=1)
    atr_14 = true_range.rolling(window=14, min_periods=14).mean()
    data["atr_14"] = _safe_divide(atr_14, close)

    vol_ma = volume.rolling(window=20, min_periods=20).mean()
    data["vol_ma_ratio"] = _safe_divide(volume, vol_ma) - 1.0

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna().reset_index(drop=True)

    ordered_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        *INDICATOR_COLUMNS,
    ]

    return data[ordered_columns]
