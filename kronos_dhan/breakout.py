"""Breakout detection: price closes above a resistance level on rising volume."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .levels import Level


@dataclass
class Breakout:
    level: Level
    close: float
    volume_ratio: float
    bar_time: pd.Timestamp

    def __repr__(self) -> str:
        return (
            f"Breakout(level={self.level.price:.2f}, close={self.close:.2f}, "
            f"vol_x={self.volume_ratio:.2f}, at={self.bar_time})"
        )


def detect_breakout(
    df: pd.DataFrame,
    levels: list[Level],
    within_bars: int = 3,
    buffer_pct: float = 0.05,
    volume_multiplier: float = 1.5,
    volume_avg_period: int = 20,
) -> Breakout | None:
    """Check the last closed candle of the trigger timeframe for a resistance breakout.

    Conditions:
    - some level L satisfied: close[N bars ago] <= L, last close > L * (1 + buffer)
      (i.e., L was resistance a moment ago and price has now closed above it)
    - last candle volume >= volume_multiplier * avg volume of the prior bars
    """
    need = max(within_bars + 1, volume_avg_period + 1)
    if df is None or len(df) < need or not levels:
        return None

    last = df.iloc[-1]
    ref_close = float(df["close"].iloc[-(within_bars + 1)])
    last_close = float(last["close"])

    vol_window = df["volume"].iloc[-(volume_avg_period + 1) : -1]
    vol_avg = float(vol_window.mean())
    vol_ratio = float(last["volume"]) / vol_avg if vol_avg > 0 else 0.0

    broken = [
        lv
        for lv in levels
        if ref_close <= lv.price and last_close > lv.price * (1 + buffer_pct / 100.0)
    ]
    if not broken:
        return None
    if vol_ratio < volume_multiplier:
        return None

    level = max(broken, key=lambda lv: lv.price)  # the highest level just cleared
    return Breakout(level=level, close=last_close, volume_ratio=vol_ratio, bar_time=df.index[-1])
