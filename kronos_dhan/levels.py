"""Support/resistance detection: fractal pivots clustered into levels.

Method (standard algorithmic S/R):
1. Find pivot highs/lows — bars whose high (low) is the extreme of a
   (2*window+1)-bar neighborhood ("fractals").
2. Cluster pivots whose prices sit within cluster_tol_pct of each other.
3. A cluster with >= min_touches pivots becomes a level; more touches = stronger.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Level:
    price: float
    touches: int
    timeframes: set[str] = field(default_factory=set)

    def __repr__(self) -> str:
        tfs = ",".join(sorted(self.timeframes))
        return f"Level({self.price:.2f}, touches={self.touches}, tf={tfs})"


def find_pivot_prices(df: pd.DataFrame, window: int) -> list[float]:
    """Prices of confirmed pivot highs and lows (fractals)."""
    if len(df) < 2 * window + 1:
        return []
    size = 2 * window + 1
    hi = df["high"]
    lo = df["low"]
    is_ph = hi == hi.rolling(size, center=True).max()
    is_pl = lo == lo.rolling(size, center=True).min()
    return list(hi[is_ph.fillna(False)]) + list(lo[is_pl.fillna(False)])


def cluster_levels(
    pivot_prices: list[tuple[float, str]], tol_pct: float, min_touches: int
) -> list[Level]:
    """Greedy 1-D clustering of (price, timeframe) pivots sorted by price."""
    if not pivot_prices:
        return []
    pts = sorted(pivot_prices, key=lambda p: p[0])
    levels: list[Level] = []
    cluster: list[tuple[float, str]] = [pts[0]]

    def flush(cl: list[tuple[float, str]]):
        prices = [p for p, _ in cl]
        mean = sum(prices) / len(prices)
        levels.append(Level(price=mean, touches=len(cl), timeframes={tf for _, tf in cl}))

    for price, tf in pts[1:]:
        mean = sum(p for p, _ in cluster) / len(cluster)
        if abs(price - mean) / mean * 100.0 <= tol_pct:
            cluster.append((price, tf))
        else:
            flush(cluster)
            cluster = [(price, tf)]
    flush(cluster)
    return [lv for lv in levels if lv.touches >= min_touches]


def build_levels(
    data_by_tf: dict[str, pd.DataFrame],
    level_timeframes: list[str],
    pivot_window: int,
    cluster_tol_pct: float,
    min_touches: int,
    lookback_bars: int,
) -> list[Level]:
    """Merge pivots across the configured timeframes into one level list."""
    pivots: list[tuple[float, str]] = []
    for tf in level_timeframes:
        df = data_by_tf.get(tf)
        if df is None or df.empty:
            continue
        for price in find_pivot_prices(df.tail(lookback_bars), pivot_window):
            pivots.append((float(price), tf))
    return cluster_levels(pivots, cluster_tol_pct, min_touches)


def nearest_levels(levels: list[Level], price: float) -> tuple[Level | None, Level | None]:
    """(support below price, resistance above price)."""
    below = [lv for lv in levels if lv.price < price]
    above = [lv for lv in levels if lv.price > price]
    support = max(below, key=lambda lv: lv.price) if below else None
    resistance = min(above, key=lambda lv: lv.price) if above else None
    return support, resistance
