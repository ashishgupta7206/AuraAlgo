"""Leak-safe feature extraction at signal time.

Every feature is computed strictly from bars <= the event bar (information-set
discipline, arXiv:2512.12924). To add a feature: write a function taking a
FeatureContext and register it in FEATURES — training, backtesting and live
gating all read from this one registry.

Deliberately NO symbol-identity features (tiny per-symbol samples would let the
model memorize tickers); per-symbol performance lives in the report instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..breakout import Breakout

OPEN_MINUTES = 9 * 60 + 15


# ----------------------------------------------------------------------
# indicator helpers (all trailing / causal)
# ----------------------------------------------------------------------
def rsi(close: pd.Series, period: int = 14) -> float:
    if len(close) < period + 1:
        return np.nan
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] > 0 else np.inf
    return float(100 - 100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period).mean()


def _pct(a: float, b: float) -> float:
    return (a / b - 1.0) * 100.0 if b else np.nan


@dataclass
class FeatureContext:
    """Everything known at signal time. df slices must END at the event bar.

    breakout is None in Kronos-primary mode — level-geometry features become
    NaN (GBMs handle missing natively) and the mode itself is a learnable fact.
    """

    df: pd.DataFrame                  # trigger TF bars, last row = event bar
    breakout: Breakout | None
    stop: float
    target: float
    htf: pd.DataFrame | None = None   # 1h bars up to event time
    daily: pd.DataFrame | None = None # daily bars, STRICTLY before event day
    kronos: dict[str, float] = field(default_factory=dict)  # optional forecast features


# ----------------------------------------------------------------------
# feature functions
# ----------------------------------------------------------------------
def _returns(ctx: FeatureContext) -> dict:
    c = ctx.df["close"]
    out = {}
    for n in (1, 3, 6, 12):
        out[f"ret_{n}"] = _pct(c.iloc[-1], c.iloc[-1 - n]) if len(c) > n else np.nan
    return out


def _momentum(ctx: FeatureContext) -> dict:
    c = ctx.df["close"]
    a = atr(ctx.df, 14)
    a50 = a.rolling(50).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    return {
        "rsi_14": rsi(c),
        "natr_14": float(a.iloc[-1] / c.iloc[-1] * 100) if not math.isnan(a.iloc[-1]) else np.nan,
        "atr_ratio": float(a.iloc[-1] / a50.iloc[-1]) if a50.iloc[-1] and not math.isnan(a50.iloc[-1]) else np.nan,
        "dist_sma20_pct": _pct(c.iloc[-1], sma20.iloc[-1]),
        "dist_sma50_pct": _pct(c.iloc[-1], sma50.iloc[-1]) if len(c) >= 50 else np.nan,
        "sma20_slope_pct": _pct(sma20.iloc[-1], sma20.iloc[-6]) if len(c) >= 26 else np.nan,
    }


def _volatility_structure(ctx: FeatureContext) -> dict:
    c = ctx.df["close"]
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    a5 = atr(ctx.df, 5)
    a20 = atr(ctx.df, 20)
    hi20 = ctx.df["high"].rolling(20).max()
    lo20 = ctx.df["low"].rolling(20).min()
    return {
        "bb_width_pct": float(4 * std20.iloc[-1] / sma20.iloc[-1] * 100) if sma20.iloc[-1] else np.nan,
        "range_compression": float(a5.iloc[-1] / a20.iloc[-1]) if a20.iloc[-1] and not math.isnan(a20.iloc[-1]) else np.nan,
        "dist_high20_pct": _pct(c.iloc[-1], hi20.iloc[-2]) if len(c) >= 21 else np.nan,
        "dist_low20_pct": _pct(c.iloc[-1], lo20.iloc[-2]) if len(c) >= 21 else np.nan,
    }


def _volume(ctx: FeatureContext) -> dict:
    v = ctx.df["volume"]
    v_avg20 = v.iloc[-21:-1].mean()
    v_std20 = v.iloc[-21:-1].std()
    ma10 = v.rolling(10).mean()
    ma30 = v.rolling(30).mean()
    return {
        "vol_ratio": float(v.iloc[-1] / v_avg20) if v_avg20 else np.nan,
        "vol_z": float((v.iloc[-1] - v_avg20) / v_std20) if v_std20 else np.nan,
        "vol_trend": float(ma10.iloc[-1] / ma30.iloc[-1]) if ma30.iloc[-1] and not math.isnan(ma30.iloc[-1]) else np.nan,
    }


def _candle(ctx: FeatureContext) -> dict:
    bar = ctx.df.iloc[-1]
    rng = bar["high"] - bar["low"]
    return {
        "bar_range_pct": float(rng / bar["close"] * 100) if bar["close"] else np.nan,
        "body_frac": float((bar["close"] - bar["open"]) / rng) if rng else 0.0,
        "close_pos": float((bar["close"] - bar["low"]) / rng) if rng else 0.5,
    }


def _level_geometry(ctx: FeatureContext) -> dict:
    bo = ctx.breakout
    entry = float(ctx.df["close"].iloc[-1])
    out = {
        "level_touches": np.nan,
        "level_tf_count": np.nan,
        "break_excess_pct": np.nan,
        "breakout_vol_ratio": np.nan,
        "is_breakout_mode": float(bo is not None),
        "risk_pct": (entry - ctx.stop) / entry * 100.0 if entry else np.nan,
        "reward_risk": (ctx.target - entry) / max(entry - ctx.stop, 1e-9),
    }
    if bo is not None:
        out["level_touches"] = float(bo.level.touches)
        out["level_tf_count"] = float(len(bo.level.timeframes))
        out["break_excess_pct"] = _pct(bo.close, bo.level.price)
        out["breakout_vol_ratio"] = float(bo.volume_ratio)
    return out


def _session(ctx: FeatureContext) -> dict:
    """Time-of-day + VVG-style day-context features (arXiv:2605.11423)."""
    ts = ctx.df.index[-1]
    minutes = ts.hour * 60 + ts.minute - OPEN_MINUTES
    frac = minutes / (6.25 * 60)
    day = ts.normalize()
    today = ctx.df[ctx.df.index >= day]
    out = {
        "mins_since_open": float(minutes),
        "tod_sin": math.sin(2 * math.pi * frac),
        "tod_cos": math.cos(2 * math.pi * frac),
        "dow": float(ts.weekday()),
        "first30_ret_pct": np.nan,
        "gap_open_pct": np.nan,
        "opening_vol_ratio": np.nan,
    }
    if len(today):
        m30 = today[today.index < day + pd.Timedelta(minutes=30 + (OPEN_MINUTES))]
        first_bars = today.iloc[: max(1, len(m30))]
        out["first30_ret_pct"] = _pct(first_bars["close"].iloc[-1], first_bars["open"].iloc[0])
        # gap vs previous session close
        prev = ctx.df[ctx.df.index < day]
        if len(prev):
            out["gap_open_pct"] = _pct(today["open"].iloc[0], prev["close"].iloc[-1])
        # today's first-bar volume vs average first-bar volume of prior days
        by_day = ctx.df.groupby(ctx.df.index.normalize())["volume"].first()
        if len(by_day) > 5:
            base = by_day.iloc[-21:-1].mean()
            out["opening_vol_ratio"] = float(by_day.iloc[-1] / base) if base else np.nan
    return out


def _higher_tf(ctx: FeatureContext) -> dict:
    out = {"htf_ret_5": np.nan, "htf_rsi_14": np.nan, "htf_dist_sma20_pct": np.nan}
    if ctx.htf is not None and len(ctx.htf) >= 21:
        c = ctx.htf["close"]
        out["htf_ret_5"] = _pct(c.iloc[-1], c.iloc[-6])
        out["htf_rsi_14"] = rsi(c)
        out["htf_dist_sma20_pct"] = _pct(c.iloc[-1], c.rolling(20).mean().iloc[-1])
    return out


def _daily_context(ctx: FeatureContext) -> dict:
    out = {
        "d_ret_5": np.nan, "d_ret_20": np.nan, "d_natr_14": np.nan,
        "d_dist_sma50_pct": np.nan, "d_vol_ratio": np.nan, "d_rsi_14": np.nan,
        "d_pct_up_20": np.nan, "d_pct_up_63": np.nan,
    }
    d = ctx.daily
    if d is not None and len(d) >= 30:
        c = d["close"]
        out["d_ret_5"] = _pct(c.iloc[-1], c.iloc[-6])
        out["d_ret_20"] = _pct(c.iloc[-1], c.iloc[-21]) if len(c) >= 21 else np.nan
        a = atr(d, 14)
        out["d_natr_14"] = float(a.iloc[-1] / c.iloc[-1] * 100) if not math.isnan(a.iloc[-1]) else np.nan
        if len(c) >= 50:
            out["d_dist_sma50_pct"] = _pct(c.iloc[-1], c.rolling(50).mean().iloc[-1])
        v20 = d["volume"].iloc[-21:-1].mean()
        out["d_vol_ratio"] = float(d["volume"].iloc[-1] / v20) if v20 else np.nan
        out["d_rsi_14"] = rsi(c)
        # drift-regime features: fraction of up-days in trailing windows
        # (stock-specific drift regimes condition predictability, arXiv:2511.12490)
        up = (c.diff() > 0).astype(float)
        out["d_pct_up_20"] = float(up.iloc[-20:].mean())
        if len(c) >= 64:
            out["d_pct_up_63"] = float(up.iloc[-63:].mean())
    return out


def _kronos(ctx: FeatureContext) -> dict:
    # optional; keys already prefixed kr_ by the caller
    return dict(ctx.kronos)


FEATURES = [
    _returns,
    _momentum,
    _volatility_structure,
    _volume,
    _candle,
    _level_geometry,
    _session,
    _higher_tf,
    _daily_context,
    _kronos,
]

MIN_BARS = 60  # trigger-TF warmup needed before features are meaningful


def extract_features(ctx: FeatureContext) -> dict[str, float]:
    if len(ctx.df) < MIN_BARS:
        raise ValueError(f"need >= {MIN_BARS} bars for features, got {len(ctx.df)}")
    out: dict[str, float] = {}
    for fn in FEATURES:
        out.update(fn(ctx))
    return out
