"""Multi-timeframe candle data for NSE.

Dhan natively serves 1/5/15/25/60-minute and daily candles, so:
    5m, 15m, 1h, 1d  -> fetched directly
    30m              -> resampled from 15m
    2h, 3h           -> resampled from 60m
Resampling is anchored to the 09:15 IST market open.
"""

from __future__ import annotations

from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from .dhan_client import DhanClient

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
OPEN_MIN = 9 * 60 + 15    # minutes from midnight
CLOSE_MIN = 15 * 60 + 30

# name -> (source interval fetched from Dhan, resample target minutes, calendar days back)
TIMEFRAMES: dict[str, dict] = {
    "1m":  {"interval": 1,  "resample": None, "days_back": 10},
    "5m":  {"interval": 5,  "resample": None, "days_back": 20},
    "15m": {"interval": 15, "resample": None, "days_back": 45},
    "30m": {"interval": 15, "resample": 30,   "days_back": 75},
    "1h":  {"interval": 60, "resample": None, "days_back": 160},
    "2h":  {"interval": 60, "resample": 120,  "days_back": 300},
    "3h":  {"interval": 60, "resample": 180,  "days_back": 440},
    "1d":  {"interval": None, "resample": None, "days_back": 1500},
}


def now_ist() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)


def is_market_open(ts: datetime | None = None) -> bool:
    ts = ts or now_ist()
    return ts.weekday() < 5 and MARKET_OPEN <= ts.time() < MARKET_CLOSE


def resample_ohlcv(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Resample intraday candles so that bins align to 09:15 IST."""
    offset_min = OPEN_MIN % minutes
    out = (
        df.resample(f"{minutes}min", label="left", closed="left", offset=f"{offset_min}min")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .dropna(subset=["open", "close"])
    )
    return out


def drop_partial_last_bar(df: pd.DataFrame, tf_name: str) -> pd.DataFrame:
    """Only fully-closed candles should feed Kronos and breakout checks."""
    if df.empty:
        return df
    now = now_ist()
    last_start = df.index[-1].to_pydatetime()
    if tf_name == "1d":
        # A today-dated daily bar cannot be complete before the closing bell,
        # including on reviewed special sessions that fall on a weekend.  Do
        # not rely on the legacy weekday-only market-open helper here.
        if last_start.date() == now.date() and now.time() < MARKET_CLOSE:
            return df.iloc[:-1]
        return df
    minutes = _tf_minutes(tf_name)
    bar_end = last_start + timedelta(minutes=minutes)
    session_end = last_start.replace(hour=15, minute=30, second=0, microsecond=0)
    if min(bar_end, session_end) > now:
        return df.iloc[:-1]
    return df


def _tf_minutes(tf_name: str) -> int:
    spec = TIMEFRAMES[tf_name]
    return spec["resample"] or spec["interval"]


def fetch_timeframe(
    client: DhanClient,
    security_id: str,
    tf_name: str,
    exchange_segment: str = "NSE_EQ",
    instrument: str = "EQUITY",
    days_back: int | None = None,
) -> pd.DataFrame:
    spec = TIMEFRAMES[tf_name]
    days = days_back or spec["days_back"]
    if tf_name == "1d":
        df = client.daily_history(security_id, days, exchange_segment, instrument)
    else:
        df = client.intraday_history(
            security_id, spec["interval"], days, exchange_segment, instrument
        )
        if spec["resample"]:
            df = resample_ohlcv(df, spec["resample"])
    df = drop_partial_last_bar(df, tf_name)
    # Kronos also takes turnover ('amount'); approximate it as close * volume.
    if not df.empty:
        df = df.copy()
        df["amount"] = df["close"] * df["volume"]
    return df


def fetch_all_timeframes(
    client: DhanClient,
    security_id: str,
    tf_names: list[str],
    exchange_segment: str = "NSE_EQ",
    instrument: str = "EQUITY",
) -> dict[str, pd.DataFrame]:
    out = {}
    for tf in tf_names:
        out[tf] = fetch_timeframe(client, security_id, tf, exchange_segment, instrument)
    return out


# ----------------------------------------------------------------------
# Future timestamps for Kronos' y_timestamp — must follow the session grid.
# ----------------------------------------------------------------------
def _session_bar_starts(minutes: int) -> list[int]:
    starts, t = [], OPEN_MIN
    while t < CLOSE_MIN:
        starts.append(t)
        t += minutes
    return starts


def _next_weekday(d: datetime) -> datetime:
    d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def future_timestamps(last_ts: pd.Timestamp, tf_name: str, n: int) -> pd.Series:
    """Generate the next n bar-start timestamps after last_ts for a timeframe."""
    last = last_ts.to_pydatetime()
    out: list[datetime] = []
    if tf_name == "1d":
        cur = last
        while len(out) < n:
            cur = _next_weekday(cur)
            out.append(cur)
        return pd.Series(pd.to_datetime(out))

    minutes = _tf_minutes(tf_name)
    grid = _session_bar_starts(minutes)
    cur = last
    while len(out) < n:
        cur_min = cur.hour * 60 + cur.minute
        later = [g for g in grid if g > cur_min]
        if later:
            nxt = later[0]
            cur = cur.replace(hour=nxt // 60, minute=nxt % 60, second=0, microsecond=0)
        else:
            cur = _next_weekday(cur).replace(
                hour=grid[0] // 60, minute=grid[0] % 60, second=0, microsecond=0
            )
        out.append(cur)
    return pd.Series(pd.to_datetime(out))
