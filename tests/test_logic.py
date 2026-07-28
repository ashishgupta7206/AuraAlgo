"""Offline sanity tests for resampling, S/R levels, breakout and timestamp logic.

Run:  python tests/test_logic.py   (no Dhan credentials / torch needed)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.breakout import detect_breakout
from kronos_dhan.data import future_timestamps, resample_ohlcv
from kronos_dhan.levels import Level, build_levels, cluster_levels, find_pivot_prices, nearest_levels

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


# ----------------------------------------------------------------------
# 1. Resampling anchored to 09:15
# ----------------------------------------------------------------------
idx = pd.date_range("2026-07-20 09:15", "2026-07-20 15:14", freq="15min")  # one session of 15m bars
n = len(idx)
rng = np.random.default_rng(7)
close = 100 + np.cumsum(rng.normal(0, 0.3, n))
df15 = pd.DataFrame(
    {
        "open": close - 0.1,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": rng.integers(1000, 5000, n),
    },
    index=idx,
)

df30 = resample_ohlcv(df15, 30)
check("30m bins start at 09:15", df30.index[0].strftime("%H:%M") == "09:15", f"got {df30.index[0]}")
check("30m second bin is 09:45", df30.index[1].strftime("%H:%M") == "09:45", f"got {df30.index[1]}")

df120 = resample_ohlcv(df15, 120)
check("2h bins start at 09:15", df120.index[0].strftime("%H:%M") == "09:15", f"got {df120.index[0]}")
check("2h second bin is 11:15", df120.index[1].strftime("%H:%M") == "11:15", f"got {df120.index[1]}")

df180 = resample_ohlcv(df15, 180)
check("3h bins start at 09:15", df180.index[0].strftime("%H:%M") == "09:15", f"got {df180.index[0]}")

first_2h = df15.loc["2026-07-20 09:15":"2026-07-20 11:14"]
check(
    "2h OHLCV aggregation correct",
    df120.iloc[0]["high"] == first_2h["high"].max()
    and df120.iloc[0]["open"] == first_2h["open"].iloc[0]
    and df120.iloc[0]["volume"] == first_2h["volume"].sum(),
)

# ----------------------------------------------------------------------
# 2. Future timestamps follow the session grid
# ----------------------------------------------------------------------
ts = future_timestamps(pd.Timestamp("2026-07-24 15:15"), "15m", 3)  # Friday 15:15 = last 15m bar
check(
    "15m: after Fri 15:15 -> Mon 09:15,09:30,09:45",
    list(ts.dt.strftime("%a %H:%M")) == ["Mon 09:15", "Mon 09:30", "Mon 09:45"],
    f"got {list(ts.dt.strftime('%a %H:%M'))}",
)

ts = future_timestamps(pd.Timestamp("2026-07-20 11:15"), "2h", 3)  # Monday 11:15
# 2h session grid is 09:15/11:15/13:15 + a short 15:15 bar (session ends 15:30),
# matching what resampling of Dhan 60m data produces.
check(
    "2h: after Mon 11:15 -> 13:15, 15:15, Tue 09:15",
    list(ts.dt.strftime("%a %H:%M")) == ["Mon 13:15", "Mon 15:15", "Tue 09:15"],
    f"got {list(ts.dt.strftime('%a %H:%M'))}",
)

ts = future_timestamps(pd.Timestamp("2026-07-23"), "1d", 3)  # Thursday
check(
    "1d: after Thu -> Fri, Mon, Tue",
    list(ts.dt.strftime("%a")) == ["Fri", "Mon", "Tue"],
    f"got {list(ts.dt.strftime('%a'))}",
)

# ----------------------------------------------------------------------
# 3. Pivots + clustering
# ----------------------------------------------------------------------
n = 200
base = np.full(n, 100.0)
# oscillate between support ~98 and resistance ~104, touching each several times
wave = 3 * np.sin(np.arange(n) / 6.0)
close = base + wave + rng.normal(0, 0.15, n)
piv_df = pd.DataFrame(
    {
        "open": close,
        "high": close + 0.8,
        "low": close - 0.8,
        "close": close,
        "volume": rng.integers(1000, 3000, n),
    },
    index=pd.date_range("2026-06-01 09:15", periods=n, freq="15min"),
)
pivots = find_pivot_prices(piv_df, window=5)
check("pivots detected on oscillating series", len(pivots) >= 6, f"got {len(pivots)}")

levels = cluster_levels([(p, "15m") for p in pivots], tol_pct=1.0, min_touches=2)
check("pivots cluster into a few levels", 1 <= len(levels) <= 6, f"got {len(levels)}")

res_levels = [lv for lv in levels if lv.price > 102]
sup_levels = [lv for lv in levels if lv.price < 99]
check("resistance cluster near 104 found", any(103 < lv.price < 106 for lv in res_levels),
      f"levels={[round(l.price, 2) for l in levels]}")
check("support cluster near 98 found", any(96 < lv.price < 99 for lv in sup_levels))

sup, res = nearest_levels(levels, 100.0)
check("nearest support below / resistance above", sup is not None and res is not None
      and sup.price < 100 < res.price)

# ----------------------------------------------------------------------
# 4. Breakout detection
# ----------------------------------------------------------------------
n = 60
flat = 100 + rng.normal(0, 0.2, n)
bo_close = np.concatenate([flat[:-1], [103.0]])          # last candle closes above 102 resistance
volume = np.full(n, 1000.0)
volume[-1] = 2500.0                                       # 2.5x volume surge
bo_df = pd.DataFrame(
    {
        "open": bo_close - 0.2,
        "high": bo_close + 0.3,
        "low": bo_close - 0.3,
        "close": bo_close,
        "volume": volume,
    },
    index=pd.date_range("2026-07-20 09:15", periods=n, freq="15min"),
)
resistance = [Level(price=102.0, touches=3, timeframes={"15m"})]

bo = detect_breakout(bo_df, resistance, within_bars=3, buffer_pct=0.05,
                     volume_multiplier=1.5, volume_avg_period=20)
check("breakout detected (close>level, 2.5x volume)", bo is not None,
      f"got {bo}")

bo_df_lowvol = bo_df.copy()
bo_df_lowvol.loc[bo_df_lowvol.index[-1], "volume"] = 1100.0
bo2 = detect_breakout(bo_df_lowvol, resistance, within_bars=3, buffer_pct=0.05,
                      volume_multiplier=1.5, volume_avg_period=20)
check("no breakout without volume surge", bo2 is None, f"got {bo2}")

no_break_df = bo_df.copy()
no_break_df.loc[no_break_df.index[-1], "close"] = 101.0   # never crosses the level
bo3 = detect_breakout(no_break_df, resistance, within_bars=3, buffer_pct=0.05,
                      volume_multiplier=1.5, volume_avg_period=20)
check("no breakout when close below level", bo3 is None, f"got {bo3}")

old_break_df = bo_df.copy()  # broke out long ago: ref close already above level
old_break_df["close"] = 103.5
old_break_df["high"] = 104.0
old_break_df["low"] = 103.0
bo4 = detect_breakout(old_break_df, resistance, within_bars=3, buffer_pct=0.05,
                      volume_multiplier=1.5, volume_avg_period=20)
check("stale breakout (already above N bars ago) ignored", bo4 is None, f"got {bo4}")

# ----------------------------------------------------------------------
# 5. build_levels merges timeframes
# ----------------------------------------------------------------------
merged = build_levels({"15m": piv_df, "1h": resample_ohlcv(piv_df, 60)},
                      ["15m", "1h"], 5, 1.0, 2, 300)
check("build_levels merges multiple timeframes", len(merged) >= 1, f"got {len(merged)}")

# ----------------------------------------------------------------------
print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("All logic tests passed.")
