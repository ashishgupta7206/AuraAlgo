"""Offline test of the Kronos-PRIMARY strategy mode (no torch/Dhan needed).

A FakeForecaster with partial foresight stands in for Kronos; synthetic
drifting symbols verify: composite scoring + vol normalization, ranking
(strong-drift symbol outscores weak one), ATR trade plans, kronos-mode
backtest event mining, and ML-gate compatibility with breakout=None.

Run:  python tests/test_kronos_mode.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

import kronos_dhan.backtest as bt_mod
from kronos_dhan.kronos_model import Forecast
from kronos_dhan.kronos_strategy import KronosScorer, atr_trade_plan
from kronos_dhan.ml.features import FeatureContext, extract_features

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


rng = np.random.default_rng(21)


def session_index(days, start="2025-10-01"):
    out = []
    for d in pd.bdate_range(start, periods=days):
        for k in range(25):
            out.append(d + pd.Timedelta(minutes=9 * 60 + 15 + 15 * k))
    return pd.DatetimeIndex(out)


def drift_symbol(seed, drift_bp_per_bar):
    r = np.random.default_rng(seed)
    idx = session_index(160)
    n = len(idx)
    rets = drift_bp_per_bar / 1e4 + r.normal(0, 0.0015, n)
    close = 400 * np.exp(np.cumsum(rets))
    return pd.DataFrame({
        "open": close * (1 - r.uniform(0, 0.001, n)),
        "high": close * (1 + r.uniform(0.0005, 0.002, n)),
        "low": close * (1 - r.uniform(0.0005, 0.002, n)),
        "close": close,
        "volume": r.uniform(900, 1500, n),
    }, index=idx)


DATA = {"UPS": drift_symbol(1, +1.2), "FLT": drift_symbol(2, 0.0), "DWN": drift_symbol(3, -1.2)}
SYMS = {"UPS": "1", "FLT": "2", "DWN": "3"}


class FakeForecaster:
    """Foresight-with-noise stand-in for Kronos (tests plumbing, not alpha)."""

    def __init__(self, full_frames_by_tf: dict[str, dict[str, pd.DataFrame]]):
        self.frames = full_frames_by_tf  # tf -> {approx: full frame} matched by last ts
        self.r = np.random.default_rng(7)

    def forecast(self, df: pd.DataFrame, tf_name: str, pred_len: int):
        last_close = float(df["close"].iloc[-1])
        # find the full series this slice came from, peek pred_len bars ahead
        future_move = None
        for full in self.frames.get(tf_name, {}).values():
            pos = full.index.get_indexer([df.index[-1]])
            if pos[0] != -1 and abs(float(full["close"].iloc[pos[0]]) - last_close) < 1e-6:
                j = min(pos[0] + pred_len, len(full) - 1)
                future_move = (float(full["close"].iloc[j]) / last_close - 1) * 100
                break
        if future_move is None:
            future_move = 0.0
        exp = 0.6 * future_move + self.r.normal(0, 0.05)
        return Forecast(
            tf=tf_name, last_close=last_close, pred=pd.DataFrame(),
            exp_move_pct=exp,
            pred_high=last_close * (1 + abs(exp) / 100 + 0.002),
            pred_low=last_close * (1 - 0.002),
        )


class FakeClient:
    def intraday_history(self, sec_id, interval, days_back, *a, **kw):
        sym = {v: k for k, v in SYMS.items()}[str(sec_id)]
        df = DATA[sym]
        if interval == 15:
            return df
        off = (9 * 60 + 15) % interval
        return (df.resample(f"{interval}min", label="left", closed="left", offset=f"{off}min")
                  .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                       close=("close", "last"), volume=("volume", "sum"))
                  .dropna(subset=["open", "close"]))

    def daily_history(self, sec_id, days_back, *a, **kw):
        sym = {v: k for k, v in SYMS.items()}[str(sec_id)]
        df = DATA[sym]
        return (df.groupby(df.index.normalize())
                  .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                       close=("close", "last"), volume=("volume", "sum")))


cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml", encoding="utf-8"))
cfg["strategy"]["mode"] = "kronos"
cfg["strategy"]["min_score"] = 0.10
cfg["strategy"]["min_consensus"] = 0.60

fake_client = FakeClient()
frames_by_tf = {
    tf: {s: (fake_client.intraday_history(i, {"15m": 15, "1h": 60}[tf], 0) if tf != "1d"
             else fake_client.daily_history(i, 0))
         for s, i in SYMS.items()}
    for tf in ("15m", "1h", "1d")
}
forecaster = FakeForecaster(frames_by_tf)

# ----------------------------------------------------------------------
# 1. Composite scoring + ranking (averaged over many decision points —
#    a single timestamp's score is one noisy sample, ranking is statistical)
# ----------------------------------------------------------------------
scorer = KronosScorer(cfg)
mean_scores, mean_cons = {}, {}
for sym, sid in SYMS.items():
    data = {tf: frames_by_tf[tf][sym] for tf in ("15m", "1h", "1d")}
    comps = []
    for cut in range(40, 400, 15):  # 24 historical decision points
        sliced = {"15m": data["15m"].iloc[:-cut],
                  "1h": data["1h"].iloc[:-max(cut // 4, 5)],
                  "1d": data["1d"].iloc[:-max(cut // 25, 2)]}
        fcs = {tf: forecaster.forecast(sliced[tf], tf, int(cfg["timeframes"][tf]["pred_len"]))
               for tf in sliced}
        c = scorer.composite(fcs, sliced)
        if c is not None:
            comps.append(c)
    check(f"composites built for {sym}", len(comps) >= 20, f"{len(comps)} samples")
    mean_scores[sym] = float(np.mean([c.score for c in comps]))
    mean_cons[sym] = float(np.mean([c.consensus for c in comps]))

check("ranking: mean score UPS > FLT > DWN",
      mean_scores["UPS"] > mean_scores["FLT"] > mean_scores["DWN"],
      f"UPS={mean_scores['UPS']:+.3f} FLT={mean_scores['FLT']:+.3f} DWN={mean_scores['DWN']:+.3f}")
check("consensus: UPS bullish, DWN bearish on average",
      mean_cons["UPS"] > 0.55 and mean_cons["DWN"] < 0.45,
      f"UPS={mean_cons['UPS']:.0%} DWN={mean_cons['DWN']:.0%}")

# ----------------------------------------------------------------------
# 2. ATR trade plan
# ----------------------------------------------------------------------
plan = atr_trade_plan(DATA["UPS"], 1.5, 2.0)
check("ATR plan geometry", plan is not None and plan[1] < plan[0] < plan[2], f"{plan}")

# ----------------------------------------------------------------------
# 3. Kronos-mode backtest mines labeled events with kr_* features
# ----------------------------------------------------------------------
tmp = Path(tempfile.mkdtemp(prefix="kd_krtest_"))
bt_mod.EVENTS_FILE = tmp / "events.parquet"
bt = bt_mod.BreakoutBacktester(cfg, fake_client, forecaster)
events = bt.run(SYMS, days_back=160, mode="kronos")
check("kronos backtest: events mined", len(events) >= 30, f"got {len(events)}")
if len(events):
    check("kronos backtest: kr_score feature present",
          "feat_kr_score" in events.columns and events["feat_kr_score"].notna().all())
    check("kronos backtest: breakout-mode flag = 0",
          (events["feat_is_breakout_mode"] == 0).all())
    counts = events["symbol"].value_counts()
    check("kronos backtest: event counts monotone with drift (UPS > FLT > DWN)",
          counts.get("UPS", 0) > counts.get("FLT", 0) > counts.get("DWN", 0),
          f"{dict(counts)}")
    up_ev = events[events["symbol"] == "UPS"]["net_r"].mean()
    up_total = events[events["symbol"] == "UPS"]["net_r"].sum()
    dn_total = events[events["symbol"] == "DWN"]["net_r"].sum()
    check("kronos backtest: UPS events profitable on average", up_ev > 0, f"{up_ev:+.3f}R")
    # Conditional EV need not be larger for UPS: the selector deliberately
    # admits only rare favourable windows in a down-trending series.  The
    # plumbing invariant is that the positive-drift symbol supplies more
    # profitable opportunity to the long-only book.
    check("kronos backtest: UPS contributes more net R than DWN", up_total > dn_total,
          f"UPS {up_total:+.3f}R vs DWN {dn_total:+.3f}R")

# ----------------------------------------------------------------------
# 4. Features work with breakout=None (ML-gate compatibility)
# ----------------------------------------------------------------------
sym_df = DATA["UPS"]
feats = extract_features(FeatureContext(
    df=sym_df, breakout=None, stop=float(sym_df["close"].iloc[-1]) * 0.99,
    target=float(sym_df["close"].iloc[-1]) * 1.02,
    htf=frames_by_tf["1h"]["UPS"], daily=frames_by_tf["1d"]["UPS"].iloc[:-1],
    kronos={"kr_score": 0.5, "kr_consensus": 1.0},
))
check("features: breakout=None -> level feats NaN, kr_* present",
      np.isnan(feats["level_touches"]) and feats["is_breakout_mode"] == 0.0
      and feats["kr_score"] == 0.5)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("Kronos-primary mode tests passed.")
