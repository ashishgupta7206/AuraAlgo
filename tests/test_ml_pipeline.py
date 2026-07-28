"""Offline end-to-end test of the FULL ML pipeline — no Dhan, no torch.

Builds a synthetic NSE-like market (session-gridded 15m bars) with PLANTED
structure: consolidation->breakout episodes whose success probability depends
on volume expansion and daily drift. Then runs, against a fake Dhan client:

    backtest (event mining, triple-barrier, costs)
      -> train (regimes + purged-CV meta-model + calibration + report)
        -> MLGate (live gating path)

and asserts the model actually LEARNED the planted pattern (OOS AUC).

Run:  python tests/test_ml_pipeline.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

import kronos_dhan.backtest as bt_mod
import kronos_dhan.ml.artifacts as art_mod
import kronos_dhan.ml.train as train_mod
from kronos_dhan.breakout import Breakout
from kronos_dhan.costs import CostModel
from kronos_dhan.levels import Level
from kronos_dhan.ml.features import FeatureContext, extract_features
from kronos_dhan.ml.labeling import triple_barrier_outcome
from kronos_dhan.ml_gate import MLGate

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


rng = np.random.default_rng(11)

# ----------------------------------------------------------------------
# 1. Unit checks: costs + triple barrier
# ----------------------------------------------------------------------
cm = CostModel()
# Rs 10k/side turnover: brokerage = min(Rs20, 0.03%) = Rs ~3/side; total ~Rs 17
cost = cm.round_trip_rupees(1000.0, 1010.0, 10)
check("cost model: sane round-trip cost", 10 < cost < 40, f"Rs {cost:.1f} on Rs ~20k turnover")

idx = pd.date_range("2026-01-05 09:15", periods=40, freq="15min")
base = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                     "volume": 1000.0}, index=idx)
df_t = base.copy(); df_t.iloc[5, df_t.columns.get_loc("high")] = 105.0
out = triple_barrier_outcome(df_t, 0, 100.0, 98.0, 104.0, 30, cm)
check("barrier: target hit", out.exit_reason == "target" and out.label == 1, f"{out}")

df_s = base.copy(); df_s.iloc[3, df_s.columns.get_loc("low")] = 97.0
out = triple_barrier_outcome(df_s, 0, 100.0, 98.0, 104.0, 30, cm)
check("barrier: stop hit -> loss", out.exit_reason == "stop" and out.label == 0
      and out.gross_r == -1.0, f"{out}")

df_b = base.copy()
df_b.iloc[4, df_b.columns.get_loc("low")] = 97.0
df_b.iloc[4, df_b.columns.get_loc("high")] = 105.0
out = triple_barrier_outcome(df_b, 0, 100.0, 98.0, 104.0, 30, cm)
check("barrier: both-in-bar -> conservative loss", out.exit_reason == "stop", f"{out}")

out = triple_barrier_outcome(base, 0, 100.0, 98.0, 104.0, 30, cm)
check("barrier: time exit", out.exit_reason == "time", f"{out}")

# ----------------------------------------------------------------------
# 2. Synthetic market with planted, learnable breakout structure
# ----------------------------------------------------------------------
def session_index(days: int, start="2025-06-02") -> pd.DatetimeIndex:
    days_idx = pd.bdate_range(start, periods=days)
    stamps = []
    for d in days_idx:
        for k in range(25):  # 09:15..15:15
            stamps.append(d + pd.Timedelta(minutes=9 * 60 + 15 + 15 * k))
    return pd.DatetimeIndex(stamps)


def make_symbol(seed: int, days: int = 250) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    idx = session_index(days)
    n = len(idx)
    price = 500.0 + seed * 10
    drift_regime = 0.0  # slow-moving daily drift; flips occasionally
    closes = np.empty(n); opens = np.empty(n); highs = np.empty(n)
    lows = np.empty(n); vols = np.empty(n)
    i = 0
    while i < n:
        if r.random() < 0.004:
            drift_regime = r.choice([-0.02, 0.0, 0.04])
        # occasionally plant a consolidation -> breakout episode
        if r.random() < 0.025 and i + 40 < n:
            level = price * (1 + r.uniform(0.001, 0.004))
            n_flat = r.integers(12, 20)
            for j in range(n_flat):                       # tight range under level
                o = price; c = price + r.normal(0, price * 0.0006)
                closes[i] = c; opens[i] = o
                highs[i] = min(max(o, c) + abs(r.normal(0, price * 0.0008)), level * 0.9995)
                lows[i] = min(o, c) - abs(r.normal(0, price * 0.001))
                vols[i] = r.uniform(900, 1100)
                price = c; i += 1
            # breakout bar
            vol_mult = r.uniform(1.6, 3.5)
            o = price; c = level * (1 + r.uniform(0.001, 0.003))
            closes[i] = c; opens[i] = o
            highs[i] = c * 1.001; lows[i] = o * 0.999; vols[i] = 1000 * vol_mult
            price = c; i += 1
            # PLANTED EDGE: success more likely with big volume + up drift
            # Make the planted relationship strong enough to remain learnable
            # after realistic next-bar entry and the INTRADAY session cap.
            p_win = 0.10 + 0.55 * (vol_mult > 2.4) + 0.30 * (drift_regime > 0.02)
            success = r.random() < p_win
            n_fut = int(r.integers(8, 15))
            risk = c - level * 0.995
            for j in range(min(n_fut, n - i)):
                step = (risk * 0.55 if success else -risk * 0.45) + r.normal(0, price * 0.0008)
                o = price; c2 = price + step
                closes[i] = c2; opens[i] = o
                highs[i] = max(o, c2) + abs(r.normal(0, price * 0.001))
                lows[i] = min(o, c2) - abs(r.normal(0, price * 0.001))
                vols[i] = r.uniform(950, 1400)
                price = c2; i += 1
            continue
        # normal bar
        o = price
        c = price * (1 + drift_regime / 2500 + r.normal(0, 0.0012))
        closes[i] = c; opens[i] = o
        highs[i] = max(o, c) + abs(r.normal(0, price * 0.001))
        lows[i] = min(o, c) - abs(r.normal(0, price * 0.001))
        vols[i] = r.uniform(850, 1250)
        price = c; i += 1
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": vols}, index=idx[:n])
    return df


SYMS = {"AAA": "1", "BBB": "2", "CCC": "3"}
DATA_15 = {s: make_symbol(10 + k) for k, s in enumerate(SYMS)}


class FakeClient:
    """Duck-typed DhanClient serving the synthetic market."""

    def intraday_history(self, sec_id, interval, days_back, *a, **kw):
        sym = {v: k for k, v in SYMS.items()}[str(sec_id)]
        df = DATA_15[sym]
        if interval == 15:
            return df
        rule = f"{interval}min"
        off = (9 * 60 + 15) % interval
        return (df.resample(rule, label="left", closed="left", offset=f"{off}min")
                  .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                       close=("close", "last"), volume=("volume", "sum"))
                  .dropna(subset=["open", "close"]))

    def daily_history(self, sec_id, days_back, *a, **kw):
        sym = {v: k for k, v in SYMS.items()}[str(sec_id)]
        df = DATA_15[sym]
        return (df.groupby(df.index.normalize())
                  .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                       close=("close", "last"), volume=("volume", "sum")))


# config: real config.yaml + dummy creds
cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml", encoding="utf-8"))
cfg["dhan_client_id"] = "test"
cfg["dhan_access_token"] = "test"
cfg["live_confirm"] = False
cfg["ml"]["min_train_events"] = 60
cfg["ml"]["cv_splits"] = 4

# redirect all pipeline outputs to a temp dir
tmp = Path(tempfile.mkdtemp(prefix="kd_mltest_"))
bt_mod.EVENTS_FILE = tmp / "events.parquet"
train_mod.EVENTS_FILE = tmp / "events.parquet"
art_mod.ARTIFACT_ROOT = tmp / "ml_artifacts"
art_mod.LATEST_FILE = art_mod.ARTIFACT_ROOT / "LATEST"

# ----------------------------------------------------------------------
# 3. Backtest on the synthetic market
# ----------------------------------------------------------------------
fake = FakeClient()
bt = bt_mod.BreakoutBacktester(cfg, fake)
events = bt.run(SYMS, days_back=250, use_kronos=False)
# >= 60: the min_reward_risk geometry floor (risk config) filters clipped-target
# events, so counts run lower than before the floor existed — by design.
check("backtest: mined enough events", len(events) >= 60, f"got {len(events)}")
if len(events):
    check("backtest: labels both classes",
          0.05 < events["label"].mean() < 0.95, f"win rate {events['label'].mean():.2f}")
    check("backtest: features present",
          sum(c.startswith("feat_") for c in events.columns) >= 35,
          f"{sum(c.startswith('feat_') for c in events.columns)} features")
    check("backtest: net_r below gross_r (costs applied)",
          (events["net_r"] < events["gross_r"] + 1e-9).all())
    # information-set check: no event feature should be NaN-free impossible... spot check monotonic time
    check("backtest: exit strictly after entry",
          (pd.to_datetime(events["exit_time"]) > pd.to_datetime(events["time"])).all())

# ----------------------------------------------------------------------
# 4. Train (regimes + meta-model + calibration + report + artifact)
# ----------------------------------------------------------------------
train_mod.train(cfg, fake, SYMS)
loaded = art_mod.load_latest()
check("train: artifact saved and loadable", loaded is not None)
meta, regime_model, _meta_info = loaded
m = meta.metrics
check("train: purged-CV AUC learns planted edge", (m.get("auc_oof") or 0) > 0.56,
      f"auc={m.get('auc_oof')}")
check("train: threshold in sane range", 0.25 <= m["threshold"] <= 0.75, f"{m['threshold']}")
check("train: gated EV >= base EV (OOF)",
      m["gated_avg_net_r"] is not None and m["gated_avg_net_r"] >= m["base_avg_net_r"] - 1e-9,
      f"gated {m['gated_avg_net_r']} vs base {m['base_avg_net_r']}")
report_path = art_mod.ARTIFACT_ROOT / art_mod.LATEST_FILE.read_text().strip() / "report.md"
rep = report_path.read_text(encoding="utf-8")
check("report: has per-stock and regime sections",
      "Which stocks it works on" in rep and "regime" in rep.lower())

# ----------------------------------------------------------------------
# 5. Live gate path
# ----------------------------------------------------------------------
gate = MLGate(cfg)
check("gate: enabled with artifact", gate.enabled)
sym_df = DATA_15["AAA"]
t = sym_df.index[-1]
lvl = Level(price=float(sym_df["close"].iloc[-1]) * 0.995, touches=3, timeframes={"15m"})
bo = Breakout(level=lvl, close=float(sym_df["close"].iloc[-1]), volume_ratio=2.2, bar_time=t)
daily = fake.daily_history("1", 250)
ctx = FeatureContext(
    df=sym_df, breakout=bo,
    stop=lvl.price * 0.995, target=bo.close + 2 * (bo.close - lvl.price * 0.995),
    htf=fake.intraday_history("1", 60, 200),
    daily=daily[daily.index.normalize() < t.normalize()],
)
gr = gate.evaluate(ctx)
check("gate: returns calibrated p in [0,1]", gr.p_win is not None and 0 <= gr.p_win <= 1, f"{gr}")
check("gate: size factor in [0.5, 1.0]", 0.5 <= gr.size_factor <= 1.0, f"{gr.size_factor}")

feats = extract_features(ctx)
check("features: drift-regime features present",
      "d_pct_up_63" in feats and 0 <= (feats["d_pct_up_63"] or 0) <= 1)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("Full ML pipeline test passed.")
