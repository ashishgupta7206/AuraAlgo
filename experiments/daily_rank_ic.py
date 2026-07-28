"""Daily-frequency Kronos ranking test — the model's OWN validated regime.

The Kronos paper evaluates daily RankIC across many names. This experiment
replicates that on NSE: every week, forecast the next 5 daily candles for a
~30-name liquid universe (batched), rank by vol-normalized expected move, and
measure:
  1. RankIC: Spearman corr(forecast rank, realized 5d return rank) per week
     -> mean IC, t-stat, hit rate
  2. Top-5 minus Bottom-5 equal-weight spread, gross and net of CNC delivery
     round-trip costs (~0.30%)
No strategy logic, no barriers — a pure "can it rank?" measurement.

Run:  .venv\\Scripts\\python -u experiments\\daily_rank_ic.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.data import future_timestamps
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.instruments import resolve_symbols
from kronos_dhan.kronos_model import KRONOS_COLS, KronosForecaster

UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "SBIN", "ICICIBANK", "AXISBANK",
    "KOTAKBANK", "LT", "ITC", "HINDUNILVR", "BHARTIARTL", "MARUTI",
    "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "HINDALCO", "ADANIENT",
    "ADANIPORTS", "BAJFINANCE", "SUNPHARMA", "CIPLA", "TITAN", "ASIANPAINT",
    "ULTRACEMCO", "NTPC", "POWERGRID", "ONGC", "COALINDIA", "WIPRO",
    "HCLTECH", "TECHM",
]
CONTEXT = 200          # daily bars fed to Kronos
PRED_LEN = 5           # forecast horizon (1 trading week)
STEP = 5               # decision every 5 trading days
# Realized-return horizons measured from the SAME weekly forecast. With a small
# IC, costs are the binding constraint — longer holds amortize the ~0.30% CNC
# round trip, so we ask which holding period (if any) makes the edge pay.
HORIZONS = [5, 10, 20, 40, 60]
YEARS_BACK = 1800       # calendar days of daily data
CNC_ROUND_TRIP_PCT = 0.30  # STT 0.1% x2 + stamp + txn + slippage (delivery)
TOP_K = 5

OUT_CSV = ROOT / "data_cache" / "daily_rank_ic_results.csv"


def main():
    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    print(f"resolving {len(UNIVERSE)} symbols...", flush=True)
    sec_ids = {}
    for sym in UNIVERSE:
        try:
            sec_ids.update(resolve_symbols([sym]))
        except Exception as e:
            print(f"  skip {sym}: {e}")
    print(f"universe: {len(sec_ids)} symbols", flush=True)

    frames: dict[str, pd.DataFrame] = {}
    for sym, sid in sec_ids.items():
        try:
            df = client.daily_history(sid, YEARS_BACK)
            if len(df) >= CONTEXT + PRED_LEN + 30:
                df = df.copy()
                df["amount"] = df["close"] * df["volume"]
                frames[sym] = df
            else:
                print(f"  {sym}: only {len(df)} daily bars, dropped")
        except Exception as e:
            print(f"  {sym}: fetch failed {e}")
    syms = sorted(frames)
    print(f"data ready: {len(syms)} symbols", flush=True)

    # common calendar: use RELIANCE's index as reference for decision dates
    ref = frames[syms[0]].index
    decision_positions = range(CONTEXT, len(ref) - PRED_LEN, STEP)
    decision_dates = [ref[i] for i in decision_positions]
    print(f"decision dates: {len(decision_dates)} (weekly, {decision_dates[0].date()} .. {decision_dates[-1].date()})", flush=True)

    forecaster = KronosForecaster(cfg["kronos"])
    forecaster._load()
    predictor = forecaster._predictor

    rows = []
    t0 = time.time()
    for di, dt in enumerate(decision_dates):
        batch_syms, dfl, xtl, ytl, last_closes, realized = [], [], [], [], [], []
        for sym in syms:
            df = frames[sym]
            pos = df.index.searchsorted(dt, side="right") - 1
            if pos < CONTEXT - 1 or pos + max(HORIZONS) >= len(df):
                continue
            x = df.iloc[pos - CONTEXT + 1 : pos + 1]
            if x["close"].isna().any() or (x["close"] <= 0).any():
                continue
            batch_syms.append(sym)
            dfl.append(x[KRONOS_COLS].reset_index(drop=True))
            xtl.append(pd.Series(x.index))
            ytl.append(future_timestamps(x.index[-1], "1d", PRED_LEN))
            last_closes.append(float(x["close"].iloc[-1]))
            c0 = float(df["close"].iloc[pos])
            realized.append({h: (float(df["close"].iloc[pos + h]) / c0 - 1.0) * 100
                             for h in HORIZONS})
        if len(batch_syms) < 10:
            continue
        try:
            preds = predictor.predict_batch(
                dfl, xtl, ytl, pred_len=PRED_LEN,
                T=1.0, top_p=0.9, sample_count=1, verbose=False,
            )
        except Exception as e:
            print(f"  batch failed @ {dt.date()} ({e}); falling back to singles", flush=True)
            preds = []
            for k in range(len(batch_syms)):
                p = predictor.predict(dfl[k], xtl[k], ytl[k], PRED_LEN, 1.0, 0, 0.9, 1, False)
                preds.append(p)
        for k, sym in enumerate(batch_syms):
            exp_move = (float(preds[k]["close"].mean()) / last_closes[k] - 1.0) * 100
            rows.append({"date": dt, "symbol": sym, "pred_pct": exp_move,
                         **{f"real_{h}d": realized[k][h] for h in HORIZONS}})
        if (di + 1) % 10 == 0 or di == len(decision_dates) - 1:
            el = time.time() - t0
            eta = el / (di + 1) * (len(decision_dates) - di - 1)
            print(f"  {di + 1}/{len(decision_dates)} dates | elapsed {el/60:.1f}m | eta {eta/60:.1f}m", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)
    print(f"\nsaved {len(res)} forecast/outcome pairs -> {OUT_CSV}", flush=True)

    # ---- evaluation ----------------------------------------------------
    def tstat(a):
        a = np.asarray(a)
        return a.mean() / (a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 2 else np.nan

    print("\n=========== KRONOS DAILY RANKING VERDICT ===========")
    print(f"universe: {res['symbol'].nunique()} names | decisions: {res['date'].nunique()}")
    print(f"\n{'hold':>5} {'RankIC':>9} {'t':>6} {'IC>0':>6} {'top-bot':>9} {'t':>6} "
          f"{'excess':>9} {'net/period':>11} {'net/yr':>8}")
    for h in HORIZONS:
        col = f"real_{h}d"
        ics, spreads, longs, univ = [], [], [], []
        for dt, g in res.groupby("date"):
            g = g.dropna(subset=[col])
            if len(g) < 10:
                continue
            ic = g["pred_pct"].corr(g[col], method="spearman")
            if not np.isnan(ic):
                ics.append(ic)
            gs = g.sort_values("pred_pct")
            spreads.append(gs.tail(TOP_K)[col].mean() - gs.head(TOP_K)[col].mean())
            longs.append(gs.tail(TOP_K)[col].mean())
            univ.append(g[col].mean())
        if len(ics) < 3:
            continue
        ics, spreads = np.array(ics), np.array(spreads)
        excess = np.array(longs).mean() - np.array(univ).mean()
        net = excess - CNC_ROUND_TRIP_PCT           # one round trip per holding period
        periods_per_year = 250 / h
        net_yr = net * periods_per_year
        print(f"{h:>4}d {ics.mean():>+9.4f} {tstat(ics):>+6.2f} {(ics>0).mean()*100:>5.0f}% "
              f"{spreads.mean():>+8.3f}% {tstat(spreads):>+6.2f} {excess:>+8.3f}% "
              f"{net:>+10.3f}% {net_yr:>+7.1f}%")
    print("\n(excess = long top-5 minus equal-weight universe, same period;")
    print(f" net = excess minus {CNC_ROUND_TRIP_PCT}% CNC round trip per rebalance)")
    print("===================================================")


if __name__ == "__main__":
    main()
