"""Historical breakout-event backtester.

Replays the trigger timeframe bar by bar using EXACTLY the same level-building
and breakout-detection code as the live scanner, with strict information-set
discipline:
- levels are built only from pivots CONFIRMED before the event bar
  (a pivot needs `window` bars on each side, so it becomes known `window`
  bars after it forms);
- features come from bars <= the event bar; daily features exclude event day;
- outcomes come from the triple-barrier walk strictly after the event bar,
  NET of transaction costs.

Kronos forecasts are optional (``use_kronos``): they are computed only at event
bars (not every bar) and become extra `kr_*` features for the meta-model.

Events are appended to data_cache/events.parquet (deduped on symbol+time).
"""

from __future__ import annotations

import bisect

import numpy as np
import pandas as pd

from .breakout import detect_breakout
from .config import CACHE_DIR
from .costs import CostModel
from .data import TIMEFRAMES, fetch_timeframe
from .dhan_client import DhanClient
from .levels import Level, cluster_levels, nearest_levels
from .ml.features import MIN_BARS, FeatureContext, extract_features
from .ml.labeling import triple_barrier_outcome

BACKTEST_SCHEMA_VERSION = 2
EVENTS_FILE = CACHE_DIR / "events_v2.parquet"


def _bar_end(timestamp: pd.Timestamp, timeframe: str) -> pd.Timestamp:
    """When a bar stamped by its start time actually becomes observable."""
    timestamp = pd.Timestamp(timestamp)
    if timeframe == "1d":
        return timestamp.normalize() + pd.Timedelta(hours=15, minutes=30)
    spec = TIMEFRAMES[timeframe]
    minutes = int(spec["resample"] or spec["interval"])
    return min(
        timestamp + pd.Timedelta(minutes=minutes),
        timestamp.normalize() + pd.Timedelta(hours=15, minutes=30),
    )


def _closed_slice(
    frame: pd.DataFrame, timeframe: str, decision_time: pd.Timestamp
) -> pd.DataFrame:
    """Bars whose *end*, not start, is no later than the decision."""
    if frame.empty:
        return frame
    if timeframe == "1d":
        return frame[frame.index.normalize() < decision_time.normalize()]
    spec = TIMEFRAMES[timeframe]
    minutes = int(spec["resample"] or spec["interval"])
    ends = frame.index + pd.Timedelta(minutes=minutes)
    session_ends = frame.index.normalize() + pd.Timedelta(hours=15, minutes=30)
    ends = pd.DatetimeIndex(
        np.minimum(ends.to_numpy(dtype="datetime64[ns]"),
                   session_ends.to_numpy(dtype="datetime64[ns]"))
    )
    return frame[ends <= decision_time]


def _intraday_holding_bars(
    frame: pd.DataFrame, event_pos: int, configured_max: int, product_type: str
) -> int:
    """Prevent an INTRADAY backtest position from crossing a session boundary."""
    if str(product_type).upper() != "INTRADAY":
        return configured_max
    event_day = frame.index[event_pos].normalize()
    future = frame.index[event_pos + 1 : event_pos + configured_max + 1]
    same_session = int((future.normalize() == event_day).sum())
    return min(configured_max, same_session)


def _confirmed_pivots(df: pd.DataFrame, window: int) -> tuple[list[pd.Timestamp], list[float]]:
    """All fractal pivots with the time at which each became KNOWN
    (= window bars after the pivot bar). Returns (confirm_times, prices) sorted."""
    size = 2 * window + 1
    if len(df) < size:
        return [], []
    hi, lo = df["high"], df["low"]
    is_ph = (hi == hi.rolling(size, center=True).max()).fillna(False)
    is_pl = (lo == lo.rolling(size, center=True).min()).fillna(False)
    items: list[tuple[pd.Timestamp, float]] = []
    idx = df.index
    for pos in np.where(is_ph.values)[0]:
        if pos + window < len(idx):
            items.append((idx[pos + window], float(hi.iloc[pos])))
    for pos in np.where(is_pl.values)[0]:
        if pos + window < len(idx):
            items.append((idx[pos + window], float(lo.iloc[pos])))
    items.sort(key=lambda x: x[0])
    return [t for t, _ in items], [p for _, p in items]


class BreakoutBacktester:
    def __init__(self, cfg: dict, client: DhanClient, forecaster=None):
        self.cfg = cfg
        self.client = client
        self.forecaster = forecaster  # KronosForecaster, only if use_kronos
        self.cost_model = CostModel.from_cfg(cfg.get("costs"))
        self.lvl = cfg["levels"]
        self.br = cfg["breakout"]
        self.ml = cfg["ml"]

    # ------------------------------------------------------------------
    def run(self, sec_ids: dict[str, str], days_back: int, use_kronos: bool = False,
            mode: str = "breakout") -> pd.DataFrame:
        all_rows: list[dict] = []
        for symbol, sec_id in sec_ids.items():
            print(f"\n[{symbol}] backtesting ({mode})...")
            try:
                if mode == "kronos":
                    rows = self.run_symbol_kronos(symbol, sec_id, days_back)
                else:
                    rows = self.run_symbol(symbol, sec_id, days_back, use_kronos)
            except Exception as e:
                print(f"    error: {e}")
                continue
            print(f"    {len(rows)} events")
            all_rows.extend(rows)
        events = pd.DataFrame(all_rows)
        if len(events):
            events = self._store(events)
        return events

    # ------------------------------------------------------------------
    def run_symbol_kronos(self, symbol: str, sec_id: str, days_back: int) -> list[dict]:
        """Kronos-primary event mining: at fixed decision times each session,
        run multi-TF forecasts on history-to-date, score the composite, and
        record an event whenever it clears the strategy thresholds.

        Compute-bound (each decision = several Kronos forecasts): keep
        `strategy.backtest_timeframes` small and days_back modest on CPU.
        """
        from .kronos_strategy import KronosScorer, atr_trade_plan

        if self.forecaster is None:
            raise RuntimeError("kronos-mode backtest needs a forecaster (KronosForecaster)")
        cfg = self.cfg
        strat = cfg.get("strategy") or {}
        tfs = strat.get("backtest_timeframes") or ["15m", "1h", "1d"]
        trigger_tf = cfg["breakout"]["trigger_timeframe"]
        seg, ins = cfg["exchange_segment"], cfg["instrument"]
        decision_minutes = strat.get("decision_times") or [11 * 60 + 15, 14 * 60 + 15]

        frames: dict[str, pd.DataFrame] = {}
        for tf in sorted(set(tfs + [trigger_tf, "1d"])):
            frames[tf] = fetch_timeframe(
                self.client, sec_id, tf, seg, ins,
                days_back=days_back if tf != "1d" else None,
            )
        df = frames[trigger_tf]
        if len(df) < 200:
            raise RuntimeError(f"not enough {trigger_tf} history ({len(df)} bars)")

        scorer = KronosScorer(cfg)
        min_score = float(strat.get("min_score", 0.30))
        min_consensus = float(strat.get("min_consensus", 0.70))
        max_bars = int(self.ml["max_holding_bars"])
        risk_cfg = cfg["risk"]
        rows: list[dict] = []

        decision_pos = [
            i for i, ts in enumerate(df.index)
            if (ts.hour * 60 + ts.minute) in decision_minutes and i >= MIN_BARS
        ]
        for i in decision_pos:
            t = df.index[i]
            decision_time = _bar_end(t, trigger_tf)
            slices = {
                tf: _closed_slice(f, tf, decision_time)
                for tf, f in frames.items()
            }

            forecasts = {}
            for tf in tfs:
                sl = slices.get(tf)
                if sl is None or len(sl) < 60:
                    continue
                forecasts[tf] = self.forecaster.forecast(
                    sl, tf, int(cfg["timeframes"][tf]["pred_len"])
                )
            comp = scorer.composite(forecasts, slices)
            if comp is None or comp.score < min_score or comp.consensus < min_consensus:
                continue

            plan = atr_trade_plan(
                df.iloc[: i + 1],
                float(strat.get("atr_stop_mult", 1.5)),
                float(risk_cfg["target_r_multiple"]),
            )
            if plan is None:
                continue
            _, stop, _ = plan
            if i + 1 >= len(df):
                continue
            entry = float(df["open"].iloc[i + 1])
            if entry <= stop:
                continue
            target = entry + float(risk_cfg["target_r_multiple"]) * (entry - stop)
            event_max_bars = _intraday_holding_bars(
                df, i, max_bars, risk_cfg.get("product_type", "INTRADAY")
            )
            if event_max_bars < 1:
                continue
            outcome = triple_barrier_outcome(
                df, i, entry, stop, target, event_max_bars, self.cost_model, 1
            )
            if outcome is None:
                continue

            fc_trig = forecasts.get(trigger_tf)
            ctx = FeatureContext(
                df=df.iloc[: i + 1], breakout=None, stop=stop, target=target,
                htf=slices.get("1h"), daily=slices["1d"],
                kronos={
                    "kr_score": comp.score,
                    "kr_consensus": comp.consensus,
                    "kr_exp_trigger": fc_trig.exp_move_pct if fc_trig else float("nan"),
                },
            )
            try:
                feats = extract_features(ctx)
            except ValueError:
                continue
            rows.append({
                "symbol": symbol, "time": t,
                "backtest_schema_version": BACKTEST_SCHEMA_VERSION,
                "decision_time": decision_time,
                "entry_time": df.index[i + 1],
                "entry": round(entry, 2), "stop": round(stop, 2), "target": round(target, 2),
                "level": float("nan"),
                "label": outcome.label, "gross_r": outcome.gross_r, "net_r": outcome.net_r,
                "bars_held": outcome.bars_held, "exit_reason": outcome.exit_reason,
                "exit_time": outcome.exit_time,
                **{f"feat_{k}": v for k, v in feats.items()},
            })
        return rows

    def _store(self, new: pd.DataFrame) -> pd.DataFrame:
        if EVENTS_FILE.exists():
            try:
                old = pd.read_parquet(EVENTS_FILE)
                new = pd.concat([old, new], ignore_index=True)
            except Exception:
                pass
        new["time"] = pd.to_datetime(new["time"])
        new = new.drop_duplicates(subset=["symbol", "time"], keep="last").sort_values("time")
        try:
            new.to_parquet(EVENTS_FILE, index=False)
        except Exception:  # parquet unavailable -> CSV fallback
            new.to_csv(EVENTS_FILE.with_suffix(".csv"), index=False)
        print(f"\nevents dataset: {len(new)} rows -> {EVENTS_FILE}")
        return new

    # ------------------------------------------------------------------
    def run_symbol(
        self, symbol: str, sec_id: str, days_back: int, use_kronos: bool
    ) -> list[dict]:
        cfg = self.cfg
        trigger_tf = self.br["trigger_timeframe"]
        seg, ins = cfg["exchange_segment"], cfg["instrument"]

        df = fetch_timeframe(self.client, sec_id, trigger_tf, seg, ins, days_back=days_back)
        if len(df) < 200:
            raise RuntimeError(f"not enough {trigger_tf} history ({len(df)} bars)")
        df_1h = fetch_timeframe(self.client, sec_id, "1h", seg, ins,
                                days_back=max(days_back, TIMEFRAMES["1h"]["days_back"]))
        df_1d = fetch_timeframe(self.client, sec_id, "1d", seg, ins)

        # pivots (with confirmation times) per level timeframe
        pivot_data: dict[str, tuple[list, list, int]] = {}
        for tf in self.lvl["level_timeframes"]:
            if tf == trigger_tf:
                src = df
            elif tf == "1h":
                src = df_1h
            elif tf == "1d":
                src = df_1d
            else:
                src = fetch_timeframe(self.client, sec_id, tf, seg, ins, days_back=days_back)
            times, prices = _confirmed_pivots(src, int(self.lvl["pivot_window"]))
            tf_min = TIMEFRAMES[tf]["resample"] or TIMEFRAMES[tf]["interval"] or 375
            known_times = [_bar_end(timestamp, tf) for timestamp in times]
            pivot_data[tf] = (known_times, prices, tf_min)

        # vectorized prefilters on the trigger TF
        vol_avg = df["volume"].shift(1).rolling(int(self.br["volume_avg_period"])).mean()
        vol_ok = (df["volume"] >= float(self.br["volume_multiplier"]) * vol_avg).values
        within = int(self.br["within_bars"])
        rising = (df["close"] > df["close"].shift(within)).values

        risk_cfg = cfg["risk"]
        max_bars = int(self.ml["max_holding_bars"])
        cooldown = int(self.ml["cooldown_bars"])
        lookback_bars = int(self.lvl["lookback_bars"])
        qty_probe = 1  # per-share costs scale ~linearly; qty=1 is representative

        rows: list[dict] = []
        last_event_pos = -10**9
        start = max(MIN_BARS, int(self.br["volume_avg_period"]) + 1, within + 1)
        for i in range(start, len(df)):
            if not (vol_ok[i] and rising[i]) or i - last_event_pos <= cooldown:
                continue
            t = df.index[i]
            decision_time = _bar_end(t, trigger_tf)

            # levels as of t (pivots confirmed before t, within lookback window)
            pivots: list[tuple[float, str]] = []
            for tf, (times, prices, tf_min) in pivot_data.items():
                hi_pos = bisect.bisect_right(times, decision_time)
                cutoff = decision_time - pd.Timedelta(
                    minutes=lookback_bars * tf_min * 1.6
                )
                lo_pos = bisect.bisect_left(times, cutoff)
                pivots.extend((prices[k], tf) for k in range(lo_pos, hi_pos))
            levels = cluster_levels(
                pivots, float(self.lvl["cluster_tol_pct"]), int(self.lvl["min_touches"])
            )
            if not levels:
                continue

            window_df = df.iloc[max(0, i - 200) : i + 1]
            bo = detect_breakout(
                window_df, levels,
                within_bars=within,
                buffer_pct=float(self.br["buffer_pct"]),
                volume_multiplier=float(self.br["volume_multiplier"]),
                volume_avg_period=int(self.br["volume_avg_period"]),
            )
            if bo is None:
                continue

            stop = bo.level.price * (1 - float(risk_cfg["stop_below_level_pct"]) / 100.0)
            if i + 1 >= len(df):
                continue
            entry = float(df["open"].iloc[i + 1])
            if stop >= entry:
                continue
            target = entry + float(risk_cfg["target_r_multiple"]) * (entry - stop)
            _, next_res = nearest_levels(levels, entry * 1.001)
            if next_res is not None and entry < next_res.price < target:
                target = next_res.price
            # geometry floor: a clipped target must still pay for the risk
            if (target - entry) / (entry - stop) < float(risk_cfg.get("min_reward_risk", 1.2)):
                continue

            event_max_bars = _intraday_holding_bars(
                df, i, max_bars, risk_cfg.get("product_type", "INTRADAY")
            )
            if event_max_bars < 1:
                continue
            outcome = triple_barrier_outcome(
                df, i, entry, stop, target, event_max_bars, self.cost_model, qty_probe
            )
            if outcome is None:
                continue  # unresolved (too close to end of data)

            ctx = FeatureContext(
                df=df.iloc[: i + 1],
                breakout=bo,
                stop=stop,
                target=target,
                htf=_closed_slice(df_1h, "1h", decision_time) if len(df_1h) else None,
                daily=df_1d[df_1d.index.normalize() < t.normalize()] if len(df_1d) else None,
                kronos=self._kronos_features(df.iloc[: i + 1], t) if use_kronos else {},
            )
            try:
                feats = extract_features(ctx)
            except ValueError:
                continue

            last_event_pos = i
            rows.append({
                "symbol": symbol,
                "time": t,
                "backtest_schema_version": BACKTEST_SCHEMA_VERSION,
                "decision_time": decision_time,
                "entry_time": df.index[i + 1],
                "entry": round(entry, 2),
                "stop": round(stop, 2),
                "target": round(target, 2),
                "level": round(bo.level.price, 2),
                "label": outcome.label,
                "gross_r": outcome.gross_r,
                "net_r": outcome.net_r,
                "bars_held": outcome.bars_held,
                "exit_reason": outcome.exit_reason,
                "exit_time": outcome.exit_time,
                **{f"feat_{k}": v for k, v in feats.items()},
            })
        return rows

    # ------------------------------------------------------------------
    def _kronos_features(self, df_slice: pd.DataFrame, t: pd.Timestamp) -> dict[str, float]:
        """Kronos forecast features at an event bar (trigger TF only — cheap-ish)."""
        if self.forecaster is None:
            return {}
        tf = self.br["trigger_timeframe"]
        pred_len = int(self.cfg["timeframes"][tf]["pred_len"])
        fc = self.forecaster.forecast(df_slice, tf, pred_len)
        if fc is None:
            return {}
        return {
            "kr_exp_move_pct": fc.exp_move_pct,
            "kr_pred_range_pct": (fc.pred_high - fc.pred_low) / fc.last_close * 100.0,
            "kr_predlow_vs_close_pct": (fc.pred_low / fc.last_close - 1.0) * 100.0,
        }
