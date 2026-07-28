"""Multi-timeframe confluence engine.

A BUY signal for a symbol requires:
1. Kronos forecasts bullish on >= min_agree of the configured timeframes
   (default: ALL of 5m, 15m, 30m, 1h, 2h, 3h, 1d).
2. A fresh resistance breakout on the trigger timeframe's last closed candle,
   confirmed by volume expansion.
3. (optional) The trigger-TF Kronos forecast keeps price above the broken level.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .breakout import Breakout, detect_breakout
from .costs import CostModel
from .data import fetch_all_timeframes
from .dhan_client import DhanClient
from .kronos_model import Forecast, KronosForecaster
from .levels import Level, build_levels, nearest_levels
from .ml.features import FeatureContext


@dataclass
class TradeSignal:
    symbol: str
    security_id: str
    entry: float
    stop_loss: float
    target: float
    quantity: int
    breakout: Breakout | None
    votes: str
    ml_p: float | None = None
    size_factor: float = 1.0

    def __repr__(self) -> str:
        return (
            f"BUY {self.symbol} qty={self.quantity} entry~{self.entry:.2f} "
            f"SL={self.stop_loss:.2f} target={self.target:.2f} ({self.votes})"
        )


@dataclass
class SymbolReport:
    symbol: str
    forecasts: dict[str, Forecast | None] = field(default_factory=dict)
    bullish_votes: int = 0
    total_votes: int = 0
    breakout: Breakout | None = None
    levels: list[Level] = field(default_factory=list)
    signal: TradeSignal | None = None
    note: str = ""
    ml_p: float | None = None
    ml_regime: str | None = None
    kronos_score: float | None = None      # Kronos-primary composite (vol-normalized)


def _round_tick(price: float, tick: float = 0.05) -> float:
    return round(round(price / tick) * tick, 2)


def evaluate_symbol_kronos(
    cfg: dict,
    client: DhanClient,
    forecaster: KronosForecaster,
    symbol: str,
    security_id: str,
    gate=None,
) -> SymbolReport:
    """Kronos-PRIMARY mode: vol-normalized multi-TF composite score decides;
    no breakout trigger required. Levels are context (target tightening +
    features), ATR sets the stop. See kronos_strategy.py for the rationale."""
    from .kronos_strategy import KronosScorer, atr_trade_plan

    report = SymbolReport(symbol=symbol)
    strat = cfg.get("strategy") or {}
    tf_cfg: dict = cfg["timeframes"]
    tf_names = list(tf_cfg.keys())
    lvl_cfg = cfg["levels"]
    needed_tfs = sorted(set(tf_names) | set(lvl_cfg["level_timeframes"]))

    data = fetch_all_timeframes(
        client, security_id, needed_tfs, cfg["exchange_segment"], cfg["instrument"]
    )
    for tf in tf_names:
        fc = forecaster.forecast(data[tf], tf, int(tf_cfg[tf]["pred_len"]))
        report.forecasts[tf] = fc
        if fc is not None:
            report.total_votes += 1
            if fc.exp_move_pct > 0:
                report.bullish_votes += 1

    comp = KronosScorer(cfg).composite(report.forecasts, data)
    if comp is None:
        report.note = "no usable forecasts for composite score"
        return report
    report.kronos_score = comp.score

    min_score = float(strat.get("min_score", 0.30))
    min_consensus = float(strat.get("min_consensus", 0.70))
    if comp.score < min_score or comp.consensus < min_consensus:
        report.note = (f"kronos composite too weak (score {comp.score:+.2f} < {min_score} "
                       f"or consensus {comp.consensus:.0%} < {min_consensus:.0%})")
        return report

    trigger_tf = cfg["breakout"]["trigger_timeframe"]
    trigger_df = data[trigger_tf]
    plan = atr_trade_plan(
        trigger_df,
        float(strat.get("atr_stop_mult", 1.5)),
        float(cfg["risk"]["target_r_multiple"]),
    )
    if plan is None:
        report.note = "cannot build ATR trade plan"
        return report
    entry, stop, target = plan

    # cost-aware edge floor on the trigger TF forecast (arXiv:2606.00060)
    fc_trigger = report.forecasts.get(trigger_tf)
    cost_model = CostModel.from_cfg(cfg.get("costs"))
    cost_pct = cost_model.round_trip_rupees(entry, entry, 1) / entry * 100.0
    floor_mult = float(cfg["breakout"].get("cost_floor_mult", 2.0))
    if fc_trigger is not None and fc_trigger.exp_move_pct < floor_mult * cost_pct:
        report.note = (f"edge below cost floor (exp {fc_trigger.exp_move_pct:.2f}% < "
                       f"{floor_mult:.1f}x cost {cost_pct:.2f}%)")
        return report

    # levels as context: tighten target to the next clustered resistance
    report.levels = build_levels(
        data, lvl_cfg["level_timeframes"], int(lvl_cfg["pivot_window"]),
        float(lvl_cfg["cluster_tol_pct"]), int(lvl_cfg["min_touches"]),
        int(lvl_cfg["lookback_bars"]),
    )
    support, resistance = nearest_levels(report.levels, entry)
    if resistance is not None and entry < resistance.price < target:
        target = resistance.price
    rr = (target - entry) / (entry - stop)
    if rr < float(cfg["risk"].get("min_reward_risk", 1.2)):
        report.note = f"reward:risk {rr:.2f} below floor (target clipped by nearby resistance)"
        return report

    # ML gate (breakout=None -> level features NaN; kr_* score injected)
    size_factor, ml_p = 1.0, None
    if gate is not None:
        from .ml_gate import log_live_signal

        t = trigger_df.index[-1]
        daily = data.get("1d")
        extras = {
            "kr_score": comp.score,
            "kr_consensus": comp.consensus,
            "kr_exp_trigger": fc_trigger.exp_move_pct if fc_trigger else float("nan"),
            "kr_dist_resistance_pct": ((resistance.price / entry - 1) * 100
                                       if resistance else float("nan")),
            "kr_dist_support_pct": ((entry / support.price - 1) * 100
                                    if support else float("nan")),
        }
        ctx = FeatureContext(
            df=trigger_df, breakout=None, stop=stop, target=target,
            htf=data.get("1h"),
            daily=daily[daily.index.normalize() < t.normalize()] if daily is not None and len(daily) else None,
            kronos=extras,
        )
        try:
            gr = gate.evaluate(ctx)
        except Exception as e:
            print(f"    ML gate error ({e}) -> passing signal through ungated")
            gr = None
        if gr is not None:
            log_live_signal(symbol, gr)
            report.ml_p, report.ml_regime = gr.p_win, gr.regime
            ml_p = gr.p_win
            if not gr.accept:
                report.note = f"ML gate rejected: {gr.note}"
                return report
            size_factor = gr.size_factor

    qty = max(int(float(cfg["risk"]["capital_per_trade"]) * size_factor // entry), 0)
    if qty < 1:
        report.note = f"capital_per_trade too small for price {entry:.2f}"
        return report

    votes = f"kronos score {comp.score:+.2f} consensus {comp.consensus:.0%} ({comp.n_timeframes} TFs)"
    report.signal = TradeSignal(
        symbol=symbol, security_id=security_id,
        entry=_round_tick(entry), stop_loss=_round_tick(stop), target=_round_tick(target),
        quantity=qty, breakout=None, votes=votes, ml_p=ml_p, size_factor=size_factor,
    )
    return report


def evaluate_symbol(
    cfg: dict,
    client: DhanClient,
    forecaster: KronosForecaster,
    symbol: str,
    security_id: str,
    gate=None,  # MLGate | None
) -> SymbolReport:
    report = SymbolReport(symbol=symbol)
    tf_cfg: dict = cfg["timeframes"]
    tf_names = list(tf_cfg.keys())

    lvl_cfg = cfg["levels"]
    needed_tfs = sorted(set(tf_names) | set(lvl_cfg["level_timeframes"]))

    data = fetch_all_timeframes(
        client, security_id, needed_tfs, cfg["exchange_segment"], cfg["instrument"]
    )

    # ---- 1. Kronos forecast on every timeframe -------------------------
    for tf in tf_names:
        fc = forecaster.forecast(data[tf], tf, int(tf_cfg[tf]["pred_len"]))
        report.forecasts[tf] = fc
        if fc is not None:
            report.total_votes += 1
            if fc.is_bullish(float(tf_cfg[tf]["min_edge_pct"])):
                report.bullish_votes += 1

    votes_str = " ".join(
        f"{tf}:{'?' if report.forecasts[tf] is None else ('↑' if report.forecasts[tf].is_bullish(float(tf_cfg[tf]['min_edge_pct'])) else '↓')}"
        for tf in tf_names
    )
    min_agree = int(cfg["signals"]["min_agree"])
    if report.bullish_votes < min_agree:
        report.note = f"only {report.bullish_votes}/{len(tf_names)} timeframes bullish"
        return report

    # ---- 2. Support/resistance levels + breakout on trigger TF --------
    report.levels = build_levels(
        data,
        lvl_cfg["level_timeframes"],
        int(lvl_cfg["pivot_window"]),
        float(lvl_cfg["cluster_tol_pct"]),
        int(lvl_cfg["min_touches"]),
        int(lvl_cfg["lookback_bars"]),
    )
    br_cfg = cfg["breakout"]
    trigger_tf = br_cfg["trigger_timeframe"]
    trigger_df = data[trigger_tf]
    breakout = detect_breakout(
        trigger_df,
        report.levels,
        within_bars=int(br_cfg["within_bars"]),
        buffer_pct=float(br_cfg["buffer_pct"]),
        volume_multiplier=float(br_cfg["volume_multiplier"]),
        volume_avg_period=int(br_cfg["volume_avg_period"]),
    )
    report.breakout = breakout
    if breakout is None:
        report.note = "all timeframes bullish but no confirmed breakout"
        return report

    # ---- 3. Kronos must agree with the breakout on the trigger TF -----
    fc_trigger = report.forecasts.get(trigger_tf)
    if br_cfg.get("kronos_must_confirm", True):
        if fc_trigger is None or fc_trigger.pred_low < breakout.level.price:
            report.note = "breakout found but Kronos forecast dips back below the level"
            return report

    # ---- 3b. Cost-aware edge floor (arXiv:2606.00060) -----------------
    # The forecast move must clear a multiple of the round-trip cost.
    entry = breakout.close
    cost_model = CostModel.from_cfg(cfg.get("costs"))
    cost_pct = cost_model.round_trip_rupees(entry, entry, 1) / entry * 100.0
    floor_mult = float(br_cfg.get("cost_floor_mult", 2.0))
    if fc_trigger is not None and fc_trigger.exp_move_pct < floor_mult * cost_pct:
        report.note = (
            f"edge below cost floor (exp {fc_trigger.exp_move_pct:.2f}% < "
            f"{floor_mult:.1f}x cost {cost_pct:.2f}%)"
        )
        return report

    # ---- 4. Build the trade plan --------------------------------------
    risk = cfg["risk"]
    stop = breakout.level.price * (1 - float(risk["stop_below_level_pct"]) / 100.0)
    if stop >= entry:
        report.note = "invalid risk geometry (SL above entry)"
        return report
    target = entry + float(risk["target_r_multiple"]) * (entry - stop)

    # If a clustered resistance sits just below the computed target, take profits there.
    _, next_res = nearest_levels(report.levels, entry * 1.001)
    if next_res is not None and entry < next_res.price < target:
        target = next_res.price
    rr = (target - entry) / (entry - stop)
    if rr < float(risk.get("min_reward_risk", 1.2)):
        report.note = f"reward:risk {rr:.2f} below floor (target clipped by nearby resistance)"
        return report

    # ---- 4b. Options-implied probabilities (features + sanity gate) ----
    opt_features: dict = {}
    opt_cfg = cfg.get("options") or {}
    if opt_cfg.get("enabled", False):
        try:
            from .options import OptionsAnalyzer

            analyzer = getattr(evaluate_symbol, "_opt_analyzer", None)
            if analyzer is None or analyzer.client is not client:
                analyzer = OptionsAnalyzer(client, cfg)
                evaluate_symbol._opt_analyzer = analyzer
            ov = analyzer.view(security_id, target, stop)
            if ov is not None:
                opt_features = ov.features()
                min_p = float(opt_cfg.get("min_p_target", 0.0))
                if min_p > 0 and ov.p_above_target < min_p:
                    report.note = (
                        f"options market prices target as unreachable "
                        f"(P={ov.p_above_target:.2f} < {min_p:.2f}, "
                        f"implied move {ov.implied_move_pct:.1f}%)"
                    )
                    return report
        except Exception as e:
            print(f"    options layer error ({e}) -> continuing without it")

    # ---- 5. ML gate: calibrated P(win) filter + edge sizing -----------
    size_factor, ml_p = 1.0, None
    if gate is not None:
        from .ml_gate import log_live_signal

        t = trigger_df.index[-1]
        daily = data.get("1d")
        ctx = FeatureContext(
            df=trigger_df,
            breakout=breakout,
            stop=stop,
            target=target,
            htf=data.get("1h"),
            daily=daily[daily.index.normalize() < t.normalize()] if daily is not None and len(daily) else None,
            kronos=opt_features,  # extra-features channel (opt_* merge into the vector)
        )
        try:
            gr = gate.evaluate(ctx)
        except Exception as e:
            print(f"    ML gate error ({e}) -> passing signal through ungated")
            gr = None
        if gr is not None:
            log_live_signal(symbol, gr)
            report.ml_p, report.ml_regime = gr.p_win, gr.regime
            ml_p = gr.p_win
            if not gr.accept:
                report.note = f"ML gate rejected: {gr.note}"
                return report
            size_factor = gr.size_factor

    qty = max(int(float(risk["capital_per_trade"]) * size_factor // entry), 0)
    if qty < 1:
        report.note = f"capital_per_trade too small for price {entry:.2f}"
        return report

    report.signal = TradeSignal(
        symbol=symbol,
        security_id=security_id,
        entry=_round_tick(entry),
        stop_loss=_round_tick(stop),
        target=_round_tick(target),
        quantity=qty,
        breakout=breakout,
        votes=votes_str,
        ml_p=ml_p,
        size_factor=size_factor,
    )
    return report
