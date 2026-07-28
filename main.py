"""Kronos x Dhan multi-timeframe breakout trader — CLI.

Commands:
    python main.py scan                    one full scan of all symbols (ML-gated if trained)
    python main.py trade                   scan every poll_minutes during market hours
    python main.py forecast RELIANCE 1h    debug: Kronos forecast for one symbol/timeframe
    python main.py levels RELIANCE         debug: print detected S/R levels
    python main.py backtest [--days 365] [--use-kronos]   mine historical breakout events
    python main.py train                   train meta-model + regimes on mined events
    python main.py report                  show the latest training report
    python main.py options-scan            one live-data, no-order shadow decision
    python main.py options-mark            mark open paper spreads at executable quotes
    python main.py options-report          recent recorded option shadow decisions
    python main.py option-mover-backtest   historical long-option research
    python main.py option-mover-train      nested chronological probability training
"""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING

from kronos_dhan.config import load_config
from kronos_dhan.data import fetch_all_timeframes, fetch_timeframe, is_market_open
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.instruments import resolve_symbols
from kronos_dhan.kronos_model import KronosForecaster
from kronos_dhan.levels import build_levels, nearest_levels
from kronos_dhan.signals import evaluate_symbol

if TYPE_CHECKING:
    from kronos_dhan.trader import Trader

VALID_STRATEGY_MODES = frozenset({"research", "breakout", "kronos"})


def strategy_mode(cfg: dict) -> str:
    mode = str((cfg.get("strategy") or {}).get("mode", "research")).strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        raise ValueError(
            f"unknown strategy.mode {mode!r}; expected one of "
            f"{sorted(VALID_STRATEGY_MODES)}"
        )
    return mode


def _research_only_notice() -> None:
    print(
        "Strategy mode is RESEARCH: equity scanning/trading is disabled until "
        "a locked out-of-sample challenger passes every promotion term."
    )


def make_context(cfg):
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    forecaster = KronosForecaster(cfg["kronos"])
    sec_ids = resolve_symbols(cfg["symbols"])
    return client, forecaster, sec_ids


def run_scan(cfg, client, forecaster, sec_ids, trader: Trader | None = None, gate=None):
    from kronos_dhan.signals import evaluate_symbol_kronos

    mode = strategy_mode(cfg)
    if mode == "research":
        _research_only_notice()
        return []
    print(f"\n=== Scan @ {time.strftime('%Y-%m-%d %H:%M:%S')} | strategy={mode} | "
          f"mode={'LIVE' if trader and trader.live else 'PAPER'} ===")
    signals = []
    for symbol, sec_id in sec_ids.items():
        print(f"\n[{symbol}] (securityId={sec_id})")
        try:
            if mode == "kronos":
                report = evaluate_symbol_kronos(cfg, client, forecaster, symbol, sec_id, gate=gate)
            else:
                report = evaluate_symbol(cfg, client, forecaster, symbol, sec_id, gate=gate)
        except Exception as e:  # keep scanning other symbols
            print(f"    error: {e}")
            continue

        for tf, fc in report.forecasts.items():
            if fc is None:
                print(f"    {tf:>3}: no forecast")
            else:
                print(f"    {tf:>3}: {'UP ' if fc.exp_move_pct > 0 else 'DOWN'} exp={fc.exp_move_pct:+.2f}%  (last={fc.last_close:.2f} predH={fc.pred_high:.2f} predL={fc.pred_low:.2f})")
        if report.kronos_score is not None:
            print(f"    kronos composite: {report.kronos_score:+.3f}")
        print(f"    votes: {report.bullish_votes}/{len(report.forecasts)} bullish")
        if report.breakout:
            print(f"    breakout: {report.breakout}")
        if report.ml_p is not None:
            print(f"    ML gate: p_win={report.ml_p}"
                  + (f" regime={report.ml_regime}" if report.ml_regime else ""))
        if report.signal:
            print(f"    >>> SIGNAL: {report.signal}")
            signals.append(report)
        elif report.note:
            print(f"    no trade: {report.note}")

    # cross-sectional ranking: in kronos mode only the top-k strongest names trade
    if signals and trader:
        if mode == "kronos":
            top_k = int((cfg.get("strategy") or {}).get("top_k", 2))
            signals.sort(key=lambda r: r.kronos_score or 0, reverse=True)
            skipped = signals[top_k:]
            signals = signals[:top_k]
            for r in skipped:
                print(f"\n[{r.symbol}] ranked below top-{top_k} (score {r.kronos_score:+.3f}) — not traded")
        for r in signals:
            print(f"\nexecuting: {r.symbol}" + (f" (score {r.kronos_score:+.3f})" if r.kronos_score is not None else ""))
            trader.execute(r.signal)


def cmd_scan(cfg):
    if strategy_mode(cfg) == "research":
        _research_only_notice()
        return
    from kronos_dhan.ml_gate import MLGate
    from kronos_dhan.trader import Trader

    client, forecaster, sec_ids = make_context(cfg)
    trader = Trader(cfg, client)
    gate = MLGate(cfg)
    run_scan(cfg, client, forecaster, sec_ids, trader, gate)


def cmd_trade(cfg):
    if strategy_mode(cfg) == "research":
        _research_only_notice()
        return
    from kronos_dhan.ml_gate import MLGate
    from kronos_dhan.trader import Trader

    client, forecaster, sec_ids = make_context(cfg)
    trader = Trader(cfg, client)
    gate = MLGate(cfg)
    poll = int(cfg["scan"]["poll_minutes"])
    print(f"Trade loop started: scanning every {poll} min during market hours (Ctrl+C to stop).")
    while True:
        if is_market_open():
            run_scan(cfg, client, forecaster, sec_ids, trader, gate)
        else:
            print(f"{time.strftime('%H:%M:%S')} market closed, waiting...")
        time.sleep(poll * 60)


def cmd_backtest(cfg, days: int | None, use_kronos: bool, mode: str | None):
    from kronos_dhan.backtest import BreakoutBacktester

    mode = mode or strategy_mode(cfg)
    if mode == "research":
        raise SystemExit(
            "strategy.mode is research; choose an explicit challenger with "
            "--mode breakout or --mode kronos"
        )
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    sec_ids = resolve_symbols(cfg["symbols"])
    forecaster = KronosForecaster(cfg["kronos"]) if (use_kronos or mode == "kronos") else None
    bt = BreakoutBacktester(cfg, client, forecaster)
    days = days or int(cfg["backtest"]["days_back"])
    if mode == "kronos":
        print("kronos-mode backtest: each decision runs several Kronos forecasts — "
              "expect ~2-5s per decision on CPU. Tune strategy.backtest_timeframes/--days.")
    events = bt.run(sec_ids, days, use_kronos, mode=mode)
    if len(events):
        print(f"\ntotal events: {len(events)} | base win rate (net): "
              f"{events['label'].mean() * 100:.1f}% | avg net R: {events['net_r'].mean():+.3f}")
        print("next: python main.py train")


def cmd_train(cfg):
    from kronos_dhan.ml.train import train

    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    sec_ids = resolve_symbols(cfg["symbols"])
    train(cfg, client, sec_ids)


def cmd_report():
    from kronos_dhan.ml.artifacts import ARTIFACT_ROOT, LATEST_FILE

    if not LATEST_FILE.exists():
        print("No trained artifact yet. Run: python main.py backtest && python main.py train")
        return
    report = ARTIFACT_ROOT / LATEST_FILE.read_text(encoding="utf-8").strip() / "report.md"
    print(report.read_text(encoding="utf-8"))


def cmd_health(cfg):
    """Drift check + live scorecard + auto-halt. Safe to run any time."""
    import json as _json

    import pandas as pd

    from kronos_dhan.evaluator import apply_auto_halt, evaluate_trades
    from kronos_dhan.ml.artifacts import load_latest_file
    from kronos_dhan.ml.drift import DRIFT, DriftMonitor  # noqa: F401
    from kronos_dhan.ml_gate import LIVE_LOG

    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])

    print("=== live scorecard ===")
    summary = evaluate_trades(cfg, client)
    n, w = summary["resolved"], summary["wins"]
    print(f"resolved: {n} | open: {summary['open']} | "
          f"win rate: {(w / n * 100 if n else float('nan')):.1f}% | "
          f"total net R: {summary['total_net_r']:+.2f}")
    halted = apply_auto_halt(cfg, summary)

    print("\n=== drift check ===")
    monitor = load_latest_file("drift.joblib")
    if monitor is None:
        print("no drift reference (train first)")
        return halted
    if not LIVE_LOG.exists():
        print("no live signals logged yet")
        return halted
    rows = [_json.loads(line) for line in LIVE_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    recent = pd.DataFrame([r["features"] for r in rows[-500:]])
    if len(recent) < 20:
        print(f"only {len(recent)} live signals logged — need >= 20 for PSI")
        return halted
    overall, verdict, per_feat = monitor.score(recent)
    print(f"PSI (mean of 5 worst): {overall:.3f} -> {verdict.upper()}")
    print("worst features:", ", ".join(f"{k}={v:.2f}" for k, v in per_feat.head(5).items()))
    if verdict == DRIFT:
        action = cfg["ml"].get("on_drift", "halt")
        if action == "halt":
            from kronos_dhan.trader import KILL_SWITCH

            KILL_SWITCH.write_text(
                f"AUTO-HALT (drift): PSI {overall:.3f} >= 0.25. Retrain before deleting.\n",
                encoding="utf-8",
            )
            print("!! DRIFT — KILL_SWITCH created. Retrain (`backtest` + `train`), then delete it.")
        else:
            print("!! DRIFT detected — retrain recommended (ml.on_drift is not 'halt').")
    return halted


def cmd_auto(cfg):
    """Daily self-improvement loop (schedule after market close):
    evaluate trades -> auto-halt check -> incremental backtest -> retrain if due
    -> drift check. The model literally grows with every day of new data."""
    if strategy_mode(cfg) == "research":
        _research_only_notice()
        print("AUTO cycle skipped; no promoted strategy is authorized.")
        return

    import json as _json
    from datetime import datetime, timedelta

    from kronos_dhan.backtest import BreakoutBacktester
    from kronos_dhan.ml.artifacts import ARTIFACT_ROOT, LATEST_FILE
    from kronos_dhan.ml.train import load_events, train

    print(f"=== AUTO cycle @ {datetime.now():%Y-%m-%d %H:%M} ===\n")
    cmd_health(cfg)

    print("\n=== incremental backtest (recent window) ===")
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    sec_ids = resolve_symbols(cfg["symbols"])
    n_before = 0
    try:
        n_before = len(load_events())
    except SystemExit:
        pass
    bt = BreakoutBacktester(cfg, client)
    bt.run(sec_ids, days_back=int(cfg["ml"].get("auto_backtest_days", 30)))
    n_after = len(load_events())
    new_events = n_after - n_before
    print(f"new events: {new_events} (total {n_after})")

    retrain_due = new_events >= int(cfg["ml"].get("retrain_min_new_events", 25))
    if not retrain_due and LATEST_FILE.exists():
        stamp = LATEST_FILE.read_text(encoding="utf-8").strip()
        try:
            trained = datetime.strptime(stamp, "%Y%m%d_%H%M%S")
            max_age = timedelta(days=float(cfg["ml"].get("retrain_max_age_days", 7)))
            retrain_due = datetime.now() - trained > max_age
        except ValueError:
            retrain_due = True
    if not LATEST_FILE.exists():
        retrain_due = n_after >= int(cfg["ml"].get("min_train_events", 150))

    if retrain_due:
        print("\n=== retraining ===")
        train(cfg, client, sec_ids)
    else:
        print("\nretrain not due (too few new events, artifact fresh).")
    print("\nAUTO cycle complete.")


def cmd_forecast(cfg, symbol: str, tf: str):
    client, forecaster, sec_ids = make_context(cfg)
    sym = symbol.upper()
    if sym not in sec_ids:
        sec_ids = resolve_symbols([sym])
    df = fetch_timeframe(client, sec_ids[sym], tf, cfg["exchange_segment"], cfg["instrument"])
    print(f"{sym} {tf}: {len(df)} closed bars, last @ {df.index[-1]} close={df['close'].iloc[-1]:.2f}")
    fc = forecaster.forecast(df, tf, int(cfg["timeframes"][tf]["pred_len"]))
    if fc is None:
        print("No forecast (not enough data).")
        return
    print(f"\nKronos forecast next {len(fc.pred)} x {tf} candles (exp move {fc.exp_move_pct:+.2f}%):")
    print(fc.pred.round(2).to_string())


def cmd_levels(cfg, symbol: str):
    client, _, sec_ids = make_context(cfg)
    sym = symbol.upper()
    if sym not in sec_ids:
        sec_ids = resolve_symbols([sym])
    lvl_cfg = cfg["levels"]
    data = fetch_all_timeframes(
        client, sec_ids[sym], lvl_cfg["level_timeframes"], cfg["exchange_segment"], cfg["instrument"]
    )
    levels = build_levels(
        data,
        lvl_cfg["level_timeframes"],
        int(lvl_cfg["pivot_window"]),
        float(lvl_cfg["cluster_tol_pct"]),
        int(lvl_cfg["min_touches"]),
        int(lvl_cfg["lookback_bars"]),
    )
    ref_tf = lvl_cfg["level_timeframes"][0]
    price = float(data[ref_tf]["close"].iloc[-1])
    support, resistance = nearest_levels(levels, price)
    print(f"\n{sym}: last close {price:.2f} | {len(levels)} levels detected")
    for lv in sorted(levels, key=lambda l: -l.price):
        marker = "  <-- resistance" if resistance and lv.price == resistance.price else (
                 "  <-- support" if support and lv.price == support.price else "")
        side = "R" if lv.price > price else "S"
        print(f"  [{side}] {lv.price:10.2f}  touches={lv.touches:<3} tf={','.join(sorted(lv.timeframes))}{marker}")


def cmd_options_scan(cfg):
    """Live market data + Kronos + executable quotes; never sends an order."""
    from kronos_dhan.option_shadow import run_shadow_scan

    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    print("=== NIFTY OPTIONS SHADOW SCAN (NO ORDER ROUTE) ===")
    result = run_shadow_scan(cfg, client)
    signal = result.get("signal")
    if signal:
        print(
            f"Kronos: {signal.direction.upper()} score={signal.score:+.3f} "
            f"consensus={signal.consensus:.0%} "
            f"terminal move={signal.expected_move_pct:+.3f}% "
            f"from {signal.reference_price:.2f} to "
            f"{signal.forecast_terminal_spot:.2f} "
            f"by {signal.forecast_end_date}"
        )
        for tf, detail in signal.timeframe_details.items():
            print(
                f"  {tf}: terminal={detail['terminal_move_pct']:+.3f}% "
                f"predRV={detail['predicted_rv_pct']:.3f}% "
                f"range={detail['predicted_range_pct']:.3f}% "
                f"score={detail['normalized_score']:+.3f}"
            )
    plan = result.get("plan")
    if plan:
        print(
            f"Structure: {plan.strategy} {plan.expiry} | "
            f"BUY {plan.long_quote.contract.strike:g} "
            f"@ ask {plan.long_quote.ask:.2f}, "
            f"SELL {plan.short_quote.contract.strike:g} "
            f"@ bid {plan.short_quote.bid:.2f}"
        )
        print(
            f"qty={plan.quantity} debit={plan.entry_debit:.2f} "
            f"estimated max loss=Rs {plan.max_loss:.2f} "
            f"max profit=Rs {plan.max_profit:.2f}"
        )
    print(
        f"Decision: {result['status']} | {result['reason']}"
        + (f" | journal id={result['id']}" if result.get("id") else "")
    )


def cmd_options_report():
    import json as _json

    from kronos_dhan.option_shadow import ShadowJournal

    journal = ShadowJournal()
    attempts = journal.recent_attempts(20)
    if attempts:
        print("=== RECENT OPTION SHADOW ATTEMPTS ===")
        for attempt in attempts:
            print(
                f"attempt #{attempt['id']} {attempt['attempted_at']} "
                f"{attempt['status']} | {attempt['reason']}"
            )
    rows = journal.recent(20)
    if not rows:
        if not attempts:
            print("No option shadow attempts or decisions recorded yet.")
        return
    print("\n=== RECENT OPTION SHADOW DECISIONS ===")
    for row in rows:
        signal = _json.loads(row["signal_json"]) if row.get("signal_json") else {}
        score = signal.get("score")
        score_text = f"{score:+.3f}" if score is not None else "n/a"
        print(
            f"#{row['id']} {row['decided_at']} {row['underlying']} "
            f"{row['expiry']} spot={row['spot']:.2f} {row['status']} "
            f"score={score_text} | {row['reason']}"
        )
    marks = journal.recent_marks(20)
    if marks:
        print("\n=== RECENT OPTION SHADOW MARKS ===")
        for mark in marks:
            net = mark.get("net_pnl")
            net_text = f"Rs {net:+.2f}" if net is not None else "n/a"
            net_r = mark.get("net_r")
            r_text = f"{net_r:+.3f}R" if net_r is not None else "n/a"
            print(
                f"mark #{mark['id']} decision #{mark['decision_id']} "
                f"{mark['observed_at']} {mark['status']} "
                f"{net_text} {r_text} | {mark['reason']}"
            )


def cmd_options_mark(cfg):
    """Mark unresolved paper plans; never sends an order."""
    from kronos_dhan.option_shadow import mark_shadow_plans

    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    print("=== NIFTY OPTIONS SHADOW MARK (NO ORDER ROUTE) ===")
    results = mark_shadow_plans(cfg, client)
    if not results:
        print("No unresolved shadow plans.")
        return
    for result in results:
        net = result.get("net_pnl")
        net_text = f" net=Rs {net:+.2f}" if net is not None else ""
        net_r = result.get("net_r")
        r_text = f" ({net_r:+.3f}R)" if net_r is not None else ""
        print(
            f"decision #{result.get('decision_id', 'n/a')}: "
            f"{result['status']}{net_text}{r_text}"
            + (f" | {result['reason']}" if result.get("reason") else "")
        )


def cmd_option_mover_backtest(days: int | None, use_kronos: bool):
    from experiments.option_mover_backtest import run

    print("=== F&O MOVER OPTION-BUYER BACKTEST (RESEARCH ONLY; NO ORDERS) ===")
    run(days or 30, None, False, use_kronos=use_kronos)


def cmd_option_mover_train():
    from experiments.train_option_mover import run

    print("=== F&O MOVER NESTED TRAINING (RESEARCH ONLY) ===")
    run()


def main():
    p = argparse.ArgumentParser(description="Kronos x Dhan multi-timeframe breakout trader")
    p.add_argument("command",
                   choices=["scan", "trade", "forecast", "levels", "backtest", "train",
                            "report", "health", "auto", "options-scan",
                            "options-mark", "options-report",
                            "option-mover-backtest", "option-mover-train"])
    p.add_argument("symbol", nargs="?", help="symbol for forecast/levels")
    p.add_argument("timeframe", nargs="?", default="1h", help="timeframe for forecast (default 1h)")
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--days", type=int, default=None, help="backtest: days of history")
    p.add_argument("--use-kronos", action="store_true",
                   help="backtest: add Kronos forecast features at each event (slow on CPU)")
    p.add_argument("--mode", choices=["breakout", "kronos"], default=None,
                   help="backtest: strategy mode (default: strategy.mode from config)")
    args = p.parse_args()

    cfg = load_config(args.config)

    if args.command == "scan":
        cmd_scan(cfg)
    elif args.command == "trade":
        cmd_trade(cfg)
    elif args.command == "forecast":
        if not args.symbol:
            p.error("forecast needs a symbol, e.g.: python main.py forecast RELIANCE 1h")
        cmd_forecast(cfg, args.symbol, args.timeframe)
    elif args.command == "levels":
        if not args.symbol:
            p.error("levels needs a symbol, e.g.: python main.py levels RELIANCE")
        cmd_levels(cfg, args.symbol)
    elif args.command == "backtest":
        cmd_backtest(cfg, args.days, args.use_kronos, args.mode)
    elif args.command == "train":
        cmd_train(cfg)
    elif args.command == "report":
        cmd_report()
    elif args.command == "health":
        cmd_health(cfg)
    elif args.command == "auto":
        cmd_auto(cfg)
    elif args.command == "options-scan":
        cmd_options_scan(cfg)
    elif args.command == "options-mark":
        cmd_options_mark(cfg)
    elif args.command == "options-report":
        cmd_options_report()
    elif args.command == "option-mover-backtest":
        cmd_option_mover_backtest(args.days, args.use_kronos)
    elif args.command == "option-mover-train":
        cmd_option_mover_train()


if __name__ == "__main__":
    main()
