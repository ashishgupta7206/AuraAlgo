"""Two-stage historical test for the F&O mover long-option strategy.

Stage 1 downloads/caches five-minute underlyings and causally selects mover
setups. Stage 2 downloads one-minute underlyings plus rolling monthly option
panels only for symbols that produced events, reconstructs the fixed entry
strike, and applies conservative stop-first fills.

The output is research evidence, never an order instruction. Current F&O
membership creates survivorship bias and Dhan rolling history has no historical
bid/ask, so the script cannot promote a strategy by itself.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.fno_universe_strategy_study import current_fno_underlyings
from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_history import RollingOptionPanel, fetch_rolling_option_panel
from kronos_dhan.option_kronos import kronos_scenario_features
from kronos_dhan.option_mover import build_setup_events, simulate_long_option

UNDERLYING_CACHE = CACHE_DIR / "option_mover" / "underlyings"
OUTPUT = CACHE_DIR / "option_mover"


def _underlying_history(client, instrument, interval: int, days: int, refresh: bool):
    path = UNDERLYING_CACHE / f"{instrument.security_id}_{interval}m_{days}d.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    frame = client.intraday_history(
        instrument.security_id,
        interval,
        days,
        instrument.segment,
        instrument.instrument,
    )
    UNDERLYING_CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def _monthly_expiry(day: pd.Timestamp) -> pd.Timestamp:
    """Approximate NSE stock expiry regime; holidays are handled as a limitation."""
    # NSE moved stock expiries from last Thursday to last Tuesday effective
    # September 2025 (NSE/FAOP/68589).
    weekday = 1 if day >= pd.Timestamp("2025-09-01") else 3
    month_end = day + pd.offsets.MonthEnd(0)
    while month_end.weekday() != weekday:
        month_end -= pd.Timedelta(days=1)
    return month_end.normalize()


def _expiry_code(day: pd.Timestamp) -> int:
    expiry = _monthly_expiry(day)
    return 1 if (expiry - day.normalize()).days >= 7 else 2


def _merge_panels(call: RollingOptionPanel, put: RollingOptionPanel) -> RollingOptionPanel:
    return RollingOptionPanel({**call.frames, **put.frames})


def _panel_for_symbol(
    client: DhanClient,
    security_id: str,
    start: date,
    end: date,
    expiry_code: int,
    refresh: bool,
) -> RollingOptionPanel:
    common = dict(
        underlying_security_id=security_id,
        start_date=start,
        end_date=end,
        offsets=(-3, -2, -1, 0, 1, 2, 3),
        instrument="OPTSTK",
        expiry_flag="MONTH",
        expiry_code=expiry_code,
        interval=1,
        refresh=refresh,
    )
    calls = fetch_rolling_option_panel(client, option_types=("CALL",), **common)
    puts = fetch_rolling_option_panel(client, option_types=("PUT",), **common)
    return _merge_panels(calls, puts)


def _label_event(
    event,
    panel: RollingOptionPanel,
    underlying_1m: pd.DataFrame,
    contract_metadata: dict | None = None,
):
    signal_complete = event.timestamp + pd.Timedelta(minutes=5)
    prior_timestamps = panel.timestamps[panel.timestamps < signal_complete]
    entry_timestamps = panel.timestamps[
        panel.timestamps
        >= signal_complete + pd.Timedelta(minutes=1)
    ]
    if prior_timestamps.empty or entry_timestamps.empty:
        return None
    selection_time = prior_timestamps[-1]
    entry_time = entry_timestamps[0]
    side, offset = ("CALL", -1) if event.direction == "call" else ("PUT", 1)
    selection_bar = panel.relative_bar(side, offset, selection_time)
    if (
        selection_bar is None
        or selection_bar.volume < 1000
        or selection_bar.oi < 5000
    ):
        return None
    entry_bar = panel.fixed_strike_bar(
        side,
        selection_bar.strike,
        entry_time,
    )
    if entry_bar is None:
        return None
    lot_size = int((contract_metadata or {}).get("lot_size", 100))
    if entry_bar.open * 0.30 * lot_size > 10_000:
        return None
    # Same actual strike only, never the moving relative-moneyness series.
    expiry_cutoff = signal_complete.normalize() + pd.Timedelta(days=10)
    bars = []
    for timestamp in panel.timestamps[
        (panel.timestamps >= entry_time) & (panel.timestamps <= expiry_cutoff)
    ]:
        bar = panel.fixed_strike_bar(side, entry_bar.strike, timestamp)
        if bar is not None:
            bars.append(bar)
    if not bars:
        return None

    cost_model = OptionCostModel()
    # Per-unit stressed cost, using entry as a conservative exit-price proxy.
    stressed_cost = (
        1.5
        * cost_model.round_trip(
            entry_bar.open, entry_bar.open, lot_size
        )
        / lot_size
    )
    results = {}
    full_loss_r = (
        -entry_bar.open - stressed_cost
    ) / (entry_bar.open * 0.30)
    for target in (1, 2, 3, 4):
        result = simulate_long_option(
            bars,
            target_r=target,
            underlying_bars=underlying_1m,
            structure_stop=event.structure_stop,
            direction=event.direction,
            cost_rupees_per_unit=stressed_cost,
        )
        if result is not None:
            results[target] = result
    if not results:
        return None
    row = {
        "symbol": event.symbol,
        "signal_time": event.timestamp,
        "strike_selection_time": selection_time,
        "entry_time": entry_time,
        "setup": event.setup,
        "direction": event.direction,
        "strike": entry_bar.strike,
        "entry_premium": entry_bar.open,
        "pre_entry_premium": selection_bar.close,
        "iv": selection_bar.iv,
        "option_volume": selection_bar.volume,
        "option_oi": selection_bar.oi,
        "lot_size": lot_size,
        "expiry": (contract_metadata or {}).get("expiry"),
        "front_expiry": (contract_metadata or {}).get("front_expiry"),
        "expiry_code": (contract_metadata or {}).get("expiry_code"),
        "dte": (contract_metadata or {}).get("dte"),
        "strike_interval": (contract_metadata or {}).get("strike_interval"),
        **event.features,
    }
    for target, result in results.items():
        missing = result.reason == "data_end"
        row[f"hit_{target}r"] = int(result.reason == "target" and not missing)
        row[f"net_{target}r"] = full_loss_r if missing else result.net_r
        row[f"exit_reason_{target}r"] = (
            "missing_max_loss" if missing else result.reason
        )
        row[f"end_{target}r"] = result.exit_time
    return row


def run(
    days: int,
    max_symbols: int | None,
    refresh: bool,
    *,
    use_kronos: bool = False,
    kronos_limit: int | None = None,
) -> dict:
    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    universe = [item for item in current_fno_underlyings() if item.kind == "stock"]
    if max_symbols:
        universe = universe[:max_symbols]
    by_symbol = {}
    failures = {}
    for number, instrument in enumerate(universe, 1):
        try:
            frame = _underlying_history(client, instrument, 5, days, refresh)
            if not frame.empty:
                by_symbol[instrument.symbol] = frame
        except Exception as exc:
            failures[instrument.symbol] = str(exc)[:300]
        print(f"stage1 {number}/{len(universe)} {instrument.symbol}", flush=True)
    events = build_setup_events(
        by_symbol, top_n=int(cfg["option_mover"]["movers_each_side"])
    )
    events_by_symbol: dict[str, list] = {}
    for event in events:
        events_by_symbol.setdefault(event.symbol, []).append(event)
    instrument_map = {item.symbol: item for item in universe}
    rows = []
    kronos_count = 0
    forecaster = None
    if use_kronos:
        from kronos_dhan.kronos_model import KronosForecaster

        forecaster = KronosForecaster(cfg["kronos"])
    for number, (symbol, symbol_events) in enumerate(sorted(events_by_symbol.items()), 1):
        instrument = instrument_map[symbol]
        try:
            one_minute = _underlying_history(client, instrument, 1, days, refresh)
            for code in (1, 2):
                matching = [e for e in symbol_events if _expiry_code(e.timestamp) == code]
                if not matching:
                    continue
                start = min(e.timestamp for e in matching).date()
                end = (max(e.timestamp for e in matching) + pd.Timedelta(days=3)).date()
                panel = _panel_for_symbol(
                    client, instrument.security_id, start, end, code, refresh
                )
                for event in matching:
                    row = _label_event(event, panel, one_minute)
                    if row:
                        if forecaster is not None and (
                            kronos_limit is None or kronos_count < kronos_limit
                        ):
                            row.update(
                                kronos_scenario_features(
                                    forecaster,
                                    symbol=symbol,
                                    timestamp=event.timestamp,
                                    five_minute=by_symbol[symbol],
                                    one_minute=one_minute,
                                    context_bars=int(cfg["option_mover"]["kronos_context_bars"]),
                                    path_count=int(cfg["option_mover"]["kronos_paths"]),
                                    horizons_5m=tuple(cfg["option_mover"]["kronos_5m_horizons"]),
                                    horizons_1m=tuple(cfg["option_mover"]["kronos_1m_horizons"]),
                                )
                            )
                            kronos_count += 1
                        rows.append(row)
        except Exception as exc:
            failures[symbol] = str(exc)[:300]
        print(
            f"stage2 {number}/{len(events_by_symbol)} {symbol} "
            f"events={len(symbol_events)} labels={len(rows)}",
            flush=True,
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values("signal_time") if rows else pd.DataFrame()
    frame.to_parquet(OUTPUT / "labeled_events.parquet", index=False)
    summary = {
        "status": "RESEARCH_ONLY",
        "days_requested": days,
        "current_fno_symbols_requested": len(universe),
        "underlyings_loaded": len(by_symbol),
        "setup_events": len(events),
        "symbols_with_events": len(events_by_symbol),
        "option_labeled_events": len(frame),
        "kronos_feature_events": kronos_count,
        "failures": failures,
        "limitations": [
            "current F&O membership creates survivorship bias",
            "historical bid/ask is unavailable; 1.5x modeled costs are used",
            "30-second exits cannot be inferred from one-minute OHLC",
            "monthly expiry holiday adjustment is approximate",
            "costs use a 100-unit reference lot; point-in-time lot sizes are unavailable",
            "no result is eligible for live promotion without locked outer tests",
        ],
    }
    (OUTPUT / "backtest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--max-symbols", type=int)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--use-kronos", action="store_true")
    parser.add_argument("--kronos-limit", type=int)
    args = parser.parse_args()
    run(
        args.days,
        args.max_symbols,
        args.refresh,
        use_kronos=args.use_kronos,
        kronos_limit=args.kronos_limit,
    )


if __name__ == "__main__":
    main()
