"""Full-universe underlying setup and placebo screen."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.underlying_study import (
    direction_placebo_event,
    event_outcome,
    generate_setup_events_for_frame,
    mover_baseline_event,
    placebo_event,
    selected_symbol_sessions,
)

DATA = CACHE_DIR / "option_mover" / "full_underlyings"
WATCH = CACHE_DIR / "option_mover" / "true_watchlists"
OUT = CACHE_DIR / "option_mover" / "underlying_study"


def _process_symbol(
    number: int,
    symbol: str,
    selections: pd.DataFrame,
    security_id: int,
) -> tuple[str, list[dict], str | None]:
    path = DATA / f"{security_id}_5m.parquet"
    if not path.exists():
        return symbol, [], "missing_underlying_file"
    rows = []
    frame = pd.read_parquet(path)
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    try:
        events = generate_setup_events_for_frame(symbol, frame, selections)
        events.extend(
            event
            for event in (
                mover_baseline_event(symbol, frame, selection)
                for selection in selections.itertuples(index=False)
            )
            if event is not None
        )
        for index, event in enumerate(events):
            source_event_id = (
                f"{event.symbol}|{pd.Timestamp(event.timestamp).isoformat()}|"
                f"{event.setup}|{event.direction}"
            )
            outcome = event_outcome(
                event,
                frame,
                include_trade_variants=False,
            )
            if outcome:
                outcome["sample"] = "setup"
                outcome["source_setup"] = event.setup
                outcome["source_event_id"] = source_event_id
                outcome["source_signal_time"] = event.timestamp
                outcome["source_direction"] = event.direction
                rows.append(outcome)
            flipped_outcome = event_outcome(
                direction_placebo_event(event),
                frame,
                include_trade_variants=False,
            )
            if flipped_outcome:
                flipped_outcome["sample"] = "direction_placebo"
                flipped_outcome["source_setup"] = event.setup
                flipped_outcome["source_event_id"] = source_event_id
                flipped_outcome["source_signal_time"] = event.timestamp
                flipped_outcome["source_direction"] = event.direction
                rows.append(flipped_outcome)
            placebo = placebo_event(
                event,
                frame,
                seed=number * 1_000_003 + index,
            )
            if placebo:
                placebo_outcome = event_outcome(
                    placebo,
                    frame,
                    include_trade_variants=False,
                )
                if placebo_outcome:
                    placebo_outcome["sample"] = "time_placebo"
                    placebo_outcome["source_setup"] = event.setup
                    placebo_outcome["source_event_id"] = source_event_id
                    placebo_outcome["source_signal_time"] = event.timestamp
                    placebo_outcome["source_direction"] = event.direction
                    rows.append(placebo_outcome)
    except Exception as exc:
        return symbol, [], str(exc)[:500]
    return symbol, rows, None


def run(workers: int = 3) -> dict:
    selected = pd.read_parquet(WATCH / "selected_movers.parquet")
    sessions = selected_symbol_sessions(selected)
    mapping = pd.read_parquet(DATA / "symbol_mapping.parquet").set_index(
        "historical_symbol"
    )
    rows, failures = [], {}
    tasks = []
    for number, (symbol, selections) in enumerate(
        sessions.groupby("symbol"),
        1,
    ):
        if symbol not in mapping.index or pd.isna(mapping.loc[symbol, "security_id"]):
            failures[symbol] = "unresolved_security_id"
            continue
        security_id = int(mapping.loc[symbol, "security_id"])
        tasks.append((number, symbol, selections, security_id))
    total = len(tasks)
    with ProcessPoolExecutor(
        max_workers=max(1, min(int(workers), os.cpu_count() or 1))
    ) as pool:
        futures = {
            pool.submit(_process_symbol, *task): task[1]
            for task in tasks
        }
        for completed, future in enumerate(as_completed(futures), 1):
            symbol = futures[future]
            try:
                _, symbol_rows, error = future.result()
            except Exception as exc:
                symbol_rows, error = [], str(exc)[:500]
            if error:
                failures[symbol] = error
            rows.extend(symbol_rows)
            print(f"{completed}/{total} {symbol}", flush=True)
    events = pd.DataFrame(rows)
    if len(events):
        events = events.sort_values(
            ["timestamp", "symbol", "sample", "setup"]
        ).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUT / "events.parquet", index=False)
    metric_rows = []
    if len(events):
        for keys, group in events.groupby(["sample", "setup", "direction"]):
            sample, setup, direction = keys
            row = {
                "sample": sample,
                "setup": setup,
                "direction": direction,
                "events": len(group),
            }
            for horizon in (1, 3, 6, 12, 75, 150):
                values = group[f"return_{horizon}bar_pct"].dropna()
                row[f"mean_{horizon}bar_pct"] = float(values.mean()) if len(values) else np.nan
                row[f"positive_{horizon}bar"] = float((values > 0).mean()) if len(values) else np.nan
            metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    summary = {
        "status": "complete" if not failures else "incomplete",
        "rows": len(events),
        "setup_events": int(events["sample"].eq("setup").sum()) if len(events) else 0,
        "placebo_events": int(events["sample"].eq("time_placebo").sum()) if len(events) else 0,
        "direction_placebo_events": int(
            events["sample"].eq("direction_placebo").sum()
        ) if len(events) else 0,
        "symbols": int(events["symbol"].nunique()) if len(events) else 0,
        "first_signal": str(events["timestamp"].min()) if len(events) else None,
        "last_signal": str(events["timestamp"].max()) if len(events) else None,
        "failure_count": len(failures),
        "failures": failures,
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.workers)
