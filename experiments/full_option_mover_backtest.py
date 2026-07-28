"""Selective full-universe one-minute stock-option backtest."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.option_mover_backtest import _label_event
from kronos_dhan.adaptive_option_history import required_offsets_for_fixed_strike
from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.fno_history import contract_metadata_at
from kronos_dhan.option_history import RollingOptionPanel, fetch_rolling_option_panel
from kronos_dhan.option_mover import SetupEvent

DATA = CACHE_DIR / "option_mover" / "full_underlyings"
STUDY = CACHE_DIR / "option_mover" / "underlying_study"
HISTORY_DIR = CACHE_DIR / "fno_history"
OUT = CACHE_DIR / "option_mover" / "full_option_backtest"


def _one_minute_history(
    client: DhanClient,
    security_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    folder = DATA / "one_minute" / str(security_id)
    path = folder / (
        f"{pd.Timestamp(start):%Y-%m-%d}_{pd.Timestamp(end):%Y-%m-%d}.parquet"
    )
    if path.exists():
        return pd.read_parquet(path)
    frame = client.intraday_history_range(
        str(security_id),
        1,
        pd.Timestamp(start).date(),
        pd.Timestamp(end).date(),
        "NSE_EQ",
        "EQUITY",
    )
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def _event_from_row(row, stop_kind: str = "structure") -> SetupEvent:
    feature_names = (
        "rank_return_pct", "distance_vwap_atr", "bar_range_atr", "volume_ratio",
        "atr_pct", "minutes_from_open",
        "selection_side", "selection_rank", "selection_return_pct",
        "selection_checkpoint_minute", "selection_accumulated_count",
    )
    features = {
        name: float(getattr(row, name))
        for name in feature_names
        if hasattr(row, name) and pd.notna(getattr(row, name))
    }
    atr = features.get("atr_pct", float("nan")) * float(row.reference_price) / 100.0
    structure_stop = float(row.structure_stop)
    if stop_kind == "structure_buffer" and pd.notna(atr):
        structure_stop += -0.25 * atr if row.direction == "call" else 0.25 * atr
    elif stop_kind == "atr" and pd.notna(atr):
        structure_stop = (
            float(row.reference_price) - atr
            if row.direction == "call"
            else float(row.reference_price) + atr
        )
    return SetupEvent(
        symbol=row.symbol,
        timestamp=pd.Timestamp(row.timestamp),
        direction=row.direction,
        setup=row.source_setup,
        reference_price=float(row.reference_price),
        structure_stop=structure_stop,
        rank_return_pct=float(row.rank_return_pct),
        features=features,
        eligible_from=(
            pd.Timestamp(row.eligible_from)
            if hasattr(row, "eligible_from") and pd.notna(row.eligible_from)
            else None
        ),
    )


def _fetch_side_panel(
    client: DhanClient,
    *,
    security_id: int,
    start,
    end,
    expiry_code: int,
    side: str,
    offsets: tuple[int, ...],
) -> RollingOptionPanel:
    return fetch_rolling_option_panel(
        client,
        security_id,
        start,
        end,
        offsets=offsets,
        option_types=(side,),
        instrument="OPTSTK",
        expiry_flag="MONTH",
        expiry_code=expiry_code,
        interval=1,
    )


def _merge_time_panels(
    first: RollingOptionPanel,
    second: RollingOptionPanel,
) -> RollingOptionPanel:
    frames = {}
    for key in set(first.frames) | set(second.frames):
        pieces = [
            panel.frames[key]
            for panel in (first, second)
            if key in panel.frames and not panel.frames[key].empty
        ]
        if not pieces:
            frames[key] = pd.DataFrame()
            continue
        frame = pd.concat(pieces).sort_index()
        frames[key] = frame[~frame.index.duplicated(keep="last")]
    return RollingOptionPanel(frames)


def _fetch_stitched_side_panel(
    client: DhanClient,
    *,
    security_id: int,
    start,
    end,
    expiry_code: int,
    front_expiry,
    side: str,
    offsets: tuple[int, ...],
) -> RollingOptionPanel:
    """Keep one actual expiry when its rolling Dhan code changes."""
    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    front = pd.Timestamp(front_expiry).normalize()
    if expiry_code == 1 or end_day <= front:
        return _fetch_side_panel(
            client,
            security_id=security_id,
            start=start_day.date(),
            end=end_day.date(),
            expiry_code=expiry_code,
            side=side,
            offsets=offsets,
        )
    shifted_code = max(int(expiry_code) - 1, 1)
    if start_day > front:
        return _fetch_side_panel(
            client,
            security_id=security_id,
            start=start_day.date(),
            end=end_day.date(),
            expiry_code=shifted_code,
            side=side,
            offsets=offsets,
        )
    before = _fetch_side_panel(
        client,
        security_id=security_id,
        start=start_day.date(),
        end=front.date(),
        expiry_code=expiry_code,
        side=side,
        offsets=offsets,
    )
    after = _fetch_side_panel(
        client,
        security_id=security_id,
        start=(front + pd.Timedelta(days=1)).date(),
        end=end_day.date(),
        expiry_code=shifted_code,
        side=side,
        offsets=offsets,
    )
    return _merge_time_panels(before, after)


def run() -> dict:
    selection_path = STUDY / "locked_stop_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_terms = {
        (item["setup"], item["direction"]): item
        for item in selection["selected"]
    }
    allowed = set(selected_terms)
    if not selected_terms:
        result = {
            "status": "NOT_AUTHORIZED",
            "reason": "no setup/stop/target passed locked development gates",
            "labeled_events": 0,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return result

    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    events = pd.read_parquet(STUDY / "events.parquet")
    events = events[
        events["sample"].eq("setup")
        & events.apply(lambda row: (row["source_setup"], row["direction"]) in allowed, axis=1)
    ].copy()
    candidate_events = len(events)
    mapping = pd.read_parquet(DATA / "symbol_mapping.parquet").set_index(
        "historical_symbol"
    )
    daily_history = HISTORY_DIR / "daily_membership.parquet"
    history_path = (
        daily_history
        if daily_history.exists()
        else HISTORY_DIR / "monthly_membership.parquet"
    )
    history = pd.read_parquet(history_path)
    metadata_rows = []
    for row in events.itertuples(index=False):
        metadata = contract_metadata_at(
            history, symbol=row.symbol, event_date=row.timestamp
        )
        if metadata is not None:
            metadata_rows.append(
                {
                    "symbol": row.symbol,
                    "timestamp": row.timestamp,
                    "source_setup": row.source_setup,
                    "direction": row.direction,
                    **metadata,
                }
            )
    # Attach deterministically by symbol/time because source event indices are
    # not stable after parquet serialization.
    metadata_frame = pd.DataFrame(metadata_rows)
    if metadata_frame.empty:
        result = {
            "status": "incomplete",
            "reason": "no candidate event had point-in-time contract metadata",
            "candidate_events": candidate_events,
            "metadata_events": 0,
            "labeled_events": 0,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "summary.json").write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2))
        return result
    events = events.merge(
        metadata_frame,
        on=["symbol", "timestamp", "source_setup", "direction"],
        how="inner",
        suffixes=("", "_contract"),
    )
    events["chunk"] = (
        pd.to_datetime(events["timestamp"]).dt.to_period("M").astype(str)
        + "_"
        + (((pd.to_datetime(events["timestamp"]).dt.day - 1) // 20) + 1).astype(str)
    )
    rows, failures = [], {}
    for symbol, symbol_events in events.groupby("symbol"):
        if symbol not in mapping.index or pd.isna(mapping.loc[symbol, "security_id"]):
            failures[symbol] = "unresolved_security_id"
            continue
        security_id = int(mapping.loc[symbol, "security_id"])
        try:
            for (
                _,
                direction,
                expiry_code,
                front_expiry,
            ), group in symbol_events.groupby(
                ["chunk", "direction", "expiry_code", "front_expiry"]
            ):
                side, entry_offset = (
                    ("CALL", -1) if direction == "call" else ("PUT", 1)
                )
                start = pd.to_datetime(group["timestamp"]).min().date()
                end = (
                    pd.to_datetime(group["timestamp"]).max()
                    + pd.Timedelta(days=10)
                ).date()
                underlying = _one_minute_history(
                    client,
                    security_id,
                    pd.Timestamp(start),
                    pd.Timestamp(end),
                )
                base = _fetch_stitched_side_panel(
                    client,
                    security_id=security_id,
                    start=start,
                    end=end,
                    expiry_code=int(expiry_code),
                    front_expiry=front_expiry,
                    side=side,
                    offsets=(entry_offset,),
                )
                required = {entry_offset}
                valid_events = []
                for event_row in group.itertuples(index=False):
                    terms = selected_terms[
                        (event_row.source_setup, event_row.direction)
                    ]
                    event = _event_from_row(event_row, terms["stop_kind"])
                    need = required_offsets_for_fixed_strike(
                        base,
                        option_type=side,
                        entry_offset=entry_offset,
                        signal_complete=event.timestamp + pd.Timedelta(minutes=5),
                        strike_interval=float(event_row.strike_interval),
                    )
                    if need is not None:
                        required.update(need.required_offsets)
                        valid_events.append((event, event_row))
                panel = base
                extras = tuple(sorted(required - {entry_offset}))
                if extras:
                    extra_panel = _fetch_stitched_side_panel(
                        client,
                        security_id=security_id,
                        start=start,
                        end=end,
                        expiry_code=int(expiry_code),
                        front_expiry=front_expiry,
                        side=side,
                        offsets=extras,
                    )
                    panel = RollingOptionPanel({**base.frames, **extra_panel.frames})
                for event, event_row in valid_events:
                    metadata = {
                        "lot_size": event_row.lot_size,
                        "expiry": event_row.expiry,
                        "front_expiry": event_row.front_expiry,
                        "expiry_code": event_row.expiry_code,
                        "dte": event_row.dte,
                        "strike_interval": event_row.strike_interval,
                    }
                    labeled = _label_event(event, panel, underlying, metadata)
                    if labeled:
                        rows.append(labeled)
        except Exception as exc:
            failures[symbol] = str(exc)[:500]
        print(f"{symbol}: labels={len(rows)}", flush=True)
    labeled = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(OUT / "labeled_events.parquet", index=False)
    result = {
        "status": (
            "complete"
            if not failures and len(events) == candidate_events
            else "incomplete"
        ),
        "membership_source": str(history_path),
        "authorized_setup_directions": [
            {"setup": setup, "direction": direction}
            for setup, direction in sorted(allowed)
        ],
        "candidate_events": candidate_events,
        "metadata_events": len(events),
        "metadata_missing_events": candidate_events - len(events),
        "labeled_events": len(labeled),
        "symbols": int(labeled["symbol"].nunique()) if len(labeled) else 0,
        "failures": failures,
    }
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, default=str))
    return result


if __name__ == "__main__":
    run()
