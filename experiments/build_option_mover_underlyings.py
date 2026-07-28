"""Download and audit five-minute histories for the point-in-time F&O universe."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.dhan_client import DhanClient
from kronos_dhan.fno_history import map_history_to_dhan_master

FNO_HISTORY_DIR = CACHE_DIR / "fno_history"
MASTER = CACHE_DIR / "api-scrip-master.csv"
OUT = CACHE_DIR / "option_mover" / "full_underlyings"


def _clean(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index), name="time")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[(out.index >= start) & (out.index < end + pd.Timedelta(days=1))]
    minutes = out.index.hour * 60 + out.index.minute
    out = out[(minutes >= 9 * 60 + 15) & (minutes < 15 * 60 + 30)]
    numeric = ["open", "high", "low", "close", "volume"]
    for column in numeric:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[
        (out["open"] > 0)
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
        & (out["low"] > 0)
        & (out["volume"] >= 0)
    ]
    return out


def _fetch_one(
    cfg: dict,
    security_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: bool,
) -> dict:
    path = OUT / f"{security_id}_5m.parquet"
    expected_weekdays = len(pd.bdate_range(start, end))
    cached = pd.DataFrame()
    if path.exists() and not refresh:
        cached = _clean(pd.read_parquet(path), start, end)
    cached_sessions = (
        pd.DatetimeIndex(cached.index).normalize().nunique() if len(cached) else 0
    )
    cache_date_coverage = (
        cached_sessions / expected_weekdays if expected_weekdays else 0.0
    )
    if refresh or cache_date_coverage < 0.85:
        client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
        fetched = client.intraday_history_range(
            str(security_id),
            5,
            start.date(),
            end.date(),
            "NSE_EQ",
            "EQUITY",
        )
        fetched = _clean(fetched, start, end)
        frame = pd.concat([cached, fetched])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        OUT.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        source = "dhan"
    else:
        frame = cached
        source = "cache"
    sessions = pd.DatetimeIndex(frame.index).normalize().nunique() if len(frame) else 0
    expected_full_bars = sessions * 75
    return {
        "security_id": security_id,
        "rows": len(frame),
        "sessions": sessions,
        "bar_coverage": len(frame) / expected_full_bars if expected_full_bars else 0.0,
        "date_coverage": sessions / expected_weekdays if expected_weekdays else 0.0,
        "first_bar": frame.index.min() if len(frame) else pd.NaT,
        "last_bar": frame.index.max() if len(frame) else pd.NaT,
        "source": source,
        "error": "",
    }


def run(
    start: str,
    end: str,
    *,
    workers: int = 4,
    refresh: bool = False,
    max_symbols: int | None = None,
) -> dict:
    cfg = load_config()
    daily_history = FNO_HISTORY_DIR / "daily_membership.parquet"
    history_path = (
        daily_history
        if daily_history.exists()
        else FNO_HISTORY_DIR / "monthly_membership.parquet"
    )
    history = pd.read_parquet(history_path)
    history = history[
        (history["date"] <= pd.Timestamp(end))
        & (history["date"] + pd.offsets.MonthEnd(1) >= pd.Timestamp(start))
    ]
    master = pd.read_csv(MASTER, low_memory=False)
    mapping = map_history_to_dhan_master(history, master)
    OUT.mkdir(parents=True, exist_ok=True)
    mapping.to_parquet(OUT / "symbol_mapping.parquet", index=False)
    resolved = mapping.dropna(subset=["security_id"]).copy()
    resolved["security_id"] = resolved["security_id"].astype(int)
    membership_ids = history.merge(
        resolved[["historical_symbol", "security_id"]],
        left_on="symbol",
        right_on="historical_symbol",
        how="inner",
    )
    first_membership = (
        membership_ids.groupby("security_id")["date"].min().to_dict()
    )
    last_membership = (
        membership_ids.groupby("security_id")["date"].max().to_dict()
    )
    if history_path.name.startswith("monthly_"):
        last_membership = {
            security_id: pd.Timestamp(day) + pd.offsets.MonthEnd(0)
            for security_id, day in last_membership.items()
        }
    ids = sorted(resolved["security_id"].unique())
    if max_symbols:
        ids = ids[:max_symbols]
    audit = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                _fetch_one,
                cfg,
                security_id,
                max(
                    pd.Timestamp(start),
                    pd.Timestamp(first_membership.get(security_id, start)),
                ),
                min(
                    pd.Timestamp(end),
                    pd.Timestamp(last_membership.get(security_id, end)),
                ),
                refresh,
            ): security_id
            for security_id in ids
        }
        for number, future in enumerate(as_completed(futures), 1):
            security_id = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "security_id": security_id,
                    "rows": 0,
                    "sessions": 0,
                    "bar_coverage": 0.0,
                    "first_bar": pd.NaT,
                    "last_bar": pd.NaT,
                    "source": "failed",
                    "error": str(exc)[:500],
                }
            audit.append(row)
            print(
                f"{number}/{len(ids)} security={security_id} "
                f"rows={row['rows']} bars={row['bar_coverage']:.3f} "
                f"dates={row.get('date_coverage', 0):.3f}",
                flush=True,
            )
    audit_frame = pd.DataFrame(audit).sort_values("security_id")
    audit_frame.to_parquet(OUT / "audit.parquet", index=False)
    result = {
        "status": "complete",
        "start": start,
        "end": end,
        "membership_source": str(history_path),
        "historical_symbols": len(mapping),
        "direct_symbols": int(mapping["resolution"].eq("direct").sum()),
        "rename_aliases": int(mapping["resolution"].eq("rename_alias").sum()),
        "retired_security_ids": int(
            mapping["resolution"].eq("retired_security_id").sum()
        ),
        "unresolved_symbols": mapping.loc[
            mapping["resolution"].eq("unresolved"), "historical_symbol"
        ].tolist(),
        "unique_security_ids_requested": len(ids),
        "successful_ids": int(
            (audit_frame["rows"].gt(0) & audit_frame["date_coverage"].ge(0.85)).sum()
        ),
        "failed_ids": int(
            (audit_frame["rows"].eq(0) | audit_frame["date_coverage"].lt(0.85)).sum()
        ),
        "median_bar_coverage": float(
            audit_frame.loc[audit_frame["rows"].gt(0), "bar_coverage"].median()
        ),
        "median_date_coverage": float(
            audit_frame.loc[audit_frame["rows"].gt(0), "date_coverage"].median()
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, default=str))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=pd.Timestamp.now().date().isoformat())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-symbols", type=int)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(
        args.start,
        args.end,
        workers=args.workers,
        max_symbols=args.max_symbols,
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
