"""Build the official point-in-time NSE stock F&O metadata table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR
from kronos_dhan.fno_history import build_monthly_history

OUT = CACHE_DIR / "fno_history"


def run(start: str, end: str, refresh: bool = False) -> dict:
    history, manifest = build_monthly_history(start, end, refresh=refresh)
    OUT.mkdir(parents=True, exist_ok=True)
    history_path = OUT / "monthly_membership.parquet"
    manifest_path = OUT / "monthly_manifest.csv"
    history.to_parquet(history_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    changes = (
        history.sort_values(["symbol", "date"])
        .groupby("symbol", group_keys=False)
        .apply(
            lambda group: group[
                group["lot_size"].ne(group["lot_size"].shift())
                | group["strike_interval"].ne(group["strike_interval"].shift())
            ],
            include_groups=False,
        )
        if not history.empty
        else pd.DataFrame()
    )
    changes.to_parquet(OUT / "contract_changes.parquet", index=False)
    digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
    result = {
        "status": "complete" if not history.empty else "no_data",
        "start": start,
        "end": end,
        "months_requested": len(manifest),
        "months_loaded": int(manifest["symbols"].gt(0).sum()) if len(manifest) else 0,
        "snapshots": int(history["date"].nunique()) if len(history) else 0,
        "unique_symbols": int(history["symbol"].nunique()) if len(history) else 0,
        "rows": len(history),
        "reported_lot_rows": int(history["lot_source"].eq("reported").sum()) if len(history) else 0,
        "open_interest_gcd_lot_rows": int(
            history["lot_source"].eq("open_interest_gcd").sum()
        ) if len(history) else 0,
        "inferred_lot_rows": int(history["lot_source"].eq("turnover_inferred").sum()) if len(history) else 0,
        "missing_lot_rows": int(history["lot_size"].isna().sum()) if len(history) else 0,
        "missing_strike_interval_rows": int(history["strike_interval"].isna().sum()) if len(history) else 0,
        "sha256": digest,
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=pd.Timestamp.now().date().isoformat())
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(args.start, args.end, args.refresh)


if __name__ == "__main__":
    main()
