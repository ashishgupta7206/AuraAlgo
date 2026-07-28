"""Build deterministic, resumable Kronos features for NIFTY option sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.kronos_model import KronosForecaster

INDEX_DATA = ROOT / "data_cache" / "index_option_research" / "NIFTY_5m.parquet"
OPTION_FEATURES = ROOT / "data_cache" / "options_long_premium" / "features.parquet"
OUT = ROOT / "data_cache" / "index_option_research" / "kronos_5m_12"
SCHEMA = 1
CONTEXT = 512
HORIZON = 12


def _git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _hf_snapshots(repo_id: str) -> list[str]:
    snapshots = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
    )
    if not snapshots.exists():
        return []
    return sorted(path.name for path in snapshots.iterdir() if path.is_dir())


def _context(frame: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    # The 15-minute candle labelled 10:00 completes at 10:15.  The last fully
    # known five-minute candle at that decision is therefore labelled 10:10.
    cutoff = day.normalize() + pd.Timedelta(hours=10, minutes=10)
    return frame.loc[frame.index <= cutoff].tail(CONTEXT).copy()


def _cache_file(day: pd.Timestamp, paths: int, model: str) -> Path:
    safe_model = model.replace("/", "_")
    return OUT / f"{day.date()}_p{paths}_{safe_model}_s{SCHEMA}.json"


def run(
    *,
    start: str,
    end: str,
    paths: int,
    batch_size: int,
    refresh: bool = False,
) -> pd.DataFrame:
    if paths < 2 or batch_size < 1:
        raise ValueError("paths must be >=2 and batch_size must be positive")
    cfg = load_config()["kronos"]
    model_name = str(cfg["model"])
    index = pd.read_parquet(INDEX_DATA).sort_index()
    index.index = pd.DatetimeIndex(pd.to_datetime(index.index), name="time")
    index["amount"] = index["close"] * index["volume"]
    option_features = pd.read_parquet(OPTION_FEATURES)
    option_days = pd.to_datetime(option_features["date"]).dt.normalize()
    days = sorted(
        {
            day
            for day in option_days
            if pd.Timestamp(start) <= day <= pd.Timestamp(end)
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    missing: list[tuple[pd.Timestamp, pd.DataFrame, Path]] = []
    for day in days:
        path = _cache_file(day, paths, model_name)
        if path.exists() and not refresh:
            continue
        frame = _context(index, day)
        if len(frame) != CONTEXT:
            continue
        missing.append((day, frame, path))

    print(
        f"Kronos sessions={len(days)} cached={len(days)-len(missing)} "
        f"missing={len(missing)} paths={paths} batch={batch_size}",
        flush=True,
    )
    if missing:
        forecaster = KronosForecaster(cfg)
        for offset in range(0, len(missing), batch_size):
            chunk = missing[offset : offset + batch_size]
            started = time.perf_counter()
            distributions = forecaster.forecast_distributions_batch(
                [item[1] for item in chunk],
                "5m",
                HORIZON,
                path_count=paths,
            )
            for (day, _, path), distribution in zip(chunk, distributions):
                if distribution is None:
                    continue
                payload = {
                    "schema": SCHEMA,
                    "date": day.date().isoformat(),
                    "model": model_name,
                    "random_seed": int(cfg.get("random_seed", 20260728)),
                    "context_bars": CONTEXT,
                    "horizon_bars": HORIZON,
                    "path_count": paths,
                    "p_terminal_up": distribution.p_terminal_up,
                    "terminal_q10_pct": distribution.terminal_q10_pct,
                    "terminal_q50_pct": distribution.terminal_q50_pct,
                    "terminal_q90_pct": distribution.terminal_q90_pct,
                    "rv_q50_pct": distribution.rv_q50_pct,
                    "range_q50_pct": distribution.range_q50_pct,
                }
                path.write_text(
                    json.dumps(payload, sort_keys=True),
                    encoding="utf-8",
                )
            print(
                f"{min(offset+len(chunk), len(missing))}/{len(missing)} "
                f"elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )

    rows = []
    for day in days:
        path = _cache_file(day, paths, model_name)
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    output = pd.DataFrame(rows)
    if not output.empty:
        output["date"] = pd.to_datetime(output["date"])
        output = output.sort_values("date").reset_index(drop=True)
    output_path = (
        ROOT
        / "data_cache"
        / "index_option_research"
        / f"kronos_5m_12_p{paths}.parquet"
    )
    output.to_parquet(output_path, index=False)
    summary = {
        "status": "complete" if len(output) == len(days) else "incomplete",
        "requested_sessions": len(days),
        "forecast_sessions": len(output),
        "missing_sessions": len(days) - len(output),
        "paths": paths,
        "batch_size": batch_size,
        "model": model_name,
        "random_seed": int(cfg.get("random_seed", 20260728)),
        "kronos_repository_commit": _git_revision(ROOT / "vendor" / "Kronos"),
        "model_snapshots": _hf_snapshots(model_name),
        "tokenizer_snapshots": _hf_snapshots(str(cfg["tokenizer"])),
        "context_bars": CONTEXT,
        "horizon_bars": HORIZON,
        "output": str(output_path),
    }
    (
        ROOT
        / "data_cache"
        / "index_option_research"
        / f"kronos_5m_12_p{paths}_summary.json"
    ).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-07-27")
    parser.add_argument("--paths", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(
        start=args.start,
        end=args.end,
        paths=args.paths,
        batch_size=args.batch_size,
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
