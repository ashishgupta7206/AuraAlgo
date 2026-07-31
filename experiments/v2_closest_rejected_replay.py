"""Run the pre-registered, offline V2 closest-rejected replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kronos_dhan.closest_rejected_v2 import (  # noqa: E402
    ClosestRejectedV2Config,
    compact_selection_audit,
    run_closest_rejected_v2,
)
from kronos_dhan.portfolio_replay import PortfolioReplayConfig  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        _json_safe(payload), indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(input_path: Path, output: Path, horizon_label: str) -> dict[str, Any]:
    input_path = input_path.resolve()
    output = output.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")

    source_summary_path = input_path.parent / "summary.json"
    if not source_summary_path.is_file():
        raise FileNotFoundError(
            f"V1 source summary is required beside input: {source_summary_path}"
        )
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    if source_summary.get("promotion_verdict") != "REJECT":
        raise ValueError("V2 requires a V1 source with promotion_verdict=REJECT")

    rows = pd.read_parquet(input_path)
    v2_config = ClosestRejectedV2Config()
    portfolio_config = PortfolioReplayConfig()
    result = run_closest_rejected_v2(
        rows,
        horizon_label=horizon_label,
        config=v2_config,
        portfolio_config=portfolio_config,
    )
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "selection_audit": compact_selection_audit(result.selection_audit),
        "selected_fallback_signals": compact_selection_audit(result.selected),
        "portfolio_decisions": result.portfolio.decisions,
        "portfolio_accepted": result.accepted,
        "portfolio_rejected": result.rejected,
        "portfolio_equity_curve": result.portfolio.equity_curve,
        "portfolio_daily_metrics": result.portfolio.daily_metrics,
        "portfolio_rejection_summary": result.portfolio.rejection_summary,
        "trade_cadence_by_session": result.cadence_by_session,
        "session_block_bootstrap_ci": result.bootstrap_ci,
        "accepted_trade_cost_stress": result.cost_stress,
    }
    for name, frame in tables.items():
        _write_parquet_atomic(frame, output / f"{name}.parquet")
    for name, frame in result.breakdowns.items():
        _write_parquet_atomic(frame, output / f"breakdown_{name}.parquet")

    summary = dict(result.summary)
    summary["source_v1_input"] = str(input_path)
    summary["source_v1_input_sha256"] = _sha256(input_path)
    summary["source_v1_summary"] = str(source_summary_path)
    summary["source_v1_summary_sha256"] = _sha256(source_summary_path)
    summary["v2_config"] = asdict(v2_config)
    summary["portfolio_config"] = asdict(portfolio_config)
    summary["artifacts"] = {
        path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in sorted(output.glob("*.parquet"))
    }
    _write_json_atomic(output / "summary.json", summary)
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon-label", required=True)
    args = parser.parse_args()
    run(args.input, args.output, args.horizon_label)


if __name__ == "__main__":
    main()
