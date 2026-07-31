"""Wait for completed replays, then run the final frozen verdict audit."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPLAY_ROOT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_portfolio_replays"
)
CONTINUATION_STATE = (
    REPLAY_ROOT / "frozen_pipeline_continuation_state.json"
)
FINAL_VERDICT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "frozen_pipeline_final_verdict.json"
)
DEFAULT_STATE = REPLAY_ROOT / "frozen_pipeline_finalizer_state.json"
DEFAULT_LOG = REPLAY_ROOT / "frozen_pipeline_finalizer.log"
READY_STATUSES = {
    "complete_pending_manual_evidence_audit",
    "complete_final_verdict",
}
ERROR_STATUSES = {
    "stopped_error",
    "failed",
    "failed_completion_audit",
}


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def completed_verdict() -> dict[str, Any] | None:
    verdict = read_json(FINAL_VERDICT)
    if (
        verdict
        and verdict.get("status") == "complete"
        and verdict.get("historical_backtest_complete") is True
        and verdict.get("promotion_verdict")
        in {"REJECT", "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"}
        and verdict.get("live_trading_authorized") is False
        and verdict.get("order_endpoints_authorized") is False
    ):
        return verdict
    return None


def run(
    *,
    state_path: Path = DEFAULT_STATE,
    log_path: Path = DEFAULT_LOG,
    poll_seconds: int = 60,
) -> dict[str, Any]:
    if poll_seconds < 10:
        raise ValueError("poll_seconds must be at least 10")
    while True:
        existing = completed_verdict()
        if existing:
            result = {
                "status": "complete",
                "promotion_verdict": existing["promotion_verdict"],
                "final_verdict": str(FINAL_VERDICT),
                "historical_backtest_complete": True,
                "live_trading_authorized": False,
                "order_endpoints_authorized": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            return result

        continuation = read_json(CONTINUATION_STATE)
        continuation_status = (
            str(continuation.get("status"))
            if continuation
            else "missing"
        )
        if continuation_status in ERROR_STATUSES:
            result = {
                "status": "stopped_upstream_error",
                "continuation_status": continuation_status,
                "continuation_state": str(CONTINUATION_STATE),
                "live_trading_authorized": False,
                "order_endpoints_authorized": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                "frozen pipeline continuation stopped before final audit"
            )
        if continuation_status not in READY_STATUSES:
            write_json_atomic(
                state_path,
                {
                    "status": "waiting_for_completed_replays",
                    "continuation_status": continuation_status,
                    "continuation_state": str(CONTINUATION_STATE),
                    "live_trading_authorized": False,
                    "order_endpoints_authorized": False,
                    "updated_at": datetime.now().astimezone().isoformat(),
                },
            )
            time.sleep(poll_seconds)
            continue

        write_json_atomic(
            state_path,
            {
                "status": "running_final_completion_audit",
                "continuation_status": continuation_status,
                "log_path": str(log_path),
                "live_trading_authorized": False,
                "order_endpoints_authorized": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            },
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "experiments"
                        / "audit_frozen_pipeline_verdict.py"
                    ),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode:
            result = {
                "status": "failed_completion_audit",
                "returncode": completed.returncode,
                "log_path": str(log_path),
                "live_trading_authorized": False,
                "order_endpoints_authorized": False,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
            write_json_atomic(state_path, result)
            raise RuntimeError(
                f"final completion audit failed; see {log_path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    result = run(
        state_path=args.state,
        log_path=args.log,
        poll_seconds=args.poll_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
