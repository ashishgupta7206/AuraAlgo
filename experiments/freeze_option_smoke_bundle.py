"""Freeze exact CALL, PUT, and expiry-roll no-network smoke plans."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_option_labels import (
    DAILY_MEMBERSHIP,
    DEFAULT_EVENTS,
    UNDERLYING_ROOT,
)
from experiments.freeze_mover_option_plan import CODE_SOURCES
from kronos_dhan.historical_option_dataset import (
    LABEL_ENGINE_VERSION,
    PREREGISTERED_MONEYNESS_VARIANTS,
)


SMOKE_FREEZE_VERSION = "latency_corrected_option_smoke_freeze_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "bytes": int(resolved.stat().st_size),
    }


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()


def _candidate_signal_complete(value: Any) -> Any:
    candidate = json.loads(value) if isinstance(value, str) else value
    if not isinstance(candidate, Mapping):
        raise ValueError("plan candidate must be a mapping or JSON object")
    return candidate["signal_complete_time"]


def freeze_smokes(
    manifests: list[Path],
    *,
    output_root: Path,
) -> dict[str, Any]:
    if len(manifests) != 3:
        raise ValueError("exactly three smoke manifests are required")
    smoke_records = []
    option_types: set[str] = set()
    roll_rows = 0
    setup_ids: set[str] = set()
    for manifest_path in manifests:
        manifest_path = Path(manifest_path).resolve()
        summary_path = manifest_path.parent / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        frame = pd.read_parquet(manifest_path)
        checks = {
            "plan_only": (
                summary.get("status") == "plan_only"
                and summary.get("plan_only") is True
            ),
            "capped_exact_setup": (
                int(summary.get("max_events", -1)) == 1
                and summary.get("selection_setup_candidate_id")
            ),
            "zero_network": int(
                summary.get("network_requests_made", -1)
            )
            == 0,
            "ledger_final": summary.get("setup_ledger_final") is True,
            "historical_only": (
                summary.get("historical_endpoint_only") is True
                and summary.get("orders_or_live_quotes_used") is False
            ),
            "engine": summary.get("label_engine_version")
            == LABEL_ENGINE_VERSION,
            "two_planned_variants": (
                len(frame) == 2
                and frame["archive_status"].astype(str).eq("planned").all()
                and set(frame["moneyness_variant"].astype(str))
                == set(PREREGISTERED_MONEYNESS_VARIANTS)
            ),
            "strict_plus_one_entry": (
                pd.to_datetime(frame["underlying_entry_time"])
                .sub(
                    pd.to_datetime(
                        frame["candidate"].map(
                            _candidate_signal_complete
                        )
                    )
                )
                .eq(pd.Timedelta(minutes=1))
                .all()
            ),
        }
        if not all(checks.values()):
            raise ValueError(
                f"smoke plan failed freeze checks: {checks}"
            )
        setup_id = str(summary["selection_setup_candidate_id"])
        setup_ids.add(setup_id)
        option_types.update(
            frame["option_type"].astype(str).str.upper()
        )
        roll_rows += int(
            frame["request_crosses_front_expiry"]
            .fillna(False)
            .astype(bool)
            .sum()
        )
        command = (
            ".venv\\Scripts\\python.exe -u "
            "experiments\\build_mover_option_labels.py "
            f'--setup-candidate-id "{setup_id}" '
            "--max-events 1 --max-network-requests 28"
        )
        smoke_records.append(
            {
                "setup_candidate_id": setup_id,
                "option_type": str(frame.iloc[0]["option_type"]).upper(),
                "request_crosses_front_expiry": bool(
                    frame["request_crosses_front_expiry"]
                    .fillna(False)
                    .astype(bool)
                    .any()
                ),
                "manifest": _record(manifest_path),
                "summary": _record(summary_path),
                "input_fingerprints": sorted(
                    frame["input_fingerprint"].astype(str)
                ),
                "command": command,
                "checks": checks,
            }
        )
    if (
        option_types != {"CALL", "PUT"}
        or roll_rows < 2
        or len(setup_ids) != 3
    ):
        raise ValueError(
            "bundle must cover distinct CALL, PUT, and two-variant expiry roll"
        )
    code_files = tuple(CODE_SOURCES) + (
        "experiments/freeze_option_smoke_bundle.py",
    )
    payload: dict[str, Any] = {
        "smoke_freeze_version": SMOKE_FREEZE_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "frozen_smoke_ready",
        "label_engine_version": LABEL_ENGINE_VERSION,
        "moneyness_variants": list(PREREGISTERED_MONEYNESS_VARIANTS),
        "smokes": smoke_records,
        "code_sources": {
            relative: _record(ROOT / relative)
            for relative in code_files
        },
        "data_sources": {
            "setup_events": _record(DEFAULT_EVENTS),
            "setup_summary": _record(DEFAULT_EVENTS.parent / "summary.json"),
            "daily_membership": _record(DAILY_MEMBERSHIP),
            "minute_manifest": _record(
                UNDERLYING_ROOT / "download_manifest.csv"
            ),
        },
        "network_requests_made": 0,
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
    }
    digest = hashlib.sha256(_canonical(payload)).hexdigest()
    payload["payload_sha256"] = digest
    payload["freeze_id"] = digest[:24]
    destination = (
        Path(output_root).resolve()
        / f"frozen_smoke_bundle_{digest[:24]}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    payload["audit_path"] = str(destination)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan-manifest",
        action="append",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = freeze_smokes(
        args.plan_manifest,
        output_root=args.output_root,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
