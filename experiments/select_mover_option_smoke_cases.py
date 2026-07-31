"""Select exact no-network CALL, PUT, and expiry-roll smoke cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.historical_option_dataset import (
    PREREGISTERED_MONEYNESS_VARIANTS,
)
from kronos_dhan.minute_csv import write_json_atomic


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_smoke_cases(
    plan_manifest: Path,
    *,
    preferred_setup_candidate_ids: list[str] | None = None,
) -> dict:
    plan_manifest = Path(plan_manifest)
    summary_path = plan_manifest.parent / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = {
        "full_scope_plan_only": (
            summary.get("status") == "plan_only"
            and summary.get("plan_only") is True
            and summary.get("full_history_scope_verified") is True
        ),
        "setup_ledger_final": summary.get("setup_ledger_final") is True,
        "historical_only": summary.get("historical_endpoint_only") is True,
        "no_live_or_orders": (
            summary.get("orders_or_live_quotes_used") is False
        ),
        "all_plan_rows_emitted": int(
            summary.get("label_variants_processed", -1)
        )
        == int(summary.get("label_variants_requested", -2)),
    }
    if not all(checks.values()):
        raise ValueError(
            f"manifest is not a complete full-scope plan: {checks}"
        )
    frame = pd.read_parquet(plan_manifest)
    required = {
        "setup_candidate_id",
        "moneyness_variant",
        "option_type",
        "symbol",
        "signal_time",
        "archive_status",
        "request_crosses_front_expiry",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"plan manifest missing: {sorted(missing)}")
    planned = frame[
        frame["archive_status"].astype(str).eq("planned")
    ].copy()
    planned["signal_time"] = pd.to_datetime(
        planned["signal_time"],
        errors="coerce",
    )
    planned = planned[planned["signal_time"].notna()]
    groups: list[dict] = []
    for setup_candidate_id, group in planned.groupby(
        "setup_candidate_id",
        sort=False,
    ):
        variants = set(group["moneyness_variant"].astype(str))
        option_types = set(group["option_type"].astype(str).str.upper())
        if (
            variants != set(PREREGISTERED_MONEYNESS_VARIANTS)
            or len(option_types) != 1
        ):
            continue
        first = group.iloc[0]
        groups.append(
            {
                "setup_candidate_id": str(setup_candidate_id),
                "symbol": str(first["symbol"]),
                "session": pd.Timestamp(first["signal_time"])
                .normalize()
                .date()
                .isoformat(),
                "signal_time": pd.Timestamp(
                    first["signal_time"]
                ).isoformat(),
                "option_type": next(iter(option_types)),
                "request_crosses_front_expiry": bool(
                    group["request_crosses_front_expiry"]
                    .fillna(False)
                    .astype(bool)
                    .any()
                ),
            }
        )
    if not groups:
        raise ValueError("full plan has no fetchable two-variant setup")

    if preferred_setup_candidate_ids:
        preferred = list(dict.fromkeys(map(str, preferred_setup_candidate_ids)))
        if len(preferred) not in {2, 3}:
            raise ValueError(
                "preferred smoke selection must contain exactly 2 or 3 "
                "unique setup candidate ids"
            )
        by_id = {row["setup_candidate_id"]: row for row in groups}
        missing_preferred = [
            setup_id for setup_id in preferred if setup_id not in by_id
        ]
        if missing_preferred:
            raise ValueError(
                "preferred smoke cases are absent from the frozen plan: "
                f"{missing_preferred}"
            )
        selected = [by_id[setup_id] for setup_id in preferred]
        selected_types = {row["option_type"] for row in selected}
        if not {"CALL", "PUT"}.issubset(selected_types):
            raise ValueError(
                "preferred smoke cases must cover CALL and PUT"
            )
        if not any(
            row["request_crosses_front_expiry"] for row in selected
        ):
            raise ValueError(
                "preferred smoke cases must include a front-expiry roll"
            )
        selection_policy = (
            "explicit reviewed CALL/PUT/front-expiry cases bound to the "
            "complete frozen plan; each exact setup expands to ATM and ITM1"
        )
    else:
        selected = []
        for option_type in ("CALL", "PUT"):
            choice = next(
                (
                    row
                    for row in groups
                    if row["option_type"] == option_type
                ),
                None,
            )
            if choice is None:
                raise ValueError(
                    f"full plan has no {option_type} smoke case"
                )
            selected.append(choice)
        roll = next(
            (
                row
                for row in groups
                if row["request_crosses_front_expiry"]
            ),
            None,
        )
        if roll is None:
            raise ValueError("full plan has no expiry-roll smoke case")
        if roll["setup_candidate_id"] not in {
            row["setup_candidate_id"] for row in selected
        }:
            selected.append(roll)
        selection_policy = (
            "first fetchable CALL; first fetchable PUT; first front-expiry "
            "roll; each exact setup expands to ATM and ITM1"
        )

    for row in selected:
        candidate = row["setup_candidate_id"].replace('"', '`"')
        row["command"] = (
            ".venv\\Scripts\\python.exe -u "
            "experiments\\build_mover_option_labels.py "
            f"--setup-candidate-id \"{candidate}\" "
            "--max-events 1 --max-network-requests 28"
        )
    return {
        "status": "selected",
        "selection_policy": selection_policy,
        "plan_manifest": str(plan_manifest),
        "plan_manifest_sha256": _sha256(plan_manifest),
        "plan_summary": str(summary_path),
        "plan_summary_sha256": _sha256(summary_path),
        "maximum_network_requests_per_case": 28,
        "cases": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--preferred-setup-candidate-id",
        action="append",
        default=[],
        help=(
            "Repeat 2 or 3 times to bind already-reviewed CALL, PUT, and "
            "front-expiry smoke cases to the frozen plan."
        ),
    )
    args = parser.parse_args()
    result = select_smoke_cases(
        args.plan_manifest,
        preferred_setup_candidate_ids=(
            args.preferred_setup_candidate_id or None
        ),
    )
    output = args.output or (
        args.plan_manifest.parent / "selected_smoke_cases.json"
    )
    write_json_atomic(output, result)
    print(json.dumps({**result, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
