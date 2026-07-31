"""Freeze and verify provenance for the full no-network mover option plan.

The long-running planner predates code-source hashes in its own summary.  This
tool therefore creates one exclusive, immutable audit beside the completed
manifest.  The audit binds:

* the exact plan manifest and summary bytes;
* every setup, membership, and minute-data source declared by the summary;
* the exact local source files used by planning and historical acquisition;
* full-scope row/variant/identity checks.

It performs no network calls and imports no order or live-market capability.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_option_labels import (
    DAILY_MEMBERSHIP,
    DEFAULT_EVENTS,
    PROCESSING_ORDER,
    UNDERLYING_ROOT,
    _ordered_events,
)
from kronos_dhan.historical_option_dataset import (
    COST_MODEL_POLICY,
    LABEL_ENGINE_VERSION,
    PREREGISTERED_MONEYNESS_VARIANTS,
)


FREEZE_AUDIT_VERSION = "mover_option_plan_freeze_v1"
CODE_SOURCES = (
    "experiments/build_mover_option_labels.py",
    "experiments/freeze_mover_option_plan.py",
    "experiments/select_mover_option_smoke_cases.py",
    "experiments/supervise_mover_option_history.py",
    "experiments/supervise_frozen_mover_option_history.py",
    "kronos_dhan/historical_option_dataset.py",
    "kronos_dhan/option_counterfactual.py",
    "kronos_dhan/option_costs.py",
    "kronos_dhan/dhan_client.py",
    "kronos_dhan/option_history.py",
    "kronos_dhan/adaptive_option_history.py",
    "kronos_dhan/minute_csv.py",
    "kronos_dhan/fno_history.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()


def _all_setups_have_expected_variants(
    variants_by_setup: pd.Series,
    expected_variants: tuple[str, ...],
) -> bool:
    """Compare each tuple as one scalar, not as a pandas-aligned vector."""

    return bool(
        variants_by_setup.map(
            lambda value: tuple(value) == expected_variants
        ).all()
    )


def _hash_record(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "bytes": int(resolved.stat().st_size),
    }


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _declared_data_sources(summary: Mapping[str, Any]) -> dict[str, Path]:
    setup_summary = DEFAULT_EVENTS.parent / "summary.json"
    setup = json.loads(setup_summary.read_text(encoding="utf-8"))
    declared = {
        "setup_events": DEFAULT_EVENTS,
        "setup_summary": setup_summary,
        "daily_membership": DAILY_MEMBERSHIP,
        "minute_manifest": UNDERLYING_ROOT / "download_manifest.csv",
    }
    for key in (
        "input_episodes_path",
        "input_cash_reference_path",
        "input_minute_manifest_path",
        "input_minute_summary_path",
        "entry_validation_source",
        "holding_validation_source",
        "holding_requirements_source",
    ):
        raw = setup.get(key)
        if raw:
            declared[f"setup_declared:{key}"] = Path(raw)
    return declared


def _manifest_audit(
    plan_manifest: Path,
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    required_columns = {
        "setup_candidate_id",
        "candidate_id",
        "moneyness_variant",
        "archive_status",
        "label_engine_version",
        "cost_model_policy",
        "historical_only",
        "orders_or_live_quotes_used",
    }
    frame = pd.read_parquet(
        plan_manifest,
        columns=sorted(required_columns),
    )
    events = _ordered_events(pd.read_parquet(DEFAULT_EVENTS))
    expected_ids = set(events["setup_candidate_id"].astype(str))
    manifest_ids = set(frame["setup_candidate_id"].astype(str))
    variants_by_setup = (
        frame.groupby("setup_candidate_id", sort=False)["moneyness_variant"]
        .agg(lambda values: tuple(sorted(map(str, values))))
    )
    expected_variants = tuple(sorted(PREREGISTERED_MONEYNESS_VARIANTS))
    status_values = set(frame["archive_status"].astype(str))
    allowed_plan_statuses = {
        "planned",
        "diagnostic_no_fetch",
        "unavailable",
        "censored",
    }
    checks = {
        "manifest_required_columns_present": required_columns.issubset(
            frame.columns
        ),
        "summary_is_complete_full_scope_plan_only": (
            summary.get("status") == "plan_only"
            and summary.get("plan_only") is True
            and summary.get("full_history_confirmed") is True
            and summary.get("full_history_scope_verified") is True
        ),
        "summary_declares_final_setup_ledger": (
            summary.get("setup_ledger_final") is True
        ),
        "summary_declares_zero_network_requests": (
            int(summary.get("network_requests_made", -1)) == 0
        ),
        "summary_declares_historical_only_no_orders": (
            summary.get("historical_endpoint_only") is True
            and summary.get("orders_or_live_quotes_used") is False
        ),
        "summary_engine_matches_current": (
            summary.get("label_engine_version") == LABEL_ENGINE_VERSION
            and summary.get("cost_model_policy") == COST_MODEL_POLICY
            and summary.get("processing_order") == PROCESSING_ORDER
        ),
        "summary_variants_match_current": (
            tuple(summary.get("moneyness_variants", ()))
            == PREREGISTERED_MONEYNESS_VARIANTS
        ),
        "summary_source_hashes_match_current": (
            summary.get("events_source_sha256") == _sha256(DEFAULT_EVENTS)
            and summary.get("membership_source_sha256")
            == _sha256(DAILY_MEMBERSHIP)
            and summary.get("setup_summary_sha256")
            == _sha256(DEFAULT_EVENTS.parent / "summary.json")
            and summary.get("minute_manifest_sha256")
            == _sha256(UNDERLYING_ROOT / "download_manifest.csv")
        ),
        "row_count_is_exact": (
            len(frame)
            == len(events) * len(PREREGISTERED_MONEYNESS_VARIANTS)
            == int(summary.get("label_variants_requested", -1))
            == int(summary.get("label_variants_processed", -2))
        ),
        "setup_id_set_is_exact": manifest_ids == expected_ids,
        "one_row_per_setup_variant": (
            len(variants_by_setup) == len(expected_ids)
            and _all_setups_have_expected_variants(
                variants_by_setup,
                expected_variants,
            )
        ),
        "setup_and_variant_candidate_ids_are_unique": (
            not frame["candidate_id"].astype(str).duplicated().any()
        ),
        "plan_statuses_are_closed_world": status_values.issubset(
            allowed_plan_statuses
        ),
        "every_row_declares_frozen_engine_and_cost_policy": (
            frame["label_engine_version"].astype(str).eq(
                LABEL_ENGINE_VERSION
            ).all()
            and frame["cost_model_policy"].astype(str).eq(
                COST_MODEL_POLICY
            ).all()
        ),
        "every_row_is_historical_only_no_orders": (
            frame["historical_only"].eq(True).all()  # noqa: E712
            and frame["orders_or_live_quotes_used"].eq(False).all()  # noqa: E712
        ),
    }
    # Pandas reductions may return numpy.bool_, which is truth-compatible but
    # intentionally rejected by the strict standard-library JSON encoder.
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "final": bool(all(checks.values())),
        "checks": checks,
        "rows": int(len(frame)),
        "setup_events": int(len(events)),
        "planned_rows": int(frame["archive_status"].eq("planned").sum()),
        "diagnostic_rows": int(
            frame["archive_status"].ne("planned").sum()
        ),
        "archive_status_counts": {
            str(key): int(value)
            for key, value in frame["archive_status"]
            .value_counts(dropna=False)
            .items()
        },
    }


def freeze_plan(
    plan_manifest: Path,
    *,
    output: Path | None = None,
) -> dict[str, Any]:
    plan_manifest = Path(plan_manifest).resolve()
    if not plan_manifest.is_file():
        raise FileNotFoundError(plan_manifest)
    summary_path = plan_manifest.parent / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest_audit = _manifest_audit(plan_manifest, summary)
    if not manifest_audit["final"]:
        raise ValueError(
            "plan manifest failed freeze audit: "
            f"{manifest_audit['checks']}"
        )

    code_sources = {
        relative: _hash_record(ROOT / relative)
        for relative in CODE_SOURCES
    }
    data_sources = {
        name: _hash_record(path)
        for name, path in _declared_data_sources(summary).items()
    }
    artifacts = {
        "plan_manifest": _hash_record(plan_manifest),
        "plan_summary": _hash_record(summary_path),
    }
    payload: dict[str, Any] = {
        "freeze_audit_version": FREEZE_AUDIT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "frozen",
        "manifest_audit": manifest_audit,
        "artifacts": artifacts,
        "data_sources": data_sources,
        "code_sources": code_sources,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": _package_version("pandas"),
            "numpy": _package_version("numpy"),
            "pyarrow": _package_version("pyarrow"),
        },
        "historical_endpoint_only": True,
        "orders_or_live_quotes_used": False,
    }
    payload_sha256 = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    payload["payload_sha256"] = payload_sha256
    payload["freeze_id"] = payload_sha256[:24]
    destination = Path(
        output
        or (
            plan_manifest.parent
            / f"frozen_plan_provenance_{payload_sha256[:24]}.json"
        )
    ).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    payload["audit_path"] = str(destination)
    return payload


def verify_frozen_plan(audit_path: Path) -> dict[str, Any]:
    audit_path = Path(audit_path).resolve()
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    stored_digest = str(payload.get("payload_sha256", ""))
    stored_freeze_id = str(payload.get("freeze_id", ""))
    digest_payload = {
        key: value
        for key, value in payload.items()
        if key not in {"payload_sha256", "freeze_id", "audit_path"}
    }
    actual_digest = hashlib.sha256(
        _canonical_bytes(digest_payload)
    ).hexdigest()
    if (
        payload.get("freeze_audit_version") != FREEZE_AUDIT_VERSION
        or stored_digest != actual_digest
        or stored_freeze_id != actual_digest[:24]
        or payload.get("status") != "frozen"
        or payload.get("manifest_audit", {}).get("final") is not True
    ):
        raise ValueError("frozen plan audit payload is invalid")
    for section in ("artifacts", "data_sources", "code_sources"):
        records = payload.get(section)
        if not isinstance(records, Mapping) or not records:
            raise ValueError(f"frozen plan audit lacks {section}")
        for name, record in records.items():
            path = Path(record["path"])
            if (
                not path.is_file()
                or int(path.stat().st_size) != int(record["bytes"])
                or _sha256(path) != record["sha256"]
            ):
                raise ValueError(
                    f"frozen plan provenance drift: {section}:{name}"
                )
    payload["audit_path"] = str(audit_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if bool(args.plan_manifest) == bool(args.verify):
        parser.error("choose exactly one of --plan-manifest or --verify")
    result = (
        verify_frozen_plan(args.verify)
        if args.verify
        else freeze_plan(args.plan_manifest, output=args.output)
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
