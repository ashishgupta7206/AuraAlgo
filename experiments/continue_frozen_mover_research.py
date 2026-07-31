"""Continue the frozen mover research pipeline after long jobs finish.

This process is deliberately research-only.  It waits for:

1. the complete checkpoint-grain Kronos feature experiment; and
2. the complete immutable historical option-label dataset.

It then runs the existing out-of-sample direction evaluator and one portfolio
replay per preregistered direction horizon.  It does not import the Dhan
client, call a network endpoint, or place/simulate an order.  A completed run
still requires a human/agent evidence audit before any promotion verdict is
accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "option_mover"

DEFAULT_FEATURE_EXPERIMENT = (
    CACHE
    / "kronos_first"
    / "features_checkpoint_refresh"
    / "full_fno_checkpoint_refresh_20240701_mini_p16_gpu-ca6fb0c35684"
)
DEFAULT_OPTION_LABEL_ROOT = (
    CACHE
    / "historical_option_labels"
    / "frozen_full_runs"
    / "freeze_c481976f42fd267e740cb99a"
)
DEFAULT_DIRECTION_OUTPUT = (
    CACHE
    / "kronos_first"
    / "direction_evaluations"
    / "full_fno_checkpoint_refresh_20240701_mini_p16_gpu-ca6fb0c35684"
    / "frozen_oos_20240701"
)
DEFAULT_REPLAY_ROOT = (
    CACHE
    / "historical_portfolio_replays"
    / "freeze_c481976f42fd267e740cb99a"
)
DEFAULT_STATE = (
    CACHE
    / "historical_portfolio_replays"
    / "frozen_pipeline_continuation_state.json"
)
AUDIT_ROOT = CACHE / "audits"
CHECKPOINT_AUDIT = AUDIT_ROOT / "running_checkpoint_kronos_audit.json"
OPTION_PROGRESS_AUDIT = AUDIT_ROOT / "frozen_option_plan_progress_audit.json"
EXPECTED_DIRECTION_LABEL_HORIZONS = {
    "short_15m": 15,
    "medium_60m": 60,
}
EXPECTED_OPTION_FREEZE_ID = "c481976f42fd267e740cb99a"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temp, path)


def feature_ready(root: Path) -> bool:
    summary = read_json(root / "summary.json")
    experiment = read_json(root / "experiment.json")
    return bool(
        summary
        and experiment
        and summary.get("status") == "complete"
        and summary.get("output_rows") == 40_631
        and summary.get("unique_checkpoint_candidate_ids") == 40_631
        and summary.get("experiment_fingerprint")
        == experiment.get("experiment_fingerprint")
        and summary.get("live_or_order_endpoints_used") is False
        and experiment.get("live_or_order_endpoints_used") is False
        and experiment.get("future_setup_or_option_data_used") is False
    )


def option_labels_ready(root: Path) -> bool:
    summary = read_json(root / "summary.json")
    if not summary:
        return False
    manifest = Path(str(summary.get("manifest_parquet", "")))
    csv = Path(str(summary.get("manifest_csv", "")))
    return bool(
        summary.get("status") == "complete"
        and summary.get("freeze_id") == EXPECTED_OPTION_FREEZE_ID
        and summary.get("rows") == 158_760
        and summary.get("terminal_integrity_audit", {}).get(
            "all_plan_rows_accounted_for"
        )
        is True
        and summary.get("historical_endpoint_only") is True
        and summary.get("orders_or_live_quotes_used") is False
        and manifest.is_file()
        and csv.is_file()
        and file_sha256(manifest)
        == summary.get("manifest_parquet_sha256")
        and file_sha256(csv) == summary.get("manifest_csv_sha256")
    )


def terminal_checkpoint_audit_ready(path: Path) -> bool:
    audit = read_json(path)
    snapshot = audit.get("snapshot", {}) if audit else {}
    return bool(
        audit
        and audit.get("status") == "pass"
        and snapshot.get("completed_batches")
        == snapshot.get("total_expected_batches")
        == 5_190
        and snapshot.get("completed_rows")
        == snapshot.get("total_expected_rows")
        == 40_631
    )


def terminal_option_audit_ready(path: Path) -> bool:
    audit = read_json(path)
    snapshot = audit.get("progress_snapshot", {}) if audit else {}
    return bool(
        audit
        and audit.get("status") == "pass"
        and snapshot.get("finalized_rows") == 158_760
        and snapshot.get("missing_label_files") == 0
        and snapshot.get("label_hash_failures") == 0
    )


def direction_ready(root: Path) -> bool:
    summary = read_json(root / "summary.json")
    if not summary:
        return False
    labels = summary.get("labels", {})
    predictions = summary.get("artifacts", {}).get(
        "oos_predictions_by_label", {}
    )
    exact_labels = bool(
        isinstance(labels, dict)
        and set(labels) == set(EXPECTED_DIRECTION_LABEL_HORIZONS)
        and all(
            isinstance(labels.get(name), dict)
            and labels[name].get("horizon_minutes") == horizon
            for name, horizon in EXPECTED_DIRECTION_LABEL_HORIZONS.items()
        )
    )
    exact_prediction_artifacts = bool(
        isinstance(predictions, dict)
        and set(predictions) == set(EXPECTED_DIRECTION_LABEL_HORIZONS)
        and all(Path(str(value)).is_file() for value in predictions.values())
    )
    return bool(
        summary.get("status") == "complete_research_only"
        and summary.get("fair_kronos_evaluation_cutoff_verified") is True
        and summary.get("common_support_challenger_selection_verified") is True
        and summary.get("builder_realized_columns_used") is False
        and summary.get("live_or_order_endpoints_used") is False
        and exact_labels
        and exact_prediction_artifacts
    )


def replay_ready(
    root: Path,
    *,
    expected_label: str | None = None,
) -> bool:
    summary = read_json(root / "summary.json")
    if not summary:
        return False
    verdict = summary.get("promotion_verdict")
    all_gates_pass = summary.get("promotion_all_gates_pass")
    gate_count = summary.get("promotion_gate_count")
    gate_pass_count = summary.get("promotion_gate_pass_count")
    verdict_matches_gates = bool(
        (
            verdict == "PROMOTE_TO_NO_ORDER_SHADOW_ONLY"
            and all_gates_pass is True
            and gate_count == gate_pass_count == 18
        )
        or (
            verdict == "REJECT"
            and all_gates_pass is False
            and gate_count == 18
            and isinstance(gate_pass_count, int)
            and 0 <= gate_pass_count < 18
        )
    )
    input_audit = summary.get("input_artifact_audit", {})
    horizon_matches = bool(
        expected_label is None
        or input_audit.get("directional_horizon") == expected_label
    )
    required_artifacts = (
        "promotion_gates.parquet",
        "policy_trial_inventory.json",
        "global_trial_inventory.json",
        "search_adjusted_sharpe.json",
        "frozen_fold_policies.parquet",
        "test_portfolio_accepted.parquet",
        "test_trade_cadence_by_session.parquet",
    )
    return bool(
        summary.get("status") == "historical_research_only"
        and verdict_matches_gates
        and horizon_matches
        and summary.get("global_trial_inventory_status") == "verified"
        and bool(summary.get("global_trial_inventory_sha256"))
        and summary.get("required_minimum_daily_trades") == 3
        and summary.get("no_forced_trade_policy") is True
        and summary.get("promotion_target") == "no_order_shadow_only"
        and summary.get("live_promotion_authorized") is False
        and summary.get("live_or_broker_api_used") is False
        and all((root / name).is_file() for name in required_artifacts)
    )


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(
            json.dumps(
                {
                    "event": "command_start",
                    "command": command,
                    "research_only": True,
                    "live_or_order_endpoints_used": False,
                }
            )
            + "\n"
        )
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(
            json.dumps(
                {
                    "event": "command_end",
                    "returncode": completed.returncode,
                }
            )
            + "\n"
        )
    if completed.returncode:
        raise RuntimeError(
            f"research stage failed with {completed.returncode}; "
            f"see {log_path}"
        )


def wait_until(
    predicate: Any,
    *,
    poll_seconds: int,
    state_path: Path,
    stage: str,
) -> None:
    while not predicate():
        write_json_atomic(
            state_path,
            {
                "status": "waiting",
                "stage": stage,
                "research_only": True,
                "live_or_order_endpoints_used": False,
                "updated_at_epoch": time.time(),
            },
        )
        time.sleep(poll_seconds)


def continue_pipeline(
    *,
    feature_experiment: Path,
    option_label_root: Path,
    direction_output: Path,
    replay_root: Path,
    state_path: Path,
    poll_seconds: int,
) -> dict[str, Any]:
    experiment = read_json(feature_experiment / "experiment.json")
    if not experiment:
        raise FileNotFoundError(
            f"feature experiment metadata missing: {feature_experiment}"
        )
    checkpoint_source = Path(str(experiment["checkpoint_source"]))
    start_date = str(experiment["start_date"])

    wait_until(
        lambda: feature_ready(feature_experiment),
        poll_seconds=poll_seconds,
        state_path=state_path,
        stage="checkpoint_kronos_features",
    )
    if not terminal_checkpoint_audit_ready(CHECKPOINT_AUDIT):
        write_json_atomic(
            state_path,
            {
                "status": "running",
                "stage": "terminal_checkpoint_kronos_audit",
                "research_only": True,
                "live_or_order_endpoints_used": False,
                "updated_at_epoch": time.time(),
            },
        )
        run_logged(
            [
                sys.executable,
                str(
                    ROOT
                    / "experiments"
                    / "audit_running_checkpoint_kronos.py"
                ),
                "--experiment",
                str(feature_experiment),
                "--output",
                str(CHECKPOINT_AUDIT),
            ],
            replay_root / "terminal_checkpoint_kronos_audit.log",
        )
    if not terminal_checkpoint_audit_ready(CHECKPOINT_AUDIT):
        raise ValueError("terminal checkpoint Kronos audit did not pass")
    if not direction_ready(direction_output):
        write_json_atomic(
            state_path,
            {
                "status": "running",
                "stage": "direction_evaluation",
                "research_only": True,
                "live_or_order_endpoints_used": False,
                "updated_at_epoch": time.time(),
            },
        )
        run_logged(
            [
                sys.executable,
                str(ROOT / "experiments" / "evaluate_mover_direction.py"),
                "--feature-experiment",
                str(feature_experiment),
                "--candidate-checkpoints",
                str(checkpoint_source),
                "--start-date",
                start_date,
                "--output",
                str(direction_output),
            ],
            replay_root / "direction_evaluation.log",
        )
    if not direction_ready(direction_output):
        raise ValueError("direction evaluation did not pass completion audit")

    wait_until(
        lambda: option_labels_ready(option_label_root),
        poll_seconds=poll_seconds,
        state_path=state_path,
        stage="frozen_option_labels",
    )
    if not terminal_option_audit_ready(OPTION_PROGRESS_AUDIT):
        write_json_atomic(
            state_path,
            {
                "status": "running",
                "stage": "terminal_option_progress_audit",
                "research_only": True,
                "live_or_order_endpoints_used": False,
                "updated_at_epoch": time.time(),
            },
        )
        run_logged(
            [
                sys.executable,
                str(
                    ROOT
                    / "experiments"
                    / "audit_frozen_option_plan_progress.py"
                ),
                "--output",
                str(OPTION_PROGRESS_AUDIT),
            ],
            replay_root / "terminal_option_progress_audit.log",
        )
    if not terminal_option_audit_ready(OPTION_PROGRESS_AUDIT):
        raise ValueError("terminal option progress audit did not pass")
    direction_summary = read_json(direction_output / "summary.json")
    option_summary = read_json(option_label_root / "summary.json")
    assert direction_summary is not None
    assert option_summary is not None
    predictions = direction_summary.get("artifacts", {}).get(
        "oos_predictions_by_label", {}
    )
    if (
        not isinstance(predictions, dict)
        or set(predictions) != set(EXPECTED_DIRECTION_LABEL_HORIZONS)
    ):
        raise ValueError(
            "direction summary must contain exactly the preregistered "
            "short_15m and medium_60m prediction artifacts"
        )
    label_manifest = Path(str(option_summary["manifest_parquet"]))

    replay_summaries: dict[str, Any] = {}
    for label_name, prediction_value in sorted(predictions.items()):
        output = replay_root / str(label_name)
        if not replay_ready(output, expected_label=str(label_name)):
            write_json_atomic(
                state_path,
                {
                    "status": "running",
                    "stage": f"portfolio_replay:{label_name}",
                    "research_only": True,
                    "live_or_order_endpoints_used": False,
                    "updated_at_epoch": time.time(),
                },
            )
            run_logged(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "experiments"
                        / "historical_mover_portfolio_replay.py"
                    ),
                    "--predictions",
                    str(prediction_value),
                    "--option-labels",
                    str(label_manifest),
                    "--output",
                    str(output),
                    "--minimum-required-daily-trades",
                    "3",
                ],
                replay_root / f"portfolio_replay_{label_name}.log",
            )
        if not replay_ready(output, expected_label=str(label_name)):
            raise ValueError(
                f"portfolio replay did not produce a verdict: {label_name}"
            )
        replay_summaries[str(label_name)] = read_json(
            output / "summary.json"
        )

    result = {
        "status": "complete_pending_manual_evidence_audit",
        "feature_experiment": str(feature_experiment),
        "direction_output": str(direction_output),
        "option_label_root": str(option_label_root),
        "replay_root": str(replay_root),
        "replay_verdicts": {
            key: value.get("promotion_verdict")
            for key, value in replay_summaries.items()
        },
        "research_only": True,
        "live_or_order_endpoints_used": False,
        "promotion_verdict": "PENDING_MANUAL_EVIDENCE_AUDIT",
        "updated_at_epoch": time.time(),
    }
    write_json_atomic(state_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-experiment",
        type=Path,
        default=DEFAULT_FEATURE_EXPERIMENT,
    )
    parser.add_argument(
        "--option-label-root",
        type=Path,
        default=DEFAULT_OPTION_LABEL_ROOT,
    )
    parser.add_argument(
        "--direction-output",
        type=Path,
        default=DEFAULT_DIRECTION_OUTPUT,
    )
    parser.add_argument(
        "--replay-root",
        type=Path,
        default=DEFAULT_REPLAY_ROOT,
    )
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.poll_seconds < 10:
        parser.error("--poll-seconds must be at least 10")
    result = continue_pipeline(
        feature_experiment=args.feature_experiment,
        option_label_root=args.option_label_root,
        direction_output=args.direction_output,
        replay_root=args.replay_root,
        state_path=args.state,
        poll_seconds=args.poll_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
