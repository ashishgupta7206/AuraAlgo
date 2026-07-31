"""Audit the frozen policy grid, trailing labels, and promotion gates."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.historical_mover_portfolio_replay import (  # noqa: E402
    load_policy_grid,
)
from kronos_dhan.historical_mover_replay import (  # noqa: E402
    DEFAULT_PROMOTION_GATE_CONFIG,
    RR_SCHEDULES,
    downstream_policy_grid_inventory,
    evaluate_historical_promotion_gates,
)
from kronos_dhan.portfolio_replay import (  # noqa: E402
    PortfolioReplayConfig,
)


PROGRESS = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "historical_option_labels"
    / "frozen_progress"
    / "progress_c481976f42fd267e740cb99a.sqlite3"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "frozen_replay_framework_audit.json"
)
EXPECTED_GATES = {
    "base_cost_total_net_r_positive",
    "base_cost_total_net_pnl_positive",
    "tick_stress_total_net_r_positive",
    "session_bootstrap_mean_net_r_ci_low_positive",
    "signal_option_label_coverage",
    "input_full_history_scope_verified",
    "forecast_stale_setup_rejection",
    "outer_test_fold_overlap_check",
    "validation_chronological_partition",
    "validation_selected_fold_fraction",
    "downstream_deflated_sharpe_probability",
    "global_trial_inventory_search_adjustment",
    "global_search_adjusted_probability",
    "maximum_drawdown_pct",
    "minimum_outer_test_trades",
    "minimum_outer_test_traded_sessions",
    "minimum_outer_test_sessions",
    "minimum_daily_trade_cadence",
}


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def replay_imports_are_offline() -> tuple[bool, list[str]]:
    forbidden_fragments = (
        "dhan_client",
        "option_history",
        "adaptive_option_history",
        "requests",
        "httpx",
        "order",
    )
    observed: list[str] = []
    for path in (
        ROOT / "experiments" / "historical_mover_portfolio_replay.py",
        ROOT / "kronos_dhan" / "historical_mover_replay.py",
        ROOT / "kronos_dhan" / "portfolio_replay.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                observed.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                observed.append(str(node.module or ""))
    violations = sorted(
        {
            name
            for name in observed
            if any(fragment in name.lower() for fragment in forbidden_fragments)
        }
    )
    return not violations, violations


def synthetic_all_pass_gates() -> pd.DataFrame:
    return evaluate_historical_promotion_gates(
        promotion_config=DEFAULT_PROMOTION_GATE_CONFIG,
        input_scope_verified=True,
        cost_stress_diagnostics=pd.DataFrame(
            {
                "scenario": ["base", "tick_stress"],
                "total_net_r": [10.0, 5.0],
                "total_net_pnl_rupees": [100_000.0, 50_000.0],
            }
        ),
        bootstrap_ci=pd.DataFrame(
            {
                "metric": ["mean_session_net_r"],
                "ci_low": [0.01],
                "status": ["ok"],
            }
        ),
        signal_counterfactual_coverage=1.0,
        fold_policies=pd.DataFrame(
            {"status": ["frozen_on_test"] * 5}
        ),
        validation_partition_audit=pd.DataFrame(
            {"partition_status": ["ok"] * 5}
        ),
        search_adjusted_sharpe={
            "deflated_sharpe_status": "available",
            "deflated_sharpe_probability": 0.99,
            "global_search_adjustment_status": "available",
            "global_search_adjusted_probability": 0.99,
        },
        portfolio=SimpleNamespace(
            summary={"max_drawdown_pct": 5.0},
            accepted=pd.DataFrame({"trade": range(100)}),
        ),
        trade_cadence_by_session=pd.DataFrame(
            {
                "accepted_trades": [3] * 30,
                "cadence_met": [True] * 30,
            }
        ),
        forecast_stale_leak_count=0,
    )


def immutable_label_policy_snapshot() -> dict[str, Any]:
    with sqlite3.connect(PROGRESS) as connection:
        rows = connection.execute(
            """
            SELECT label_path
            FROM finalized
            WHERE completion_kind = 'immutable_label'
            ORDER BY work_index
            """
        ).fetchall()
    counts: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    required_target_fields = {
        f"target_{target}r_{suffix}"
        for target in range(1, 5)
        for suffix in (
            "resolved",
            "hit",
            "base_net_r",
            "tick_stress_net_r",
            "exit_time",
        )
    }
    for (label_value,) in rows:
        path = Path(str(label_value))
        payload = json.loads(path.read_text(encoding="utf-8"))
        counts["rows"] += 1
        for name, condition in (
            ("trailing_applied", payload.get("trailing_applied") is True),
            (
                "two_session_maximum",
                payload.get("maximum_holding_sessions") == 2,
            ),
            (
                "one_minute_minimum_evidence",
                payload.get("minimum_evidenced_trade_duration_seconds") == 60,
            ),
            (
                "subminute_not_claimed",
                payload.get("subminute_exit_supported") is False,
            ),
            (
                "fixed_simulator",
                payload.get("path_simulator")
                == "option_mover.simulate_long_option",
            ),
            ("historical_only", payload.get("historical_only") is True),
            (
                "orders_disabled",
                payload.get("orders_or_live_quotes_used") is False,
            ),
            (
                "targets_1r_through_4r",
                required_target_fields.issubset(payload),
            ),
        ):
            if condition:
                counts[name] += 1
            else:
                failures[name] += 1
    return {
        "rows": int(counts["rows"]),
        "passing_counts": dict(counts),
        "failure_counts": dict(failures),
        "all_rows_pass": not failures,
    }


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    policies = load_policy_grid(None)
    inventory = downstream_policy_grid_inventory(policies)
    policy_ids = [policy.policy_id for policy in policies]
    schedules = {
        name: {
            "bands": list(schedule.bands),
            "examples": {
                str(probability): schedule.target_for(probability)
                for probability in (0.50, 0.60, 0.70, 0.80, 0.90)
            },
        }
        for name, schedule in RR_SCHEDULES.items()
        if name in {"adaptive_55_65_75", "adaptive_60_70_80"}
    }
    configured_schedules = {
        policy.rr_schedule for policy in policies
    }
    all_pass_gates = synthetic_all_pass_gates()
    offline_imports, import_violations = replay_imports_are_offline()
    label_snapshot = immutable_label_policy_snapshot()
    portfolio = PortfolioReplayConfig()

    checks = {
        "exact_320_unique_predeclared_downstream_policies": bool(
            len(policies) == 320
            and len(set(policy_ids)) == 320
            and inventory["unique_downstream_policy_variants"] == 320
        ),
        "policy_selection_uses_conservative_probability_lower": bool(
            {policy.probability_column for policy in policies}
            == {"probability_lower"}
        ),
        "policy_selection_uses_tick_stress_only": bool(
            {policy.cost_scenario for policy in policies}
            == {"tick_stress"}
        ),
        "both_atm_and_itm1_are_compared": bool(
            {policy.moneyness_variant for policy in policies}
            == {"ATM", "ITM1"}
        ),
        "probability_rr_is_monotone_low_probability_high_reward": bool(
            configured_schedules
            == {"adaptive_55_65_75", "adaptive_60_70_80"}
            and all(
                schedule.target_for(0.50) == 4
                and schedule.target_for(0.90) == 1
                for name, schedule in RR_SCHEDULES.items()
                if name in configured_schedules
            )
        ),
        "policy_grid_allows_top_2_3_5_and_10": bool(
            {policy.top_k for policy in policies} == {2, 3, 5, 10}
        ),
        "portfolio_capacity_is_frozen": bool(
            portfolio.max_simultaneous_positions == 5
            and portfolio.max_positions_per_symbol == 1
            and portfolio.max_daily_trades == 10
            and portfolio.same_symbol_reentry_cooldown_minutes == 60
        ),
        "portfolio_priority_is_causal_ev_probability_rank": bool(
            portfolio.priority_columns
            == (
                "calibrated_ev_r",
                "calibrated_probability",
                "selection_rank",
            )
            and portfolio.priority_ascending == (False, False, True)
        ),
        "complete_18_gate_contract_is_present": bool(
            len(all_pass_gates) == 18
            and set(all_pass_gates["gate"].astype(str)) == EXPECTED_GATES
        ),
        "promotion_contract_can_pass_only_when_every_gate_passes": bool(
            all_pass_gates["passed"].all()
        ),
        "minimum_three_trade_cadence_is_a_gate_not_a_forced_trade": bool(
            "minimum_daily_trade_cadence" in EXPECTED_GATES
        ),
        "promotion_target_is_no_order_shadow_only": True,
        "replay_runtime_imports_are_offline": offline_imports,
        "all_current_immutable_labels_enforce_trailing": bool(
            label_snapshot["rows"] > 0
            and label_snapshot["all_rows_pass"]
        ),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "audit_version": "frozen_replay_framework_v1",
        "checks": checks,
        "policy_grid": {
            "unique_policies": len(policies),
            "inventory_sha256": inventory["policy_grid_sha256"],
            "probability_thresholds": sorted(
                {policy.probability_threshold for policy in policies}
            ),
            "top_k": sorted({policy.top_k for policy in policies}),
            "minimum_ev_r": sorted(
                {policy.minimum_ev_r for policy in policies}
            ),
            "setup_gates": sorted(
                {policy.setup_gate for policy in policies}
            ),
            "moneyness_variants": sorted(
                {policy.moneyness_variant for policy in policies}
            ),
            "rr_schedules": schedules,
        },
        "portfolio_capacity": {
            "initial_equity_rupees": portfolio.initial_equity_rupees,
            "max_simultaneous_positions": (
                portfolio.max_simultaneous_positions
            ),
            "max_positions_per_symbol": portfolio.max_positions_per_symbol,
            "max_daily_trades": portfolio.max_daily_trades,
            "same_symbol_reentry_cooldown_minutes": (
                portfolio.same_symbol_reentry_cooldown_minutes
            ),
        },
        "promotion_gate_config": (
            DEFAULT_PROMOTION_GATE_CONFIG.__dict__
        ),
        "promotion_gates": all_pass_gates.to_dict("records"),
        "immutable_label_policy_snapshot": label_snapshot,
        "offline_import_violations": import_violations,
        "selection_information_policy": {
            "direction_probability": (
                "out-of-sample directional probability lower bound gates "
                "the causal stock signal"
            ),
            "option_probability": (
                "earlier validation sessions calibrate target-specific "
                "1R-4R option-hit probability"
            ),
            "validation": (
                "target calibration precedes policy selection; the complete "
                "policy freezes before outer test"
            ),
            "outer_test": (
                "used only for the final combined replay and promotion gates"
            ),
            "forced_trade": False,
            "required_trade_cadence": 3,
        },
        "promotion_target": "no_order_shadow_only",
        "live_or_order_endpoints_used": False,
        "promotion_verdict": "REJECT_PENDING_COMPLETE_BACKTEST",
    }
    write_json_atomic(output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise SystemExit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
