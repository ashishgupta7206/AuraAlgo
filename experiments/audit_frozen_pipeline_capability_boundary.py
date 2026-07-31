"""Audit that the frozen research pipeline cannot reach live/order routes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT
    / "data_cache"
    / "option_mover"
    / "audits"
    / "frozen_pipeline_capability_audit.json"
)
OFFLINE_SOURCES = (
    ROOT / "experiments" / "build_mover_checkpoint_kronos_features.py",
    ROOT / "experiments" / "evaluate_mover_direction.py",
    ROOT / "experiments" / "continue_frozen_mover_research.py",
    ROOT / "experiments" / "resume_frozen_option_history_daily.py",
    ROOT / "experiments" / "historical_mover_portfolio_replay.py",
    ROOT / "experiments" / "audit_frozen_pipeline_verdict.py",
    ROOT / "experiments" / "finalize_frozen_pipeline_verdict.py",
)
SUPERVISOR_SOURCE = (
    ROOT / "experiments" / "supervise_frozen_mover_option_history.py"
)
LABEL_ENGINE_SOURCE = ROOT / "kronos_dhan" / "historical_option_dataset.py"
CAPABILITY_SOURCE_PATHS = (
    *OFFLINE_SOURCES,
    SUPERVISOR_SOURCE,
    LABEL_ENGINE_SOURCE,
)
FORBIDDEN_CLIENT_MODULES = {
    "kronos_dhan.dhan_client",
    "requests",
    "httpx",
}
FORBIDDEN_CAPABILITIES = {
    "place_order",
    "place_super_order",
    "modify_order",
    "cancel_order",
    "positions",
    "funds",
    "market_quote",
    "ticker_data",
    "_post",
}
FORBIDDEN_ROUTE_TOKENS = {
    "/orders",
    "/super/orders",
    "/marketfeed",
    "/marketquote",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def imported_modules(value: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(value):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def called_attributes(value: ast.AST) -> set[str]:
    return {
        node.func.attr
        for node in ast.walk(value)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    }


def referenced_attributes(value: ast.AST) -> set[str]:
    return {
        node.attr
        for node in ast.walk(value)
        if isinstance(node, ast.Attribute)
    }


def referenced_forbidden_routes(value: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(value):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            found.update(
                token
                for token in FORBIDDEN_ROUTE_TOKENS
                if token in lowered
            )
    return found


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run(output: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for path in OFFLINE_SOURCES:
        parsed = tree(path)
        key = path.relative_to(ROOT).as_posix()
        checks[f"{key}:no_broker_or_network_import"] = not bool(
            imported_modules(parsed).intersection(
                FORBIDDEN_CLIENT_MODULES
            )
        )
        checks[f"{key}:no_order_or_live_reference"] = not bool(
            referenced_attributes(parsed).intersection(
                FORBIDDEN_CAPABILITIES
            )
            or referenced_forbidden_routes(parsed)
        )

    supervisor_tree = tree(SUPERVISOR_SOURCE)
    source_class = next(
        (
            node
            for node in supervisor_tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "HistoricalDhanSource"
        ),
        None,
    )
    public_methods = (
        {
            node.name
            for node in source_class.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not node.name.startswith("_")
        }
        if source_class
        else set()
    )
    checks["supervisor_adapter_only_rolling_option_history"] = (
        public_methods == {"rolling_option_history"}
        and called_attributes(source_class or supervisor_tree)
        == {"rolling_option_history"}
    )
    checks["supervisor_never_references_order_or_live_capability"] = not bool(
        referenced_attributes(supervisor_tree).intersection(
            FORBIDDEN_CAPABILITIES
        )
        or referenced_forbidden_routes(supervisor_tree)
    )

    label_tree = tree(LABEL_ENGINE_SOURCE)
    checks["label_engine_has_no_broker_or_network_import"] = not bool(
        imported_modules(label_tree).intersection(
            FORBIDDEN_CLIENT_MODULES
        )
    )
    checks["label_engine_has_no_order_or_live_reference"] = not bool(
        referenced_attributes(label_tree).intersection(
            FORBIDDEN_CAPABILITIES
        )
        or referenced_forbidden_routes(label_tree)
    )
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "audit_version": "frozen_pipeline_capability_boundary_v1",
        "checks": checks,
        "source_hashes": {
            str(path): sha256(path) for path in CAPABILITY_SOURCE_PATHS
        },
        "historical_endpoint_only": True,
        "live_or_order_endpoints_used": False,
        "maximum_promotion_target": "no_order_shadow_only",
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
