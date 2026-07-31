from __future__ import annotations

import ast
from pathlib import Path

from experiments.audit_frozen_pipeline_capability_boundary import run

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_MODULES = (
    "experiments/build_mover_checkpoint_kronos_features.py",
    "experiments/evaluate_mover_direction.py",
    "experiments/continue_frozen_mover_research.py",
    "experiments/resume_frozen_option_history_daily.py",
    "experiments/historical_mover_portfolio_replay.py",
    "experiments/audit_frozen_pipeline_verdict.py",
    "experiments/finalize_frozen_pipeline_verdict.py",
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


def _tree(relative: str) -> ast.Module:
    return ast.parse(
        (ROOT / relative).read_text(encoding="utf-8"),
        filename=relative,
    )


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _called_attributes(tree: ast.AST) -> set[str]:
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    }


def _referenced_attributes(tree: ast.AST) -> set[str]:
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    }


def _forbidden_routes(tree: ast.AST) -> set[str]:
    return {
        token
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        for token in FORBIDDEN_ROUTE_TOKENS
        if token in node.value.lower()
    }


def test_offline_pipeline_modules_have_no_broker_or_network_client() -> None:
    for relative in OFFLINE_MODULES:
        tree = _tree(relative)
        imported = _imported_modules(tree)
        assert not imported.intersection(FORBIDDEN_CLIENT_MODULES), relative
        assert not _referenced_attributes(tree).intersection(
            FORBIDDEN_CAPABILITIES
        ), relative
        assert not _forbidden_routes(tree), relative


def test_historical_supervisor_exposes_only_rolling_option_history() -> None:
    tree = _tree("experiments/supervise_frozen_mover_option_history.py")
    source_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "HistoricalDhanSource"
    )
    public_methods = {
        node.name
        for node in source_class.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    }
    assert public_methods == {"rolling_option_history"}
    source_calls = _called_attributes(source_class)
    assert source_calls == {"rolling_option_history"}
    assert not _referenced_attributes(tree).intersection(
        FORBIDDEN_CAPABILITIES
    )
    assert not _forbidden_routes(tree)


def test_historical_label_engine_has_no_dhan_or_order_import() -> None:
    tree = _tree("kronos_dhan/historical_option_dataset.py")
    assert not _imported_modules(tree).intersection(
        FORBIDDEN_CLIENT_MODULES
    )
    assert not _referenced_attributes(tree).intersection(
        FORBIDDEN_CAPABILITIES
    )
    assert not _forbidden_routes(tree)


def test_capability_audit_persists_hashed_pass_evidence(tmp_path) -> None:
    result = run(tmp_path / "capability.json")
    assert result["status"] == "pass"
    assert result["source_hashes"]
    assert result["live_or_order_endpoints_used"] is False
    assert result["maximum_promotion_target"] == "no_order_shadow_only"
