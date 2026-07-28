"""Static defense: options research/shadow code must remain read-only."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCOPED_FILES = tuple(
    sorted(
        {
            *(ROOT / "kronos_dhan").glob("option*.py"),
            *(ROOT / "experiments").glob("option*.py"),
            *(ROOT / "experiments").glob("options*.py"),
        }
    )
)
OPTION_CLI_FUNCTIONS = {
    "cmd_options_scan",
    "cmd_options_mark",
    "cmd_options_report",
}
FORBIDDEN_CALLS = {
    "place_order",
    "place_super_order",
    "cancel_order",
    "modify_order",
}
FORBIDDEN_ROUTES = {
    "/orders",
    "/super/orders",
}


def test_options_code_has_no_order_capability() -> None:
    violations: list[str] = []
    for path in SCOPED_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif node.module:
                    modules = [node.module]
                if any(module.endswith("trader") for module in modules):
                    violations.append(f"{path.name}:{node.lineno}: imports trader")
            if isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else ""
                if called in FORBIDDEN_CALLS:
                    violations.append(f"{path.name}:{node.lineno}: calls {called}")
                if called == "_post" and node.args:
                    route = node.args[0]
                    if (
                        isinstance(route, ast.Constant)
                        and route.value in FORBIDDEN_ROUTES
                    ):
                        violations.append(
                            f"{path.name}:{node.lineno}: posts to {route.value}"
                        )

    main_path = ROOT / "main.py"
    main_tree = ast.parse(
        main_path.read_text(encoding="utf-8"),
        filename=str(main_path),
    )
    cli_functions = {
        node.name: node
        for node in main_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in OPTION_CLI_FUNCTIONS
    }
    if set(cli_functions) != OPTION_CLI_FUNCTIONS:
        violations.append("main.py: option CLI function set is incomplete")
    for function_name, function in cli_functions.items():
        for node in ast.walk(function):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif node.module:
                    modules = [node.module]
                if any(module.endswith("trader") for module in modules):
                    violations.append(
                        f"main.py:{node.lineno}: {function_name} imports trader"
                    )
            if isinstance(node, ast.Name) and node.id == "Trader":
                violations.append(
                    f"main.py:{node.lineno}: {function_name} references Trader"
                )
            if isinstance(node, ast.Call):
                called = (
                    node.func.attr if isinstance(node.func, ast.Attribute) else ""
                )
                if called in FORBIDDEN_CALLS:
                    violations.append(
                        f"main.py:{node.lineno}: {function_name} calls {called}"
                    )
    assert not violations, "\n".join(violations)


if __name__ == "__main__":
    test_options_code_has_no_order_capability()
    print("Option no-order-route test passed.")
