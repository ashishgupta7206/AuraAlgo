"""The default research mode must make equity execution entry points inert."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main


def _cfg(mode: str = "research") -> dict:
    return {"strategy": {"mode": mode}}


def test_strategy_mode_is_strict() -> None:
    assert main.strategy_mode(_cfg()) == "research"
    assert main.strategy_mode(_cfg("breakout")) == "breakout"
    assert main.strategy_mode(_cfg("kronos")) == "kronos"
    try:
        main.strategy_mode(_cfg("typo-falls-through-to-breakout"))
    except ValueError as exc:
        assert "unknown strategy.mode" in str(exc)
    else:
        raise AssertionError("unknown strategy mode did not fail closed")


def test_research_scan_does_not_touch_market_context() -> None:
    original = main.make_context
    main.make_context = lambda cfg: (_ for _ in ()).throw(
        AssertionError("market context was created")
    )
    try:
        assert main.cmd_scan(_cfg()) is None
        assert main.cmd_trade(_cfg()) is None
        assert main.run_scan(_cfg(), object(), object(), {}) == []
    finally:
        main.make_context = original


def test_research_auto_and_implicit_backtest_fail_closed() -> None:
    assert main.cmd_auto(_cfg()) is None
    try:
        main.cmd_backtest(_cfg(), days=30, use_kronos=False, mode=None)
    except SystemExit as exc:
        assert "choose an explicit challenger" in str(exc)
    else:
        raise AssertionError("research mode silently selected a backtest strategy")


if __name__ == "__main__":
    test_strategy_mode_is_strict()
    test_research_scan_does_not_touch_market_context()
    test_research_auto_and_implicit_backtest_fail_closed()
    print("Strategy research-gate tests passed.")
