"""Offline tests for the final equity live-order session gate."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.trader as trader_mod
from kronos_dhan.signals import TradeSignal
from kronos_dhan.trader import Trader


class FakeClient:
    def __init__(self):
        self.calls = 0

    def place_super_order(self, **kwargs):
        self.calls += 1
        return {"orderId": f"test-{self.calls}", "orderStatus": "PENDING"}


def _signal() -> TradeSignal:
    return TradeSignal(
        symbol="SESSION_TEST",
        security_id="123",
        entry=100.0,
        stop_loss=98.0,
        target=104.0,
        quantity=1,
        breakout=None,
        votes="test",
    )


def _cfg(*, live: bool) -> dict:
    return {
        "mode": "live" if live else "paper",
        "live_confirm": live,
        "exchange_segment": "NSE_EQ",
        "risk": {
            "max_open_positions": 3,
            "product_type": "INTRADAY",
        },
    }


def _execute_at(observed_at: datetime, *, live: bool) -> tuple[bool, int]:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        originals = (
            trader_mod.ORDERS_FILE,
            trader_mod.PAPER_FILE,
            trader_mod.KILL_SWITCH,
            trader_mod.now_ist,
        )
        trader_mod.ORDERS_FILE = root / "orders.json"
        trader_mod.PAPER_FILE = root / "paper.json"
        trader_mod.KILL_SWITCH = root / "KILL_SWITCH"
        trader_mod.now_ist = lambda: observed_at
        client = FakeClient()
        try:
            result = Trader(_cfg(live=live), client).execute(_signal())
        finally:
            (
                trader_mod.ORDERS_FILE,
                trader_mod.PAPER_FILE,
                trader_mod.KILL_SWITCH,
                trader_mod.now_ist,
            ) = originals
        return result, client.calls


def test_live_order_is_allowed_in_reviewed_regular_session() -> None:
    result, calls = _execute_at(
        datetime(2026, 7, 28, 11, 0),
        live=True,
    )
    assert result is True
    assert calls == 1


def test_live_order_is_allowed_in_reviewed_special_sunday_session() -> None:
    result, calls = _execute_at(
        datetime(2026, 2, 1, 11, 0),
        live=True,
    )
    assert result is True
    assert calls == 1


def test_live_order_is_blocked_on_holiday_and_outside_hours() -> None:
    for observed_at in (
        datetime(2026, 1, 26, 11, 0),
        datetime(2026, 7, 28, 9, 14, 59),
        datetime(2026, 7, 28, 15, 30),
    ):
        result, calls = _execute_at(observed_at, live=True)
        assert result is False
        assert calls == 0


def test_unknown_calendar_year_fails_closed_before_broker_call() -> None:
    result, calls = _execute_at(
        datetime(2027, 1, 4, 11, 0),
        live=True,
    )
    assert result is False
    assert calls == 0


def test_paper_mode_is_unchanged_outside_a_reviewed_session() -> None:
    result, calls = _execute_at(
        datetime(2027, 1, 4, 2, 0),
        live=False,
    )
    assert result is True
    assert calls == 0


if __name__ == "__main__":
    test_live_order_is_allowed_in_reviewed_regular_session()
    test_live_order_is_allowed_in_reviewed_special_sunday_session()
    test_live_order_is_blocked_on_holiday_and_outside_hours()
    test_unknown_calendar_year_fails_closed_before_broker_call()
    test_paper_mode_is_unchanged_outside_a_reviewed_session()
    print("Trader session-gate tests passed.")
