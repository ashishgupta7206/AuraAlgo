"""Offline safety tests for the legacy equity trade journal."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.trader as trader_mod
from kronos_dhan.signals import TradeSignal
from kronos_dhan.trader import TradeJournalError, Trader


class FakeClient:
    def __init__(self, response: dict | None = None):
        self.response = response or {}
        self.calls = 0

    def place_super_order(self, **kwargs):
        self.calls += 1
        return self.response


def _signal() -> TradeSignal:
    return TradeSignal(
        symbol="TEST",
        security_id="123",
        entry=100.0,
        stop_loss=98.0,
        target=104.0,
        quantity=1,
        breakout=None,
        votes="test",
    )


def _cfg(*, live: bool = False) -> dict:
    return {
        "mode": "live" if live else "paper",
        "live_confirm": live,
        "exchange_segment": "NSE_EQ",
        "risk": {
            "max_open_positions": 3,
            "product_type": "INTRADAY",
        },
    }


def test_corrupt_journal_fails_closed_before_broker_call() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        journal = root / "orders.json"
        journal.write_text("{not valid json", encoding="utf-8")
        originals = (
            trader_mod.ORDERS_FILE,
            trader_mod.KILL_SWITCH,
        )
        trader_mod.ORDERS_FILE = journal
        trader_mod.KILL_SWITCH = root / "KILL_SWITCH"
        client = FakeClient({"orderId": "should-not-be-called"})
        try:
            assert Trader(_cfg(live=True), client).execute(_signal()) is False
        finally:
            trader_mod.ORDERS_FILE, trader_mod.KILL_SWITCH = originals
        assert client.calls == 0
        assert journal.read_text(encoding="utf-8") == "{not valid json"


def test_non_list_journal_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as temp:
        journal = Path(temp) / "paper.json"
        journal.write_text('{"symbol": "TEST"}', encoding="utf-8")
        try:
            trader_mod._load_json_records(journal)
        except TradeJournalError:
            pass
        else:
            raise AssertionError("non-list journal should fail closed")


def test_atomic_append_keeps_a_valid_record_array() -> None:
    with tempfile.TemporaryDirectory() as temp:
        journal = Path(temp) / "paper.json"
        trader_mod._append_json(journal, {"symbol": "A"})
        trader_mod._append_json(journal, {"symbol": "B"})
        assert json.loads(journal.read_text(encoding="utf-8")) == [
            {"symbol": "A"},
            {"symbol": "B"},
        ]


def test_http_200_rejection_is_not_logged_as_success() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        originals = (
            trader_mod.ORDERS_FILE,
            trader_mod.KILL_SWITCH,
            trader_mod.now_ist,
        )
        trader_mod.ORDERS_FILE = root / "orders.json"
        trader_mod.KILL_SWITCH = root / "KILL_SWITCH"
        trader_mod.now_ist = lambda: datetime(2026, 7, 28, 11, 0)
        client = FakeClient(
            {
                "orderId": "broker-id",
                "orderStatus": "REJECTED",
                "omsErrorDescription": "risk check",
            }
        )
        try:
            assert Trader(_cfg(live=True), client).execute(_signal()) is False
        finally:
            (
                trader_mod.ORDERS_FILE,
                trader_mod.KILL_SWITCH,
                trader_mod.now_ist,
            ) = originals
        assert client.calls == 1
        assert not (root / "orders.json").exists()


if __name__ == "__main__":
    test_corrupt_journal_fails_closed_before_broker_call()
    test_non_list_journal_is_rejected()
    test_atomic_append_keeps_a_valid_record_array()
    test_http_200_rejection_is_not_logged_as_success()
    print("Trader-journal safety tests passed.")
