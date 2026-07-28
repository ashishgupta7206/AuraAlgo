"""Offline tests for rolling-option parsing and current option costs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.dhan_client as dhan_mod
from kronos_dhan.dhan_client import DhanClient, DhanError
from kronos_dhan.option_costs import OptionCostModel


def test_option_costs_are_positive_and_sell_costs_more():
    model = OptionCostModel(slippage_pct_per_side=0.0)
    buy = model.order_cost(100.0, 65, "buy")
    sell = model.order_cost(100.0, 65, "sell")
    assert buy > 20.0
    assert sell > buy
    assert model.round_trip(100.0, 110.0, 65) > buy + 20.0


def test_rolling_option_history_parses_dhan_shape_without_network():
    client = DhanClient("client", "token")
    client._post = lambda path, payload: {
        "data": {
            "ce": {
                "timestamp": [1756698300, 1756699200],
                "open": [100, 101],
                "high": [102, 103],
                "low": [99, 100],
                "close": [101, 102],
                "iv": [15.0, 15.2],
                "volume": [1000, 1200],
                "strike": [25000, 25000],
                "oi": [5000, 5200],
                "spot": [25010, 25020],
            }
        }
    }
    df = client.rolling_option_history(
        13, "2025-09-01", "2025-09-02", option_type="CALL"
    )
    assert list(df.columns) == [
        "open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"
    ]
    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("2025-09-01 09:15:00")
    assert df["close"].iloc[-1] == 102


def test_rolling_option_request_validation():
    client = DhanClient("client", "token")
    try:
        client.rolling_option_history(13, "2026-01-01", "2026-02-15")
    except ValueError as exc:
        assert "30 days" in str(exc)
    else:
        raise AssertionError("expected 30-day request validation")

    try:
        client.rolling_option_history(
            2885,
            "2026-01-01",
            "2026-01-15",
            instrument="OPTSTK",
            strike="ATM+4",
        )
    except ValueError as exc:
        assert "invalid rolling strike" in str(exc)
    else:
        raise AssertionError("stock rolling history must reject offsets beyond ATM +/- 3")


def test_rolling_option_history_rejects_malformed_arrays():
    client = DhanClient("client", "token")
    client._post = lambda path, payload: {
        "data": {
            "ce": {
                "timestamp": [1756698300, 1756699200],
                "open": [100],
                "high": [102, 103],
                "low": [99, 100],
                "close": [101, 102],
                "iv": [15.0, 15.2],
                "volume": [1000, 1200],
                "strike": [25000, 25000],
                "oi": [5000, 5200],
                "spot": [25010, 25020],
            }
        }
    }
    try:
        client.rolling_option_history(
            13, "2025-09-01", "2025-09-02", option_type="CALL"
        )
    except DhanError as exc:
        assert "length mismatch" in str(exc)
    else:
        raise AssertionError("malformed rolling-option arrays must fail closed")


def test_full_market_quote_returns_security_keyed_depth():
    client = DhanClient("client", "token")
    client._post = lambda path, payload: {
        "status": "success",
        "data": {
            "NSE_FNO": {
                "101": {
                    "last_price": 100.0,
                    "last_trade_time": "28/07/2026 10:15:01",
                    "depth": {
                        "buy": [{"price": 99.5, "quantity": 65}],
                        "sell": [{"price": 100.5, "quantity": 65}],
                    },
                }
            }
        },
    }
    quote = client.market_quote([101], "NSE_FNO")
    assert quote["101"]["depth"]["buy"][0]["price"] == 99.5


def test_ltp_and_depth_share_one_quote_rate_limit():
    client = DhanClient("client", "token")
    calls = []

    def fake_post(path, payload):
        calls.append(path)
        if path == "/marketfeed/ltp":
            return {
                "data": {
                    "IDX_I": {"13": {"last_price": 24000.0}}
                }
            }
        return {
            "data": {
                "NSE_FNO": {"101": {"last_price": 100.0, "depth": {}}}
            }
        }

    client._post = fake_post
    clock = iter([100.0, 100.1, 100.2, 100.3])
    sleeps = []
    original_monotonic = dhan_mod.time.monotonic
    original_sleep = dhan_mod.time.sleep
    dhan_mod.time.monotonic = lambda: next(clock)
    dhan_mod.time.sleep = lambda seconds: sleeps.append(seconds)
    try:
        assert client.ltp(["13"], "IDX_I")["13"] == 24000.0
        client.market_quote([101], "NSE_FNO")
    finally:
        dhan_mod.time.monotonic = original_monotonic
        dhan_mod.time.sleep = original_sleep
    assert calls == ["/marketfeed/ltp", "/marketfeed/quote"]
    assert len(sleeps) == 1
    assert abs(sleeps[0] - 0.95) < 1e-9


def test_intraday_range_requests_only_the_requested_window():
    client = DhanClient("client", "token")
    payloads = []

    def fake_post(path, payload):
        payloads.append(payload)
        return {"timestamp": []}

    client._post = fake_post
    frame = client.intraday_history_range(
        "1330",
        1,
        "2026-01-01",
        "2026-06-01",
    )
    assert frame.empty
    assert payloads[0]["fromDate"] == "2026-01-01"
    assert payloads[-1]["toDate"] == "2026-06-02"
    assert len(payloads) == 3


if __name__ == "__main__":
    test_option_costs_are_positive_and_sell_costs_more()
    test_rolling_option_history_parses_dhan_shape_without_network()
    test_rolling_option_request_validation()
    test_rolling_option_history_rejects_malformed_arrays()
    test_full_market_quote_returns_security_keyed_depth()
    test_ltp_and_depth_share_one_quote_rate_limit()
    print("Option infrastructure tests passed.")
