"""Offline invariants for option-chain parsing and spread planning."""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_market import (
    InstrumentMaster,
    OptionDataError,
    build_directional_debit_spread,
    parse_option_chain,
    select_expiry,
)


def _master_frame(*, segment_metadata: bool = False) -> pd.DataFrame:
    rows = []
    for security_id, strike, option_type in [
        (101, 100.0, "CE"),
        (102, 110.0, "CE"),
        (103, 120.0, "CE"),
        (201, 100.0, "PE"),
        (202, 90.0, "PE"),
        (203, 80.0, "PE"),
    ]:
        rows.append(
            {
                "SEM_SMST_SECURITY_ID": security_id,
                "SEM_INSTRUMENT_NAME": "OPTIDX",
                "SEM_TRADING_SYMBOL": f"TEST-{strike}-{option_type}",
                "SEM_LOT_UNITS": 65.0,
                "SEM_EXPIRY_DATE": "2026-08-04 14:30:00",
                "SEM_STRIKE_PRICE": strike,
                "SEM_OPTION_TYPE": option_type,
                "SEM_TICK_SIZE": 5.0,
            }
        )
    frame = pd.DataFrame(rows)
    if segment_metadata:
        frame["SEM_EXM_EXCH_ID"] = "NSE"
        frame["SEM_SEGMENT"] = "D"
    return frame


def _master() -> InstrumentMaster:
    return InstrumentMaster(_master_frame())


def _leg(security_id, bid, ask, delta):
    return {
        "security_id": security_id,
        "top_bid_price": bid,
        "top_bid_quantity": 130,
        "top_ask_price": ask,
        "top_ask_quantity": 130,
        "last_price": (bid + ask) / 2,
        "volume": 50_000,
        "oi": 100_000,
        "implied_volatility": 15.0,
        "greeks": {
            "delta": delta,
            "gamma": 0.01,
            "theta": -1.0,
            "vega": 1.0,
        },
    }


def _chain():
    return {
        "last_price": 100.0,
        "oc": {
            "100.000000": {
                "ce": _leg(101, 5.8, 6.0, 0.55),
                "pe": _leg(201, 5.7, 5.9, -0.45),
            },
            "110.000000": {"ce": _leg(102, 1.9, 2.1, 0.30)},
            "120.000000": {"ce": _leg(103, 0.8, 1.0, 0.15)},
            "90.000000": {"pe": _leg(202, 1.8, 2.0, -0.30)},
            "80.000000": {"pe": _leg(203, 0.7, 0.9, -0.15)},
        },
    }


def _snapshot():
    return parse_option_chain(
        _chain(),
        underlying="TEST",
        underlying_security_id=13,
        underlying_segment="IDX_I",
        expiry="2026-08-04",
        master=_master(),
        timestamp=datetime(2026, 7, 28, 11, 0),
    )


def test_expiry_selector_avoids_zero_dte():
    expiry = select_expiry(
        ["2026-07-28", "2026-07-29", "2026-08-04"],
        today=date(2026, 7, 28),
        min_calendar_days=2,
    )
    assert expiry == date(2026, 8, 4)


def test_chain_parser_normalizes_lot_and_tick():
    snap = _snapshot()
    quote = next(q for q in snap.quotes if q.contract.security_id == 101)
    assert quote.contract.lot_size == 65
    assert quote.contract.tick_size == 0.05
    assert quote.spread_pct > 0


def test_directional_debit_spreads_are_defined_risk():
    costs = OptionCostModel(slippage_pct_per_side=0.0)
    bull = build_directional_debit_spread(
        _snapshot(), "up", costs=costs, min_reward_risk=0.1
    )
    assert bull.long_quote.contract.security_id == 101
    assert bull.short_quote.contract.security_id == 102
    assert bull.long_quote.contract.strike < bull.short_quote.contract.strike
    assert bull.quantity == 65
    assert bull.max_loss > 0
    assert bull.max_profit > 0

    bear = build_directional_debit_spread(
        _snapshot(), "down", costs=costs, min_reward_risk=0.1
    )
    assert bear.long_quote.contract.option_type == "PE"
    assert bear.long_quote.contract.strike > bear.short_quote.contract.strike


def test_bad_quote_and_risk_budget_fail_closed():
    raw = _chain()
    raw["oc"]["100.000000"]["ce"]["top_ask_price"] = 5.0
    snap = parse_option_chain(
        raw,
        underlying="TEST",
        underlying_security_id=13,
        underlying_segment="IDX_I",
        expiry="2026-08-04",
        master=_master(),
    )
    try:
        build_directional_debit_spread(snap, "up", min_reward_risk=0.0)
    except OptionDataError:
        pass
    else:
        raise AssertionError("crossed quotes must be rejected")

    try:
        build_directional_debit_spread(
            _snapshot(), "up", risk_budget=1.0, min_reward_risk=0.0
        )
    except OptionDataError as exc:
        assert "risk budget" in str(exc)
    else:
        raise AssertionError("risk budget must be enforced")


def test_master_keys_security_ids_by_nse_derivative_segment():
    frame = _master_frame(segment_metadata=True)
    bse_duplicate = frame.iloc[0].copy()
    bse_duplicate["SEM_EXM_EXCH_ID"] = "BSE"
    bse_duplicate["SEM_STRIKE_PRICE"] = 999.0
    bse_duplicate["SEM_TRADING_SYMBOL"] = "WRONG-Aug2026-999-CE"
    master = InstrumentMaster(pd.concat([pd.DataFrame([bse_duplicate]), frame]))

    contract = master.contract(
        101,
        underlying="TEST",
        expiry=date(2026, 8, 4),
        option_type="CE",
        strike=100.0,
        exchange_segment="NSE_FNO",
        expected_instrument="OPTIDX",
    )
    assert contract.strike == 100.0
    assert contract.instrument == "OPTIDX"

    try:
        master.contract(
            101,
            underlying="TEST",
            expiry=date(2026, 8, 4),
            option_type="CE",
            strike=100.0,
            exchange_segment="BSE_FNO",
        )
    except OptionDataError as exc:
        assert "BSE_FNO" in str(exc)
    else:
        raise AssertionError("a securityId must not resolve in the wrong segment")


def test_master_rejects_wrong_instrument_and_underlying_identity():
    wrong_instrument = _master_frame()
    wrong_instrument.loc[
        wrong_instrument["SEM_SMST_SECURITY_ID"] == 101, "SEM_INSTRUMENT_NAME"
    ] = "OPTSTK"
    try:
        parse_option_chain(
            _chain(),
            underlying="TEST",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry="2026-08-04",
            master=InstrumentMaster(wrong_instrument),
        )
    except OptionDataError as exc:
        assert "instrument" in str(exc)
    else:
        raise AssertionError("index chains must not resolve stock-option contracts")

    wrong_underlying = _master_frame()
    wrong_underlying.loc[
        wrong_underlying["SEM_SMST_SECURITY_ID"] == 101, "SEM_TRADING_SYMBOL"
    ] = "OTHER-Aug2026-100-CE"
    try:
        InstrumentMaster(wrong_underlying).contract(
            101,
            underlying="TEST",
            expiry=date(2026, 8, 4),
            option_type="CE",
            strike=100.0,
            expected_instrument="OPTIDX",
        )
    except OptionDataError as exc:
        assert "underlying" in str(exc)
    else:
        raise AssertionError("wrong-underlying master rows must be rejected")

    wrong_explicit_underlying = _master_frame()
    wrong_explicit_underlying["SM_SYMBOL_NAME"] = "OTHER"
    try:
        InstrumentMaster(wrong_explicit_underlying).contract(
            101,
            underlying="TEST",
            expiry=date(2026, 8, 4),
            option_type="CE",
            strike=100.0,
            expected_instrument="OPTIDX",
        )
    except OptionDataError as exc:
        assert "underlying" in str(exc)
    else:
        raise AssertionError("explicit wrong-underlying metadata must be rejected")


def test_master_rejects_invalid_lot_and_tick_metadata():
    for column, invalid in (
        ("SEM_LOT_UNITS", float("nan")),
        ("SEM_LOT_UNITS", 0.0),
        ("SEM_LOT_UNITS", 65.5),
        ("SEM_TICK_SIZE", float("nan")),
        ("SEM_TICK_SIZE", 0.0),
    ):
        frame = _master_frame()
        frame.loc[
            frame["SEM_SMST_SECURITY_ID"] == 101, column
        ] = invalid
        try:
            InstrumentMaster(frame).contract(
                101,
                underlying="TEST",
                expiry=date(2026, 8, 4),
                option_type="CE",
                strike=100.0,
                expected_instrument="OPTIDX",
            )
        except OptionDataError as exc:
            assert "lot/tick" in str(exc)
        else:
            raise AssertionError(f"{column}={invalid!r} must be rejected")


def test_missing_nonfinite_zero_and_wrong_sign_deltas_are_rejected():
    invalid_deltas = ("missing", float("nan"), 0.0, -0.55, 1.1)
    for invalid in invalid_deltas:
        raw = _chain()
        for strike in ("100.000000", "110.000000", "120.000000"):
            greeks = raw["oc"][strike]["ce"]["greeks"]
            if invalid == "missing":
                greeks.pop("delta")
            else:
                greeks["delta"] = invalid
        snapshot = parse_option_chain(
            raw,
            underlying="TEST",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry="2026-08-04",
            master=_master(),
        )
        try:
            build_directional_debit_spread(
                snapshot, "up", min_reward_risk=0.0
            )
        except OptionDataError as exc:
            assert "delta" in str(exc)
        else:
            raise AssertionError(f"invalid call delta {invalid!r} must be rejected")

    raw = _chain()
    for strike in ("100.000000", "90.000000", "80.000000"):
        raw["oc"][strike]["pe"]["greeks"]["delta"] = 0.30
    snapshot = parse_option_chain(
        raw,
        underlying="TEST",
        underlying_security_id=13,
        underlying_segment="IDX_I",
        expiry="2026-08-04",
        master=_master(),
    )
    try:
        build_directional_debit_spread(snapshot, "down", min_reward_risk=0.0)
    except OptionDataError as exc:
        assert "put delta" in str(exc)
    else:
        raise AssertionError("positive put deltas must be rejected")


def test_selection_thresholds_reject_nonfinite_and_out_of_range_values():
    cases = [
        ({"lots": 0}, "lots"),
        ({"lots": 1.5}, "lots"),
        ({"long_abs_delta": float("nan")}, "long_abs_delta"),
        ({"long_abs_delta": 0.0}, "long_abs_delta"),
        ({"long_abs_delta": 1.01}, "long_abs_delta"),
        ({"short_abs_delta": -0.1}, "short_abs_delta"),
        (
            {"long_abs_delta": 0.55, "short_abs_delta": 0.55},
            "short_abs_delta",
        ),
        ({"max_spread_pct": float("nan")}, "max_spread_pct"),
        ({"max_spread_pct": float("inf")}, "max_spread_pct"),
        ({"max_spread_pct": -0.01}, "max_spread_pct"),
        ({"max_spread_pct": 200.0}, "max_spread_pct"),
        ({"min_volume": -1}, "min_volume"),
        ({"min_volume": 1.5}, "min_volume"),
        ({"min_oi": float("inf")}, "min_oi"),
        ({"risk_budget": float("nan")}, "risk_budget"),
        ({"risk_budget": float("inf")}, "risk_budget"),
        ({"risk_budget": 0.0}, "risk_budget"),
        ({"min_reward_risk": float("nan")}, "min_reward_risk"),
        ({"min_reward_risk": -0.01}, "min_reward_risk"),
        ({"signal_score": float("nan")}, "signal_score"),
    ]
    for overrides, field in cases:
        kwargs = {"min_reward_risk": 0.0}
        kwargs.update(overrides)
        try:
            build_directional_debit_spread(_snapshot(), "up", **kwargs)
        except OptionDataError as exc:
            assert field in str(exc)
        else:
            raise AssertionError(f"invalid threshold accepted: {overrides}")


def test_quote_and_expiry_thresholds_fail_closed():
    quote = next(
        item for item in _snapshot().quotes
        if item.contract.security_id == 101
    )
    for quantity, max_spread, field in (
        (65, float("nan"), "max_spread_pct"),
        (65, float("inf"), "max_spread_pct"),
        (65, 200.0, "max_spread_pct"),
        (0, 12.0, "quantity"),
        (65.5, 12.0, "quantity"),
    ):
        try:
            quote.validate(quantity, max_spread)
        except OptionDataError as exc:
            assert field in str(exc)
        else:
            raise AssertionError(
                f"quote threshold accepted: quantity={quantity}, "
                f"max_spread={max_spread}"
            )

    for minimum, maximum, field in (
        (float("nan"), 14, "min_calendar_days"),
        (-1, 14, "min_calendar_days"),
        (1.5, 14, "min_calendar_days"),
        (2, float("inf"), "max_calendar_days"),
        (14, 2, "max_calendar_days"),
    ):
        try:
            select_expiry(
                ["2026-08-04"],
                today=date(2026, 7, 28),
                min_calendar_days=minimum,
                max_calendar_days=maximum,
            )
        except OptionDataError as exc:
            assert field in str(exc)
        else:
            raise AssertionError(
                f"expiry thresholds accepted: min={minimum}, max={maximum}"
            )


if __name__ == "__main__":
    test_expiry_selector_avoids_zero_dte()
    test_chain_parser_normalizes_lot_and_tick()
    test_directional_debit_spreads_are_defined_risk()
    test_bad_quote_and_risk_budget_fail_closed()
    test_master_keys_security_ids_by_nse_derivative_segment()
    test_master_rejects_wrong_instrument_and_underlying_identity()
    test_master_rejects_invalid_lot_and_tick_metadata()
    test_missing_nonfinite_zero_and_wrong_sign_deltas_are_rejected()
    test_selection_thresholds_reject_nonfinite_and_out_of_range_values()
    test_quote_and_expiry_thresholds_fail_closed()
    print("Option-market tests passed.")
