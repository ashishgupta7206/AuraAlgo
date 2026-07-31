"""Durability test for the no-order live-data shadow journal."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.option_shadow as shadow_mod
from kronos_dhan.kronos_model import Forecast
from kronos_dhan.option_costs import OptionCostModel
from kronos_dhan.option_market import (
    DebitSpreadPlan,
    OptionChainSnapshot,
    OptionContract,
    OptionQuote,
)
from kronos_dhan.option_shadow import ShadowJournal, UnderlyingSignal


def _quote(
    security_id: int,
    strike: float,
    bid: float,
    ask: float,
    *,
    expiry: date,
    timestamp: datetime,
) -> OptionQuote:
    return OptionQuote(
        contract=OptionContract(
            security_id=security_id,
            underlying="NIFTY",
            expiry=expiry,
            option_type="CE",
            strike=strike,
            lot_size=65,
            tick_size=0.05,
            instrument="OPTIDX",
        ),
        timestamp=timestamp,
        bid=bid,
        bid_quantity=1000,
        ask=ask,
        ask_quantity=1000,
        last=(bid + ask) / 2,
        volume=10_000,
        oi=100_000,
        iv=15,
        delta=0.5,
        gamma=0,
        theta=0,
        vega=0,
    )


def _record_plan(
    journal: ShadowJournal,
    *,
    decision_key: str,
    planned_exit: str,
    expiry: date = date(2026, 8, 4),
    security_ids: tuple[int, int] = (201, 202),
    decision_timestamp: datetime = datetime(2026, 7, 28, 11, 0),
    marking_policy: dict | None = None,
    max_unresolved_plans: int | None = None,
) -> tuple[int, OptionChainSnapshot]:
    timestamp = decision_timestamp
    long_quote = _quote(
        security_ids[0],
        24000,
        189,
        190,
        expiry=expiry,
        timestamp=timestamp,
    )
    short_quote = _quote(
        security_ids[1],
        24200,
        94,
        95,
        expiry=expiry,
        timestamp=timestamp,
    )
    snapshot = OptionChainSnapshot(
        underlying="NIFTY",
        underlying_security_id=13,
        underlying_segment="IDX_I",
        expiry=expiry,
        timestamp=timestamp,
        spot=24000,
        quotes=(long_quote, short_quote),
    )
    cost_model = OptionCostModel()
    estimated_costs = cost_model.multi_leg_round_trip(
        [("buy", 190, 65), ("sell", 94, 65)],
        [("buy", 95, 65), ("sell", 189, 65)],
    )
    entry_debit = 190 - 94
    max_loss = entry_debit * 65 + estimated_costs
    max_profit = (200 - entry_debit) * 65 - estimated_costs
    plan = DebitSpreadPlan(
        strategy="bull_call_debit",
        direction="up",
        timestamp=timestamp,
        underlying="NIFTY",
        spot=24000,
        expiry=expiry,
        long_quote=long_quote,
        short_quote=short_quote,
        quantity=65,
        entry_debit=entry_debit,
        width=200,
        estimated_costs=estimated_costs,
        max_loss=max_loss,
        max_profit=max_profit,
        reward_risk=max_profit / max_loss,
    )
    decision_id = journal.record(
        snapshot=snapshot,
        raw_chain={},
        status="SHADOW_PLAN",
        reason="test",
        signal=None,
        plan=plan,
        planned_exit=planned_exit,
        decision_key=decision_key,
        underlying_security_id=13,
        underlying_segment="IDX_I",
        cost_model_json=json.dumps(asdict(cost_model), sort_keys=True),
        engine_revision=shadow_mod.SHADOW_ENGINE_REVISION,
        marking_policy_json=shadow_mod._marking_policy_json(
            marking_policy or {}
        ),
        max_unresolved_plans=max_unresolved_plans,
    )
    return decision_id, snapshot


class _QuoteClient:
    def option_chain(self, *args):
        return {"last_price": 24100, "oc": {}}

    def ltp(self, *args):
        return {"13": 24100.0}

    def market_quote(self, security_ids, segment):
        prices = {
            201: (230.0, 231.0),
            202: (110.0, 111.0),
            301: (230.0, 231.0),
            302: (110.0, 111.0),
        }
        return {
            str(security_id): {
                "last_price": sum(prices[security_id]) / 2,
                "last_trade_time": "28/07/2026 15:25:00",
                "volume": 10_000,
                "oi": 100_000,
                "depth": {
                    "buy": [
                        {"price": prices[security_id][0], "quantity": 1000}
                    ],
                    "sell": [
                        {"price": prices[security_id][1], "quantity": 1000}
                    ],
                },
            }
            for security_id in security_ids
        }


def test_shadow_decision_survives_reopen():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "shadow.sqlite3"
        snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=date(2026, 8, 4),
            timestamp=datetime(2026, 7, 28, 11, 0),
            spot=24000.0,
            quotes=(),
        )
        signal = UnderlyingSignal(
            timestamp="2026-07-28T11:00:00",
            direction="up",
            score=0.25,
            consensus=1.0,
            expected_move_pct=0.30,
            timeframe_details={},
        )
        first = ShadowJournal(path)
        decision_id = first.record(
            snapshot=snapshot,
            raw_chain={"last_price": 24000, "oc": {}},
            status="NO_TRADE",
            reason="test",
            signal=signal,
            plan=None,
        )
        second = ShadowJournal(path)
        rows = second.recent()
        assert len(rows) == 1
        assert rows[0]["id"] == decision_id
        assert rows[0]["status"] == "NO_TRADE"
        assert '"score": 0.25' in rows[0]["signal_json"]


def test_attempt_ledger_dedupes_per_config_not_across_configs():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        kwargs = {
            "attempted_at": "2026-07-28T10:15:00",
            "strategy_id": "test_v0",
            "status": "NO_DATA",
            "reason": "test",
            "config_hash": "config-a",
        }
        first = journal.record_attempt(**kwargs)
        assert journal.record_attempt(**kwargs) == first
        updated = journal.record_attempt(
            **{
                **kwargs,
                "status": "SHADOW_PLAN",
                "reason": "retry succeeded",
                "decision_id": 42,
            }
        )
        assert updated == first
        stored = journal.recent_attempts()[0]
        assert stored["status"] == "SHADOW_PLAN"
        assert stored["reason"] == "retry succeeded"
        assert stored["decision_id"] == 42
        journal.record_attempt(
            **{
                **kwargs,
                "status": "DUPLICATE",
                "reason": "concurrent observer arrived later",
                "decision_id": 42,
            }
        )
        stored = journal.recent_attempts()[0]
        assert stored["status"] == "SHADOW_PLAN"
        assert stored["reason"] == "retry succeeded"
        assert stored["decision_id"] == 42
        second = journal.record_attempt(**{**kwargs, "config_hash": "config-b"})
        assert second != first
        assert len(journal.recent_attempts()) == 2


def test_shadow_plan_dedupes_and_final_mark_resolves_it():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "shadow.sqlite3"
        timestamp = datetime(2026, 7, 28, 11, 0)
        expiry = date(2026, 8, 4)

        def quote(security_id, strike, bid, ask):
            contract = OptionContract(
                security_id=security_id,
                underlying="NIFTY",
                expiry=expiry,
                option_type="CE",
                strike=strike,
                lot_size=65,
                tick_size=0.05,
                instrument="OPTIDX",
            )
            return OptionQuote(
                contract=contract,
                timestamp=timestamp,
                bid=bid,
                bid_quantity=1000,
                ask=ask,
                ask_quantity=1000,
                last=(bid + ask) / 2,
                volume=10_000,
                oi=100_000,
                iv=15,
                delta=0.5,
                gamma=0.001,
                theta=-5,
                vega=10,
            )

        long_quote = quote(101, 24000, 190, 191)
        short_quote = quote(102, 24200, 95, 96)
        snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=expiry,
            timestamp=timestamp,
            spot=24000,
            quotes=(long_quote, short_quote),
        )
        plan = DebitSpreadPlan(
            strategy="bull_call_debit",
            direction="up",
            timestamp=timestamp,
            underlying="NIFTY",
            spot=24000,
            expiry=expiry,
            long_quote=long_quote,
            short_quote=short_quote,
            quantity=65,
            entry_debit=96,
            width=200,
            estimated_costs=200,
            max_loss=6440,
            max_profit=6560,
            reward_risk=1.0,
        )
        journal = ShadowJournal(path)
        kwargs = dict(
            snapshot=snapshot,
            raw_chain={"last_price": 24000, "oc": {}},
            status="SHADOW_PLAN",
            reason="test",
            signal=None,
            plan=plan,
            strategy_id="test_v0",
            planned_exit="2026-08-03",
            config_hash="abc",
            model_id="fake",
            decision_key="test_v0|2026-07-28T11:00",
        )
        decision_id = journal.record(**kwargs)
        assert journal.record(**kwargs) == decision_id
        assert len(journal.unresolved_plans()) == 1
        journal.record_mark(
            decision_id=decision_id,
            observed_at="2026-08-03T15:15:00",
            status="FINAL_MARK",
            reason="test",
            raw_chain={},
            net_pnl=100,
            net_r=0.02,
            is_final=True,
        )
        assert journal.unresolved_plans() == []
        marks = journal.recent_marks()
        assert len(marks) == 1
        assert marks[0]["decision_id"] == decision_id
        assert marks[0]["is_final"] == 1


def test_daily_horizon_starts_after_last_completed_bar_and_keeps_price_anchor():
    index = pd.bdate_range(end="2026-07-27", periods=80)
    frame = pd.DataFrame(
        {
            "open": [100.0] * len(index),
            "high": [101.0] * len(index),
            "low": [99.0] * len(index),
            "close": [100.0] * len(index),
            "volume": [10_000.0] * len(index),
            "amount": [1_000_000.0] * len(index),
        },
        index=index,
    )

    class FakeForecaster:
        def __init__(self, cfg):
            pass

        def forecast(self, data, timeframe, pred_len, *, y_timestamps=None):
            assert pred_len == 5  # Jul 28, 29, 30, 31 and Aug 3
            assert [
                pd.Timestamp(value).date().isoformat()
                for value in y_timestamps
            ] == [
                "2026-07-28",
                "2026-07-29",
                "2026-07-30",
                "2026-07-31",
                "2026-08-03",
            ]
            return Forecast(
                tf=timeframe,
                last_close=100.0,
                pred=pd.DataFrame(),
                exp_move_pct=5.0,
                pred_high=112.0,
                pred_low=98.0,
                terminal_move_pct=10.0,
                predicted_rv_pct=4.0,
                predicted_range_pct=14.0,
            )

    original_forecaster = shadow_mod.KronosForecaster
    original_fetch = shadow_mod.fetch_timeframe
    original_now = shadow_mod.now_ist
    shadow_mod.KronosForecaster = FakeForecaster
    shadow_mod.fetch_timeframe = lambda *args, **kwargs: frame
    shadow_mod.now_ist = lambda: datetime(2026, 7, 28, 10, 0)
    try:
        cfg = {
            "kronos": {},
            "timeframes": {"1d": {"pred_len": 1}},
            "option_engine": {"kronos_scenario_paths": 1},
        }
        signal = shadow_mod.kronos_underlying_signal(
            cfg,
            object(),
            timeframes=("1d",),
            forecast_end_date="2026-08-03",
        )
    finally:
        shadow_mod.KronosForecaster = original_forecaster
        shadow_mod.fetch_timeframe = original_fetch
        shadow_mod.now_ist = original_now
    assert signal is not None
    assert signal.reference_price == 100.0
    assert abs(signal.forecast_terminal_spot - 110.0) < 1e-9
    assert signal.forecast_end_date == "2026-08-03"


def test_daily_horizon_skips_exchange_holiday_and_rejects_missing_session():
    index = pd.bdate_range(end="2026-09-11", periods=80)
    frame = pd.DataFrame(
        {
            "open": [100.0] * len(index),
            "high": [101.0] * len(index),
            "low": [99.0] * len(index),
            "close": [100.0] * len(index),
            "volume": [10_000.0] * len(index),
            "amount": [1_000_000.0] * len(index),
        },
        index=index,
    )
    received_timestamps = []

    class FakeForecaster:
        def __init__(self, cfg):
            pass

        def forecast(self, data, timeframe, pred_len, *, y_timestamps=None):
            assert pred_len == 1
            received_timestamps.extend(pd.to_datetime(y_timestamps).tolist())
            return Forecast(
                tf=timeframe,
                last_close=100.0,
                pred=pd.DataFrame(),
                exp_move_pct=1.0,
                pred_high=102.0,
                pred_low=99.0,
                terminal_move_pct=1.0,
                predicted_rv_pct=1.0,
                predicted_range_pct=3.0,
            )

    originals = (
        shadow_mod.KronosForecaster,
        shadow_mod.fetch_timeframe,
        shadow_mod.now_ist,
    )
    shadow_mod.KronosForecaster = FakeForecaster
    shadow_mod.fetch_timeframe = lambda *args, **kwargs: frame
    shadow_mod.now_ist = lambda: datetime(2026, 9, 15, 10, 15)
    try:
        cfg = {
            "kronos": {},
            "timeframes": {"1d": {"pred_len": 1}},
            "option_engine": {"kronos_scenario_paths": 1},
        }
        signal = shadow_mod.kronos_underlying_signal(
            cfg,
            object(),
            timeframes=("1d",),
            forecast_end_date="2026-09-15",
        )
        assert signal is not None
        assert [
            timestamp.date().isoformat()
            for timestamp in received_timestamps
        ] == ["2026-09-15"]

        received_timestamps.clear()
        shadow_mod.fetch_timeframe = (
            lambda *args, **kwargs: frame.iloc[:-1]
        )
        assert (
            shadow_mod.kronos_underlying_signal(
                cfg,
                object(),
                timeframes=("1d",),
                forecast_end_date="2026-09-15",
            )
            is None
        )
        assert received_timestamps == []
    finally:
        (
            shadow_mod.KronosForecaster,
            shadow_mod.fetch_timeframe,
            shadow_mod.now_ist,
        ) = originals


def test_decision_window_uses_quote_receipt_time_and_special_session():
    _, start, end = shadow_mod._decision_window(
        {
            "decision_time": "10:15",
            "decision_window_minutes": 15,
        }
    )
    session_date = date(2026, 7, 28)
    assert shadow_mod._inside_decision_window(
        datetime(2026, 7, 28, 10, 29, 59),
        session_date=session_date,
        start_minute=start,
        end_minute=end,
    )
    assert not shadow_mod._inside_decision_window(
        datetime(2026, 7, 28, 10, 30),
        session_date=session_date,
        start_minute=start,
        end_minute=end,
    )
    assert shadow_mod._inside_decision_window(
        datetime(2026, 2, 1, 10, 15),
        session_date=date(2026, 2, 1),
        start_minute=start,
        end_minute=end,
    )


def test_shadow_marker_uses_executable_exit_book_and_resolves_final():
    with tempfile.TemporaryDirectory() as temp:
        timestamp = datetime(2026, 7, 28, 11, 0)
        expiry = date(2026, 8, 4)

        def quote(security_id, strike, bid, ask):
            return OptionQuote(
                contract=OptionContract(
                    security_id=security_id,
                    underlying="NIFTY",
                    expiry=expiry,
                    option_type="CE",
                    strike=strike,
                    lot_size=65,
                    tick_size=0.05,
                    instrument="OPTIDX",
                ),
                timestamp=timestamp,
                bid=bid,
                bid_quantity=1000,
                ask=ask,
                ask_quantity=1000,
                last=(bid + ask) / 2,
                volume=10_000,
                oi=100_000,
                iv=15,
                delta=0.5,
                gamma=0,
                theta=0,
                vega=0,
            )

        entry_long = quote(201, 24000, 189, 190)
        entry_short = quote(202, 24200, 94, 95)
        entry_snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=expiry,
            timestamp=timestamp,
            spot=24000,
            quotes=(entry_long, entry_short),
        )
        cost_model = OptionCostModel()
        entry_debit = entry_long.ask - entry_short.bid
        estimated_costs = cost_model.multi_leg_round_trip(
            [("buy", entry_long.ask, 65), ("sell", entry_short.bid, 65)],
            [("buy", entry_short.ask, 65), ("sell", entry_long.bid, 65)],
        )
        max_loss = entry_debit * 65 + estimated_costs
        max_profit = (200 - entry_debit) * 65 - estimated_costs
        plan = DebitSpreadPlan(
            strategy="bull_call_debit",
            direction="up",
            timestamp=timestamp,
            underlying="NIFTY",
            spot=24000,
            expiry=expiry,
            long_quote=entry_long,
            short_quote=entry_short,
            quantity=65,
            entry_debit=entry_debit,
            width=200,
            estimated_costs=estimated_costs,
            max_loss=max_loss,
            max_profit=max_profit,
            reward_risk=max_profit / max_loss,
        )
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        decision_id = journal.record(
            snapshot=entry_snapshot,
            raw_chain={},
            status="SHADOW_PLAN",
            reason="test",
            signal=None,
            plan=plan,
            planned_exit="2026-07-28",
            decision_key="marker-test",
            cost_model_json=json.dumps(asdict(cost_model), sort_keys=True),
            engine_revision=shadow_mod.SHADOW_ENGINE_REVISION,
            marking_policy_json=shadow_mod._marking_policy_json(
                {
                    "planned_exit_mark_time": "15:15",
                    "final_mark_time": "15:25",
                    "final_failure_time": "15:28",
                }
            ),
        )
        exit_snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=expiry,
            timestamp=datetime(2026, 7, 28, 15, 20),
            spot=24100,
            quotes=(
                quote(201, 24000, 230, 231),
                quote(202, 24200, 110, 111),
            ),
        )

        class FakeClient:
            def option_chain(self, *args):
                return {"last_price": 24100, "oc": {}}

            def ltp(self, *args):
                return {"13": 24100.0}

            def market_quote(self, security_ids, segment):
                prices = {
                    201: (230.0, 231.0),
                    202: (110.0, 111.0),
                }
                return {
                    str(security_id): {
                        "last_price": sum(prices[security_id]) / 2,
                        "last_trade_time": "28/07/2026 15:26:00",
                        "volume": 10_000,
                        "oi": 100_000,
                        "depth": {
                            "buy": [
                                {"price": prices[security_id][0], "quantity": 1000}
                            ],
                            "sell": [
                                {"price": prices[security_id][1], "quantity": 1000}
                            ],
                        },
                    }
                    for security_id in security_ids
                }

        originals = (
            shadow_mod.now_ist,
            shadow_mod.is_market_open,
            shadow_mod.parse_option_chain,
            shadow_mod.InstrumentMaster.__dict__["load"],
        )
        shadow_mod.now_ist = lambda: datetime(2026, 7, 28, 15, 26)
        shadow_mod.is_market_open = lambda ts=None: True
        shadow_mod.parse_option_chain = lambda *args, **kwargs: exit_snapshot
        shadow_mod.InstrumentMaster.load = classmethod(lambda cls, path=None: object())
        try:
            results = shadow_mod.mark_shadow_plans(
                {
                    "option_engine": {
                        "underlying_security_id": 13,
                        "underlying_segment": "IDX_I",
                        "max_quote_spread_pct": 12,
                        "planned_exit_mark_time": "15:15",
                        "final_mark_time": "15:25",
                        "final_failure_time": "15:28",
                    }
                },
                FakeClient(),
                journal=journal,
            )
        finally:
            (
                shadow_mod.now_ist,
                shadow_mod.is_market_open,
                shadow_mod.parse_option_chain,
                shadow_mod.InstrumentMaster.load,
            ) = originals
        assert len(results) == 1
        assert results[0]["decision_id"] == decision_id
        assert results[0]["status"] == "FINAL_MARK"
        assert results[0]["net_pnl"] < (230 - 111 - entry_debit) * 65
        assert journal.unresolved_plans() == []


def test_same_minute_mark_upgrades_to_final_but_never_downgrades():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "shadow.sqlite3"
        journal = ShadowJournal(path)
        decision_id, _ = _record_plan(
            journal,
            decision_key="same-minute-final-upgrade",
            planned_exit="2026-07-28",
        )

        def stored_mark():
            connection = sqlite3.connect(path)
            try:
                connection.row_factory = sqlite3.Row
                return dict(
                    connection.execute(
                        "SELECT * FROM shadow_marks WHERE decision_id = ?",
                        (decision_id,),
                    ).fetchone()
                )
            finally:
                connection.close()

        observed_at = "2026-07-28T15:25:00"
        first = journal.record_mark(
            decision_id=decision_id,
            observed_at=observed_at,
            status="OPEN_MARK",
            reason="first observation",
            raw_chain={"version": 1},
            net_pnl=10,
            net_r=0.01,
            is_final=False,
        )
        upgraded = journal.record_mark(
            decision_id=decision_id,
            observed_at=observed_at,
            status="FINAL_MARK",
            reason="cutoff crossed",
            raw_chain={"version": 2},
            net_pnl=-20,
            net_r=-0.02,
            is_final=True,
        )
        assert upgraded == first
        mark = stored_mark()
        assert mark["is_final"] == 1
        assert mark["status"] == "FINAL_MARK"
        assert mark["net_pnl"] == -20

        retained = journal.record_mark(
            decision_id=decision_id,
            observed_at=observed_at,
            status="OPEN_MARK",
            reason="late non-final retry",
            raw_chain={"version": 3},
            net_pnl=999,
            net_r=9.99,
            is_final=False,
        )
        assert retained == first
        mark = stored_mark()
        assert mark["is_final"] == 1
        assert mark["status"] == "FINAL_MARK"
        assert mark["net_pnl"] == -20


def test_slow_full_quote_crossing_cutoff_uses_quote_receipt_time():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        decision_id, entry_snapshot = _record_plan(
            journal,
            decision_key="slow-quote",
            planned_exit="2026-07-28",
            marking_policy={
                "max_quote_latency_seconds": 10,
                "max_chain_age_seconds": 15,
            },
        )
        exit_snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=entry_snapshot.expiry,
            timestamp=datetime(2026, 7, 28, 15, 24, 52),
            spot=24100,
            quotes=(
                _quote(
                    201,
                    24000,
                    230,
                    231,
                    expiry=entry_snapshot.expiry,
                    timestamp=datetime(2026, 7, 28, 15, 24, 52),
                ),
                _quote(
                    202,
                    24200,
                    110,
                    111,
                    expiry=entry_snapshot.expiry,
                    timestamp=datetime(2026, 7, 28, 15, 24, 52),
                ),
            ),
        )
        clock = iter(
            [
                datetime(2026, 7, 28, 15, 24, 50),
                datetime(2026, 7, 28, 15, 24, 51),
                datetime(2026, 7, 28, 15, 24, 52),
                datetime(2026, 7, 28, 15, 24, 55),
                datetime(2026, 7, 28, 15, 25, 2),
            ]
        )
        originals = (
            shadow_mod.now_ist,
            shadow_mod.is_market_open,
            shadow_mod.parse_option_chain,
            shadow_mod.InstrumentMaster.__dict__["load"],
        )
        shadow_mod.now_ist = lambda: next(clock)
        shadow_mod.is_market_open = lambda ts=None: True
        shadow_mod.parse_option_chain = lambda *args, **kwargs: exit_snapshot
        shadow_mod.InstrumentMaster.load = classmethod(lambda cls, path=None: object())
        try:
            results = shadow_mod.mark_shadow_plans(
                {
                    "option_engine": {
                        "underlying_security_id": 13,
                        "underlying_segment": "IDX_I",
                        "max_quote_spread_pct": 12,
                        "planned_exit_mark_time": "15:15",
                        "final_mark_time": "15:25",
                        "final_failure_time": "15:28",
                        "max_chain_age_seconds": 15,
                        "max_quote_latency_seconds": 10,
                    }
                },
                _QuoteClient(),
                journal=journal,
            )
        finally:
            (
                shadow_mod.now_ist,
                shadow_mod.is_market_open,
                shadow_mod.parse_option_chain,
                shadow_mod.InstrumentMaster.load,
            ) = originals
        assert results[0]["decision_id"] == decision_id
        assert results[0]["status"] == "FINAL_MARK"
        mark = journal.recent_marks()[0]
        assert mark["observed_at"] == "2026-07-28T15:25:00"
        assert mark["is_final"] == 1


def test_missed_exit_resolves_without_loading_instrument_master():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        decision_id, _ = _record_plan(
            journal,
            decision_key="missed-exit-no-master",
            planned_exit="2026-07-27",
            decision_timestamp=datetime(2026, 7, 24, 11, 0),
        )
        stored_plan = json.loads(
            journal.by_decision_key("missed-exit-no-master")["plan_json"]
        )
        master_called = False

        def failing_master(cls, path=None):
            nonlocal master_called
            master_called = True
            raise RuntimeError("master unavailable")

        originals = (
            shadow_mod.now_ist,
            shadow_mod.is_market_open,
            shadow_mod.InstrumentMaster.__dict__["load"],
        )
        shadow_mod.now_ist = lambda: datetime(2026, 7, 28, 10, 0)
        shadow_mod.is_market_open = lambda ts=None: True
        shadow_mod.InstrumentMaster.load = classmethod(failing_master)
        try:
            results = shadow_mod.mark_shadow_plans(
                {"option_engine": {}},
                object(),
                journal=journal,
            )
        finally:
            (
                shadow_mod.now_ist,
                shadow_mod.is_market_open,
                shadow_mod.InstrumentMaster.load,
            ) = originals
        assert not master_called
        assert len(results) == 1
        assert results[0]["decision_id"] == decision_id
        assert results[0]["status"] == "MISSED_EXIT_MAX_LOSS"
        assert results[0]["net_pnl"] == -stored_plan["max_loss"]
        assert results[0]["net_r"] == -1.0
        assert journal.unresolved_plans() == []


def test_corrupt_date_row_is_audited_without_blocking_later_plan():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "shadow.sqlite3"
        journal = ShadowJournal(path)
        expiry = date(2026, 7, 28)
        corrupt_id, _ = _record_plan(
            journal,
            decision_key="corrupt-date",
            planned_exit="2026-07-28",
            expiry=expiry,
        )
        good_id, good_snapshot = _record_plan(
            journal,
            decision_key="good-after-corrupt",
            planned_exit="2026-07-28",
            expiry=expiry,
            security_ids=(301, 302),
        )
        connection = sqlite3.connect(path)
        try:
            connection.execute(
                "UPDATE shadow_decisions SET planned_exit = ? WHERE id = ?",
                ("not-a-date", corrupt_id),
            )
            connection.commit()
        finally:
            connection.close()

        exit_snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=expiry,
            timestamp=datetime(2026, 7, 28, 15, 29),
            spot=24100,
            quotes=tuple(
                _quote(
                    quote.contract.security_id,
                    quote.contract.strike,
                    230 if quote.contract.security_id == 301 else 110,
                    231 if quote.contract.security_id == 301 else 111,
                    expiry=expiry,
                    timestamp=datetime(2026, 7, 28, 15, 29),
                )
                for quote in good_snapshot.quotes
            ),
        )
        originals = (
            shadow_mod.now_ist,
            shadow_mod.is_market_open,
            shadow_mod.parse_option_chain,
            shadow_mod.InstrumentMaster.__dict__["load"],
        )
        shadow_mod.now_ist = lambda: datetime(2026, 7, 28, 15, 29)
        shadow_mod.is_market_open = lambda ts=None: True
        shadow_mod.parse_option_chain = lambda *args, **kwargs: exit_snapshot
        shadow_mod.InstrumentMaster.load = classmethod(lambda cls, path=None: object())
        try:
            results = shadow_mod.mark_shadow_plans(
                {
                    "option_engine": {
                        "final_mark_time": "15:25",
                        "final_failure_time": "15:28",
                        "max_chain_age_seconds": 15,
                    }
                },
                _QuoteClient(),
                journal=journal,
            )
        finally:
            (
                shadow_mod.now_ist,
                shadow_mod.is_market_open,
                shadow_mod.parse_option_chain,
                shadow_mod.InstrumentMaster.load,
            ) = originals
        by_id = {result["decision_id"]: result for result in results}
        assert by_id[corrupt_id]["status"] == "FINAL_ROW_INVALID_MAX_LOSS"
        corrupt_plan = json.loads(
            journal.by_decision_key("corrupt-date")["plan_json"]
        )
        assert by_id[corrupt_id]["net_pnl"] == -max(
            corrupt_plan["max_loss"],
            corrupt_plan["width"] * corrupt_plan["quantity"]
            + corrupt_plan["estimated_costs"],
        )
        assert by_id[good_id]["status"] == "FINAL_MARK"
        marks = {row["decision_id"]: row for row in journal.recent_marks()}
        assert marks[corrupt_id]["is_final"] == 1
        assert marks[good_id]["is_final"] == 1


def test_full_quote_rejects_chain_that_ages_past_end_to_end_budget():
    expiry = date(2026, 8, 4)
    timestamp = datetime(2026, 7, 28, 15, 0)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=timestamp,
    )
    clock = iter(
        [
            datetime(2026, 7, 28, 15, 0, 8),
            datetime(2026, 7, 28, 15, 0, 9),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                _QuoteClient(),
                (quote,),
                engine_cfg={
                    "max_quote_latency_seconds": 5,
                    "max_chain_age_seconds": 5,
                },
                chain_requested_at=datetime(2026, 7, 28, 15, 0),
            )
        except shadow_mod.OptionDataError as exc:
            assert "chain age" in str(exc)
        else:
            raise AssertionError("stale end-to-end chain was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_full_quote_rejects_malformed_numeric_payload_as_data_error():
    expiry = date(2026, 8, 4)
    timestamp = datetime(2026, 7, 28, 15, 0)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=timestamp,
    )

    class MalformedQuoteClient:
        def market_quote(self, security_ids, segment):
            return {
                "201": {
                    "last_price": "not-a-number",
                    "last_trade_time": "28/07/2026 15:00:00",
                    "volume": 10_000,
                    "oi": 100_000,
                    "depth": {
                        "buy": [{"price": 230, "quantity": 1000}],
                        "sell": [{"price": 231, "quantity": 1000}],
                    },
                }
            }

    clock = iter(
        [
            datetime(2026, 7, 28, 15, 0, 1),
            datetime(2026, 7, 28, 15, 0, 2),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                MalformedQuoteClient(),
                (quote,),
                engine_cfg={
                    "max_quote_latency_seconds": 5,
                    "max_chain_age_seconds": 5,
                },
                chain_requested_at=datetime(2026, 7, 28, 15, 0),
            )
        except shadow_mod.OptionDataError as exc:
            assert "invalid numeric quote field" in str(exc)
            assert exc.observed_at == datetime(2026, 7, 28, 15, 0, 2)
        else:
            raise AssertionError("malformed numeric quote was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_full_quote_rejects_nonfinite_freshness_config():
    expiry = date(2026, 8, 4)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=datetime(2026, 7, 28, 15, 0),
    )
    clock = iter(
        [
            datetime(2026, 7, 28, 15, 0, 1),
            datetime(2026, 7, 28, 15, 0, 2),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                _QuoteClient(),
                (quote,),
                engine_cfg={"max_quote_latency_seconds": float("nan")},
                chain_requested_at=datetime(2026, 7, 28, 15, 0),
            )
        except shadow_mod.OptionDataError as exc:
            assert "must be finite" in str(exc)
            assert exc.observed_at == datetime(2026, 7, 28, 15, 0, 2)
        else:
            raise AssertionError("NaN freshness budget was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_full_quote_rejects_crossed_book():
    expiry = date(2026, 8, 4)
    timestamp = datetime(2026, 7, 28, 15, 0)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=timestamp,
    )

    class CrossedBookClient:
        def market_quote(self, security_ids, segment):
            return {
                "201": {
                    "last_price": 230,
                    "last_trade_time": "28/07/2026 15:00:00",
                    "volume": 10_000,
                    "oi": 100_000,
                    "depth": {
                        "buy": [{"price": 230, "quantity": 1000}],
                        "sell": [{"price": 1, "quantity": 1000}],
                    },
                }
            }

    clock = iter(
        [
            datetime(2026, 7, 28, 15, 0, 1),
            datetime(2026, 7, 28, 15, 0, 2),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                CrossedBookClient(),
                (quote,),
                engine_cfg=shadow_mod._marking_policy({}),
                chain_requested_at=datetime(2026, 7, 28, 15, 0),
            )
        except shadow_mod.OptionDataError as exc:
            assert "crossed full-quote book" in str(exc)
        else:
            raise AssertionError("crossed full-quote book was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_full_quote_received_after_close_is_rejected():
    expiry = date(2026, 8, 4)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=datetime(2026, 7, 28, 15, 29),
    )
    clock = iter(
        [
            datetime(2026, 7, 28, 15, 29, 59),
            datetime(2026, 7, 28, 15, 30, 1),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                _QuoteClient(),
                (quote,),
                engine_cfg=shadow_mod._marking_policy({}),
                chain_requested_at=datetime(2026, 7, 28, 15, 29, 58),
            )
        except shadow_mod.OptionDataError as exc:
            assert "outside the regular NSE session" in str(exc)
            assert exc.observed_at == datetime(2026, 7, 28, 15, 30, 1)
        else:
            raise AssertionError("post-close full quote was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_full_quote_transport_failure_is_timestamped_and_retryable():
    expiry = date(2026, 8, 4)
    quote = _quote(
        201,
        24000,
        230,
        231,
        expiry=expiry,
        timestamp=datetime(2026, 7, 28, 10, 20),
    )

    class FailingQuoteClient:
        def market_quote(self, security_ids, segment):
            raise TimeoutError("simulated timeout")

    clock = iter(
        [
            datetime(2026, 7, 28, 10, 20, 1),
            datetime(2026, 7, 28, 10, 20, 6),
        ]
    )
    original_now = shadow_mod.now_ist
    shadow_mod.now_ist = lambda: next(clock)
    try:
        try:
            shadow_mod._fresh_full_depth_quotes(
                FailingQuoteClient(),
                (quote,),
                engine_cfg=shadow_mod._marking_policy({}),
                chain_requested_at=datetime(2026, 7, 28, 10, 20),
            )
        except shadow_mod.OptionDataError as exc:
            assert "simulated timeout" in str(exc)
            assert exc.observed_at == datetime(2026, 7, 28, 10, 20, 6)
            assert exc.retryable is True
        else:
            raise AssertionError("transport failure was accepted")
    finally:
        shadow_mod.now_ist = original_now


def test_record_mark_returns_the_row_that_actually_won_final_race():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        decision_id, _ = _record_plan(
            journal,
            decision_key="final-race",
            planned_exit="2026-07-28",
        )
        first = journal.record_mark(
            decision_id=decision_id,
            observed_at="2026-07-28T15:28:00",
            status="FINAL_QUOTE_MISSING_MAX_LOSS",
            reason="first worker had no quote",
            raw_chain={},
            net_pnl=-100,
            net_r=-1,
            is_final=True,
            return_stored=True,
        )
        second = journal.record_mark(
            decision_id=decision_id,
            observed_at="2026-07-28T15:29:00",
            status="FINAL_MARK",
            reason="second worker got a quote",
            raw_chain={"quote": "later"},
            net_pnl=500,
            net_r=5,
            is_final=True,
            return_stored=True,
        )
        assert isinstance(first, dict)
        assert isinstance(second, dict)
        assert second["id"] == first["id"]
        assert second["status"] == "FINAL_QUOTE_MISSING_MAX_LOSS"
        assert second["net_pnl"] == -100
        assert second["net_r"] == -1
        try:
            journal.record_mark(
                decision_id=decision_id + 10_000,
                observed_at="2026-07-28T15:29:00",
                status="FINAL_MARK",
                reason="orphan should fail",
                raw_chain={},
                is_final=True,
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("orphan shadow mark bypassed foreign-key check")


def test_atomic_plan_insert_enforces_unresolved_capacity():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        first_id, _ = _record_plan(
            journal,
            decision_key="capacity-first",
            planned_exit="2026-08-03",
            max_unresolved_plans=1,
        )
        try:
            _record_plan(
                journal,
                decision_key="capacity-second",
                planned_exit="2026-08-03",
                security_ids=(301, 302),
                max_unresolved_plans=1,
            )
        except shadow_mod.ShadowCapacityError as exc:
            assert exc.current == 1
            assert exc.maximum == 1
        else:
            raise AssertionError("atomic unresolved-plan cap was bypassed")
        rows = journal.unresolved_plans()
        assert [row["id"] for row in rows] == [first_id]


def test_marker_uses_frozen_plan_policy_not_current_config():
    with tempfile.TemporaryDirectory() as temp:
        journal = ShadowJournal(Path(temp) / "shadow.sqlite3")
        decision_id, entry_snapshot = _record_plan(
            journal,
            decision_key="frozen-policy",
            planned_exit="2026-07-28",
            marking_policy={
                "planned_exit_mark_time": "15:15",
                "final_mark_time": "15:25",
                "final_failure_time": "15:28",
            },
        )
        exit_snapshot = OptionChainSnapshot(
            underlying="NIFTY",
            underlying_security_id=13,
            underlying_segment="IDX_I",
            expiry=entry_snapshot.expiry,
            timestamp=datetime(2026, 7, 28, 15, 24),
            spot=24100,
            quotes=(
                _quote(
                    201,
                    24000,
                    230,
                    231,
                    expiry=entry_snapshot.expiry,
                    timestamp=datetime(2026, 7, 28, 15, 24),
                ),
                _quote(
                    202,
                    24200,
                    110,
                    111,
                    expiry=entry_snapshot.expiry,
                    timestamp=datetime(2026, 7, 28, 15, 24),
                ),
            ),
        )
        originals = (
            shadow_mod.now_ist,
            shadow_mod.is_market_open,
            shadow_mod.parse_option_chain,
            shadow_mod.InstrumentMaster.__dict__["load"],
        )
        shadow_mod.now_ist = lambda: datetime(2026, 7, 28, 15, 24)
        shadow_mod.is_market_open = lambda ts=None: True
        shadow_mod.parse_option_chain = lambda *args, **kwargs: exit_snapshot
        shadow_mod.InstrumentMaster.load = classmethod(lambda cls, path=None: object())
        try:
            results = shadow_mod.mark_shadow_plans(
                {
                    "option_engine": {
                        # These changed values must not alter an open plan.
                        "planned_exit_mark_time": "14:00",
                        "final_mark_time": "14:01",
                        "final_failure_time": "14:02",
                    }
                },
                _QuoteClient(),
                journal=journal,
            )
        finally:
            (
                shadow_mod.now_ist,
                shadow_mod.is_market_open,
                shadow_mod.parse_option_chain,
                shadow_mod.InstrumentMaster.load,
            ) = originals
        assert results[0]["decision_id"] == decision_id
        assert results[0]["status"] == "EXIT_WINDOW_MARK"
        assert results[0]["is_final"] == 0
        assert len(journal.unresolved_plans()) == 1


def test_semantically_corrupt_plan_date_and_cost_rows_fail_closed():
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "shadow.sqlite3"
        journal = ShadowJournal(path)
        expiry = date(2026, 7, 28)
        debit_id, _ = _record_plan(
            journal,
            decision_key="bad-debit",
            planned_exit="2026-07-28",
            expiry=expiry,
        )
        cost_id, _ = _record_plan(
            journal,
            decision_key="bad-cost",
            planned_exit="2026-07-28",
            expiry=expiry,
            security_ids=(301, 302),
        )
        date_id, _ = _record_plan(
            journal,
            decision_key="bad-valid-date",
            planned_exit="2026-07-28",
            expiry=expiry,
            security_ids=(401, 402),
        )
        no_date_id, _ = _record_plan(
            journal,
            decision_key="bad-all-dates",
            planned_exit="2026-07-28",
            expiry=expiry,
            security_ids=(501, 502),
        )
        unpriced_due_id, _ = _record_plan(
            journal,
            decision_key="bad-risk-fields-due",
            planned_exit="2026-07-28",
            expiry=expiry,
            security_ids=(601, 602),
        )
        connection = sqlite3.connect(path)
        try:
            plan_json = connection.execute(
                "SELECT plan_json FROM shadow_decisions WHERE id = ?",
                (debit_id,),
            ).fetchone()[0]
            bad_plan = json.loads(plan_json)
            bad_plan["entry_debit"] = -1
            connection.execute(
                "UPDATE shadow_decisions SET plan_json = ? WHERE id = ?",
                (json.dumps(bad_plan, sort_keys=True), debit_id),
            )
            cost_json = connection.execute(
                "SELECT cost_model_json FROM shadow_decisions WHERE id = ?",
                (cost_id,),
            ).fetchone()[0]
            bad_cost = json.loads(cost_json)
            bad_cost["brokerage_per_order"] = -20
            connection.execute(
                "UPDATE shadow_decisions SET cost_model_json = ? WHERE id = ?",
                (json.dumps(bad_cost, sort_keys=True), cost_id),
            )
            connection.execute(
                "UPDATE shadow_decisions SET planned_exit = ? WHERE id = ?",
                ("2026-08-04", date_id),
            )
            no_date_plan_json = connection.execute(
                "SELECT plan_json FROM shadow_decisions WHERE id = ?",
                (no_date_id,),
            ).fetchone()[0]
            no_date_plan = json.loads(no_date_plan_json)
            no_date_plan["expiry"] = "not-a-date"
            connection.execute(
                """
                UPDATE shadow_decisions
                SET planned_exit = ?, expiry = ?, plan_json = ?
                WHERE id = ?
                """,
                (
                    "not-a-date",
                    "also-not-a-date",
                    json.dumps(no_date_plan, sort_keys=True),
                    no_date_id,
                ),
            )
            unpriced_plan_json = connection.execute(
                "SELECT plan_json FROM shadow_decisions WHERE id = ?",
                (unpriced_due_id,),
            ).fetchone()[0]
            unpriced_plan = json.loads(unpriced_plan_json)
            unpriced_plan["width"] = "not-a-number"
            connection.execute(
                "UPDATE shadow_decisions SET plan_json = ? WHERE id = ?",
                (
                    json.dumps(unpriced_plan, sort_keys=True),
                    unpriced_due_id,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        original_now = shadow_mod.now_ist
        original_open = shadow_mod.is_market_open
        shadow_mod.now_ist = lambda: datetime(2026, 7, 29, 10, 0)
        shadow_mod.is_market_open = lambda ts=None: True
        try:
            results = shadow_mod.mark_shadow_plans(
                {"option_engine": {}},
                object(),
                journal=journal,
            )
        finally:
            shadow_mod.now_ist = original_now
            shadow_mod.is_market_open = original_open
        by_id = {result["decision_id"]: result for result in results}
        assert set(by_id) == {
            debit_id,
            cost_id,
            date_id,
            no_date_id,
            unpriced_due_id,
        }
        for decision_id in (debit_id, cost_id, date_id, no_date_id):
            assert by_id[decision_id]["status"] == "FINAL_ROW_INVALID_MAX_LOSS"
            assert by_id[decision_id]["is_final"] == 1
            assert by_id[decision_id]["net_pnl"] < 0
        assert (
            by_id[unpriced_due_id]["status"]
            == "FINAL_ROW_INVALID_UNPRICED"
        )
        assert by_id[unpriced_due_id]["is_final"] == 1
        assert "net_pnl" not in by_id[unpriced_due_id]
        assert journal.unresolved_plans() == []


if __name__ == "__main__":
    test_shadow_decision_survives_reopen()
    test_attempt_ledger_dedupes_per_config_not_across_configs()
    test_shadow_plan_dedupes_and_final_mark_resolves_it()
    test_daily_horizon_starts_after_last_completed_bar_and_keeps_price_anchor()
    test_daily_horizon_skips_exchange_holiday_and_rejects_missing_session()
    test_decision_window_uses_quote_receipt_time_and_special_session()
    test_shadow_marker_uses_executable_exit_book_and_resolves_final()
    test_same_minute_mark_upgrades_to_final_but_never_downgrades()
    test_slow_full_quote_crossing_cutoff_uses_quote_receipt_time()
    test_missed_exit_resolves_without_loading_instrument_master()
    test_corrupt_date_row_is_audited_without_blocking_later_plan()
    test_full_quote_rejects_chain_that_ages_past_end_to_end_budget()
    test_full_quote_rejects_malformed_numeric_payload_as_data_error()
    test_full_quote_rejects_nonfinite_freshness_config()
    test_full_quote_rejects_crossed_book()
    test_full_quote_received_after_close_is_rejected()
    test_full_quote_transport_failure_is_timestamped_and_retryable()
    test_record_mark_returns_the_row_that_actually_won_final_race()
    test_atomic_plan_insert_enforces_unresolved_capacity()
    test_marker_uses_frozen_plan_policy_not_current_config()
    test_semantically_corrupt_plan_date_and_cost_rows_fail_closed()
    print("Option-shadow tests passed.")
