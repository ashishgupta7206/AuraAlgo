from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from experiments.build_mover_option_labels import (
    MAX_CONSECUTIVE_RETRYABLE_FAILURES,
    _advance_retryable_failure_circuit,
    _ordered_events,
    _setup_ledger_audit,
    _sha256,
    run as run_option_label_experiment,
)
from kronos_dhan.historical_option_dataset import (
    EMPTY_RESPONSE_CONFIRMATIONS,
    HistoricalOptionFetchError,
    ImmutableArchiveIntegrityError,
    ImmutableEpisodeLabelStore,
    ImmutableOptionArchive,
    MAX_NETWORK_REQUESTS_PER_SETUP,
    PREREGISTERED_MONEYNESS_VARIANTS,
    acquire_and_label_historical_option,
    historical_option_variant_candidate_id,
    historical_setup_candidate_id,
    plan_historical_option_episode,
    requests_for_offset,
    strict_prior_contract_metadata_at,
)
from kronos_dhan.option_counterfactual import LongOptionLabelConfig
from kronos_dhan.option_costs import historical_option_cost_model


def _membership(
    *,
    nearest: str = "2026-01-27",
    next_expiry: str = "2026-02-24",
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-01-01"),
                "symbol": "ABC",
                "nearest_expiry": pd.Timestamp(nearest),
                "next_expiry": pd.Timestamp(next_expiry),
                "far_expiry": pd.Timestamp("2026-03-31"),
                "lot_size": 100,
                "lot_source": "historical_master",
                "strike_interval": 5.0,
            }
        ]
    )


def _underlying() -> pd.DataFrame:
    times = pd.to_datetime(
        [
            "2026-01-05 10:04",
            "2026-01-05 10:05",
            "2026-01-05 10:06",
            "2026-01-05 15:29",
            "2026-01-06 09:15",
            "2026-01-06 15:15",
        ]
    )
    return pd.DataFrame(
        {
            "open": [105, 105, 105, 106, 110, 110],
            "high": [106, 106, 106, 107, 111, 111],
            "low": [104, 104, 104, 105, 109, 109],
            "close": [105, 105, 105, 106, 110, 110],
            "volume": 10_000,
        },
        index=times,
    )


def _dense_underlying() -> pd.DataFrame:
    times = pd.date_range(
        "2026-01-05 09:15",
        "2026-01-05 15:29",
        freq="min",
    ).append(
        pd.date_range(
            "2026-01-06 09:15",
            "2026-01-06 15:29",
            freq="min",
        )
    )
    return pd.DataFrame(
        {
            "open": 105.0,
            "high": 106.0,
            "low": 104.0,
            "close": 105.0,
            "volume": 10_000,
        },
        index=times,
    )


def _event(**updates):
    event = {
        "episode_id": "2026-01-05|ABC",
        "symbol": "ABC",
        "security_id": 123,
        "timestamp": pd.Timestamp("2026-01-05 10:00"),
        "entry_time": pd.Timestamp("2026-01-05 10:05"),
        "first_side": "gainer",
        "desired_direction": "call",
        "direction": "call",
        "setup_family": "higher_low",
        "structure_stop": 100.0,
    }
    event.update(updates)
    return event


def _option_frame(offset: int) -> pd.DataFrame:
    times = pd.to_datetime(
        [
            "2026-01-05 10:04",
            "2026-01-05 10:05",
            "2026-01-05 10:06",
            "2026-01-05 15:29",
            "2026-01-06 09:15",
            "2026-01-06 15:15",
        ]
    )
    if offset == -1:
        # Instantaneous ATM rises from 105 to 110 on the second session.
        strikes = [100, 100, 100, 100, 105, 105]
        prices = [10, 10, 10.5, 11, 8, 8]
    elif offset == -2:
        strikes = [95, 95, 95, 95, 100, 100]
        prices = [15, 15, 15, 15, 11, 11]
    elif offset == 0:
        strikes = [105, 105, 105, 105, 110, 110]
        prices = [5, 5, 5.5, 6, 5, 5]
    else:
        strikes = [105 + 5 * offset] * len(times)
        prices = [5] * len(times)
    return pd.DataFrame(
        {
            "open": prices,
            "high": [value + 0.5 for value in prices],
            "low": [value - 0.2 for value in prices],
            "close": prices,
            "iv": [20] * len(times),
            "volume": [2_000] * len(times),
            "strike": strikes,
            "oi": [6_000] * len(times),
            "spot": [105, 105, 105, 106, 110, 110],
        },
        index=times,
    )


class FakeHistoricalSource:
    def __init__(self, *, empty: bool = False):
        self.calls: list[dict] = []
        self.empty = empty

    def rolling_option_history(self, security_id, start, end, **kwargs):
        self.calls.append(
            {
                "security_id": security_id,
                "start": start,
                "end": end,
                **kwargs,
            }
        )
        if self.empty:
            return pd.DataFrame()
        strike = kwargs["strike"]
        offset = (
            0
            if strike == "ATM"
            else int(strike.replace("ATM", ""))
        )
        frame = _option_frame(offset)
        return frame[
            (frame.index >= pd.Timestamp(start))
            & (frame.index < pd.Timestamp(end))
        ]


def test_two_pass_fetches_only_offsets_needed_for_same_actual_strike(tmp_path: Path):
    outcome = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    )
    assert outcome.plan is not None
    plan = outcome.plan
    source = FakeHistoricalSource()
    archive = ImmutableOptionArchive(tmp_path)
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=source,
        archive=archive,
    )
    assert row["archive_status"] == "complete"
    assert row["unavailable_reason"] == "NONE"
    assert row["option_type"] == "CALL"
    assert row["actual_strike"] == 100
    assert json.loads(row["required_offsets_json"]) == [-2, -1]
    assert {call["strike"] for call in source.calls} == {"ATM-1", "ATM-2"}
    assert row["target_4r_exit_time"] == pd.Timestamp("2026-01-06 15:15")
    assert row["target_4r_exit_premium"] == 11
    raw_paths = [Path(path) for path in json.loads(row["raw_archive_paths_json"])]
    assert all(path.exists() for path in raw_paths)
    raw = pd.read_csv(raw_paths[0], compression="gzip")
    assert {"open", "high", "low", "close", "strike", "iv", "volume", "oi"}.issubset(
        raw.columns
    )

    # A new source instance proves the second run is entirely cache-resumed.
    second_source = FakeHistoricalSource()
    second = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=second_source,
        archive=archive,
    )
    assert second_source.calls == []
    assert second["actual_strike"] == row["actual_strike"]
    assert second["archive_cache_hits"] == 2


def test_common_missing_option_minutes_cannot_appear_as_full_coverage(
    tmp_path: Path,
):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=FakeHistoricalSource(),
        archive=ImmutableOptionArchive(tmp_path),
    )

    assert row["expected_option_bar_count"] > row["fixed_contract_bar_count"]
    assert row["missing_fixed_contract_bar_count"] > 0
    assert row["fixed_path_coverage"] < 1.0
    assert row["data_fixed_path_coverage_ok"] is False
    assert row["eligible_for_model_selection"] is False
    assert row["failure_reason"] == "FIXED_STRIKE_PATH_COVERAGE_LOW"


def test_missing_retired_security_id_is_an_explicit_row_without_fetch():
    outcome = plan_historical_option_episode(
        _event(security_id=None),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    )
    assert outcome.plan is None
    assert (
        outcome.status_row["unavailable_reason"]
        == "HISTORICAL_SECURITY_ID_UNAVAILABLE"
    )
    assert outcome.status_row["archive_status"] == "unavailable"


def test_empty_retired_archive_response_is_preserved_and_explicit(tmp_path: Path):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    source = FakeHistoricalSource(empty=True)
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=source,
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert row["archive_status"] == "unavailable"
    assert row["unavailable_reason"] == "BASE_OPTION_ARCHIVE_EMPTY"
    assert row["failure_reason"] == "OPTION_PANEL_EMPTY"
    assert row["path_labeled"] is False
    paths = json.loads(row["raw_archive_paths_json"])
    assert len(paths) == 1 and Path(paths[0]).exists()
    assert len(source.calls) == EMPTY_RESPONSE_CONFIRMATIONS
    sidecar = Path(paths[0]).with_suffix("").with_suffix(".json")
    assert (
        json.loads(sidecar.read_text())["empty_response_confirmations"]
        == EMPTY_RESPONSE_CONFIRMATIONS
    )


def test_recent_empty_archive_pauses_without_immutable_cache(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setattr(
        "kronos_dhan.historical_option_dataset._archive_today_ist",
        lambda: date(2026, 1, 7),
    )
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    source = FakeHistoricalSource(empty=True)
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=source,
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert source.calls == []
    assert row["archive_status"] == "paused_archive_backfill"
    assert row["unavailable_reason"] == "OPTION_ARCHIVE_RECENT_WINDOW_PAUSE"
    assert list((tmp_path / "raw").rglob("*.csv.gz")) == []


def test_expiry_code_is_stitched_without_changing_actual_expiry(
    tmp_path: Path,
):
    # Event 2026-01-05 chooses the next expiry (rolling-option code 2); the
    # holding window crosses the front expiry, so it becomes near code 1.
    membership = _membership(
        nearest="2026-01-05",
        next_expiry="2026-01-27",
    )
    underlying = _underlying().copy()
    plan = plan_historical_option_episode(
        _event(),
        membership_history=membership,
        underlying_1m=underlying,
    ).plan
    assert plan is not None
    requests = requests_for_offset(plan, -1)
    assert [(r.from_date, r.to_date, r.expiry_code) for r in requests] == [
        (
            pd.Timestamp("2026-01-05").date(),
            pd.Timestamp("2026-01-06").date(),
            2,
        ),
        (
            pd.Timestamp("2026-01-06").date(),
            pd.Timestamp("2026-01-07").date(),
            1,
        ),
    ]
    assert len({request.contract_expiry for request in requests}) == 1
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=underlying,
        source=FakeHistoricalSource(),
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert row["request_crosses_front_expiry"] is True


def test_immutable_episode_result_is_resumable(tmp_path: Path):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    store = ImmutableEpisodeLabelStore(tmp_path)
    assert store.load(plan) is None
    path = store.save(plan, {"candidate_id": plan.candidate.candidate_id, "value": 1.0})
    assert path.exists()
    assert store.load(plan)["value"] == 1.0
    # Identical retries do not rewrite or create another result.
    assert store.save(
        plan, {"candidate_id": plan.candidate.candidate_id, "value": 1.0}
    ) == path


def test_experiment_refuses_uncapped_full_run_before_reading_inputs(tmp_path: Path):
    with pytest.raises(ValueError, match="max_events is mandatory"):
        run_option_label_experiment(
            events_path=tmp_path / "does_not_exist.parquet",
            max_events=None,
        )


def test_retryable_failure_circuit_breaker_opens_and_resets():
    count = 0
    for _ in range(MAX_CONSECUTIVE_RETRYABLE_FAILURES - 1):
        count, opened = _advance_retryable_failure_circuit(
            count,
            "retryable_unavailable",
        )
        assert opened is False
    count, opened = _advance_retryable_failure_circuit(
        count,
        "retryable_unavailable",
    )
    assert opened is True
    count, opened = _advance_retryable_failure_circuit(count, "complete")
    assert count == 0
    assert opened is False


def test_contract_metadata_never_reads_same_day_or_future_bhavcopy():
    history = pd.DataFrame(
        [
            {
                "date": "2026-01-04",
                "symbol": "ABC",
                "nearest_expiry": "2026-01-27",
                "next_expiry": "2026-02-24",
                "far_expiry": "2026-03-31",
                "lot_size": 100,
                "lot_source": "prior_known",
                "strike_interval": 5,
                "source_schema": "legacy",
                "source_url": "prior",
            },
            {
                # This EOD row cannot be known by a 10:00 decision on Jan 5.
                "date": "2026-01-05",
                "symbol": "ABC",
                "nearest_expiry": "2026-01-27",
                "next_expiry": "2026-02-24",
                "far_expiry": "2026-03-31",
                "lot_size": 999,
                "lot_source": "same_day_leak",
                "strike_interval": 50,
                "source_schema": "legacy",
                "source_url": "same-day",
            },
            {
                "date": "2026-01-06",
                "symbol": "ABC",
                "nearest_expiry": "2026-01-27",
                "next_expiry": "2026-02-24",
                "far_expiry": "2026-03-31",
                "lot_size": 777,
                "lot_source": "future_leak",
                "strike_interval": 100,
                "source_schema": "legacy",
                "source_url": "future",
            },
        ]
    )
    metadata = strict_prior_contract_metadata_at(
        history,
        symbol="ABC",
        event_date=pd.Timestamp("2026-01-05 10:00"),
    )
    assert metadata is not None
    assert metadata["snapshot_date"] == pd.Timestamp("2026-01-04")
    assert metadata["snapshot_date"] < pd.Timestamp("2026-01-05")
    assert metadata["lot_size"] == 100
    assert metadata["strike_interval"] == 5
    assert metadata["lot_source"] == "prior_known"
    assert (
        metadata["membership_cutoff_policy"]
        == "latest_snapshot_strictly_before_event_session"
    )


def test_opposing_direction_setup_is_explicit_no_fetch_diagnostic():
    source = FakeHistoricalSource()
    event = _event(
        direction="put",
        policy_direction_eligible=False,
        setup_family="exhaustion_reversal",
    )
    outcome = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=_underlying(),
    )
    assert outcome.plan is None
    assert outcome.status_row["archive_status"] == "diagnostic_no_fetch"
    assert (
        outcome.status_row["unavailable_reason"]
        == "POLICY_DIRECTION_MISMATCH_NO_FETCH"
    )
    assert outcome.status_row["expected_direction"] == "call"
    assert outcome.status_row["source_event_direction"] == "put"
    assert outcome.status_row["policy_direction_eligible"] is False
    assert outcome.status_row["eligible_for_model_selection"] is False
    assert source.calls == []


def test_policy_data_quarantine_is_explicit_and_never_plans_a_fetch():
    outcome = plan_historical_option_episode(
        _event(policy_data_eligible=False),
        membership_history=_membership(),
        underlying_1m=_underlying(),
        moneyness_variant="ATM",
    )

    assert outcome.plan is None
    assert outcome.status_row["archive_status"] == "diagnostic_no_fetch"
    assert (
        outcome.status_row["unavailable_reason"]
        == "POLICY_DATA_INELIGIBLE_NO_FETCH"
    )
    assert outcome.status_row["policy_data_eligible"] is False
    assert outcome.status_row["moneyness_variant"] == "ATM"
    assert outcome.status_row["candidate_id"].endswith("|moneyness=atm")
    assert outcome.status_row["eligible_for_model_selection"] is False
    assert outcome.status_row["label_engine_version"]
    assert outcome.status_row["input_fingerprint"]
    assert (
        outcome.status_row["fingerprint_scope"]
        == "planning_status_without_option_path"
    )
    assert json.loads(outcome.status_row["label_config_json"])
    assert json.loads(outcome.status_row["cost_model_json"])


def test_strict_planner_rejects_missing_policy_data_flag_without_fetch():
    outcome = plan_historical_option_episode(
        _event(
            policy_data_eligible=pd.NA,
            holding_date=pd.Timestamp("2026-01-06"),
        ),
        membership_history=_membership(),
        underlying_1m=_dense_underlying(),
        require_exchange_session_calendar=True,
    )

    assert outcome.plan is None
    assert outcome.status_row["archive_status"] == "diagnostic_no_fetch"
    assert (
        outcome.status_row["unavailable_reason"]
        == "POLICY_DATA_ELIGIBILITY_MISSING_NO_FETCH"
    )
    assert outcome.status_row["eligible_for_model_selection"] is False


def test_strict_planner_rejects_noncanonical_policy_boolean():
    outcome = plan_historical_option_episode(
        _event(
            policy_data_eligible="true",
            holding_date=pd.Timestamp("2026-01-06"),
        ),
        membership_history=_membership(),
        underlying_1m=_dense_underlying(),
        require_exchange_session_calendar=True,
    )

    assert outcome.plan is None
    assert (
        outcome.status_row["unavailable_reason"]
        == "POLICY_DATA_ELIGIBILITY_INVALID_NO_FETCH"
    )


def test_validated_holding_calendar_rejects_any_underlying_minute_gap_no_fetch():
    dense = _dense_underlying()
    event = _event(
        holding_date=pd.Timestamp("2026-01-06"),
        policy_data_eligible=True,
    )
    complete = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=dense,
        require_exchange_session_calendar=True,
    )
    assert complete.plan is not None
    assert (
        complete.plan.contract_metadata["holding_session_source"]
        == "validated_setup_ledger_holding_date"
    )

    missing = dense.drop(pd.Timestamp("2026-01-06 12:00"))
    rejected = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=missing,
        require_exchange_session_calendar=True,
    )
    assert rejected.plan is None
    assert (
        rejected.status_row["unavailable_reason"]
        == "UNDERLYING_HOLDING_PATH_INCOMPLETE_NO_FETCH"
    )
    assert rejected.status_row["missing_underlying_bar_count"] == 1

    invalid = dense.copy()
    invalid.loc[pd.Timestamp("2026-01-06 12:00"), "high"] = float("nan")
    invalid_outcome = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=invalid,
        require_exchange_session_calendar=True,
    )
    assert invalid_outcome.plan is None
    assert (
        invalid_outcome.status_row["unavailable_reason"]
        == "UNDERLYING_HOLDING_OHLC_INVALID_NO_FETCH"
    )
    assert invalid_outcome.status_row["invalid_underlying_bar_count"] == 1


def test_strict_direct_baseline_propagates_completion_and_enters_plus_one():
    dense = _dense_underlying()
    entry = pd.Timestamp("2026-01-05 10:06")
    dense.loc[entry, ["open", "high", "low", "close"]] = [
        121.0,
        122.0,
        120.0,
        121.0,
    ]
    event = _event(
        setup_family="direct_mover_continuation",
        entry_time=pd.Timestamp("2026-01-05 10:05"),
        holding_date=pd.Timestamp("2026-01-06"),
        policy_data_eligible=True,
    )

    outcome = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=dense,
        require_exchange_session_calendar=True,
    )

    assert outcome.plan is not None
    assert outcome.plan.candidate.signal_complete_time == pd.Timestamp(
        "2026-01-05 10:05"
    )
    assert outcome.plan.underlying_entry_time == entry
    assert outcome.plan.underlying_entry_open == 121.0
    assert outcome.plan.label_config[
        "minimum_entry_latency_minutes"
    ] == 1


def test_strict_planner_rejects_missing_or_inconsistent_completion():
    common = {
        "holding_date": pd.Timestamp("2026-01-06"),
        "policy_data_eligible": True,
    }
    missing = plan_historical_option_episode(
        _event(entry_time=None, **common),
        membership_history=_membership(),
        underlying_1m=_dense_underlying(),
        require_exchange_session_calendar=True,
    )
    assert missing.plan is None
    assert (
        missing.status_row["unavailable_reason"]
        == "SIGNAL_COMPLETE_TIME_MISSING_NO_FETCH"
    )

    inconsistent = plan_historical_option_episode(
        _event(
            entry_time=pd.Timestamp("2026-01-05 10:04"),
            **common,
        ),
        membership_history=_membership(),
        underlying_1m=_dense_underlying(),
        require_exchange_session_calendar=True,
    )
    assert inconsistent.plan is None
    assert (
        inconsistent.status_row["unavailable_reason"]
        == "SIGNAL_COMPLETE_TIME_INCONSISTENT_NO_FETCH"
    )


def test_strict_planner_rejects_stop_breach_during_latency_no_fetch():
    dense = _dense_underlying()
    dense.loc[pd.Timestamp("2026-01-05 10:05"), "low"] = 99.0
    outcome = plan_historical_option_episode(
        _event(
            entry_time=pd.Timestamp("2026-01-05 10:05"),
            holding_date=pd.Timestamp("2026-01-06"),
            policy_data_eligible=True,
            structure_stop=100.0,
        ),
        membership_history=_membership(),
        underlying_1m=dense,
        require_exchange_session_calendar=True,
    )

    assert outcome.plan is None
    assert (
        outcome.status_row["unavailable_reason"]
        == "STRUCTURE_STOP_BREACHED_BEFORE_ENTRY_NO_FETCH"
    )


def test_near_expiry_contract_is_allowed_when_it_survives_holding_session():
    event = _event(
        holding_date=pd.Timestamp("2026-01-06"),
        policy_data_eligible=True,
    )
    outcome = plan_historical_option_episode(
        event,
        membership_history=_membership(
            nearest="2026-01-06",
            next_expiry="2026-01-27",
        ),
        underlying_1m=_dense_underlying(),
        require_exchange_session_calendar=True,
    )
    assert outcome.plan is not None
    assert outcome.plan.contract_metadata["expiry"] == pd.Timestamp(
        "2026-01-06"
    )
    assert outcome.plan.contract_metadata["dte"] == 1


def test_historical_cost_regimes_follow_stt_and_nse_charge_dates():
    regimes = {
        day: historical_option_cost_model(day)
        for day in (
            "2023-03-31",
            "2023-04-01",
            "2024-09-30",
            "2024-10-01",
            "2026-02-28",
            "2026-03-01",
            "2026-04-01",
        )
    }
    assert regimes["2023-03-31"].stt_sell_pct == 0.0625
    assert regimes["2024-09-30"].stt_sell_pct == 0.0625
    assert regimes["2024-10-01"].stt_sell_pct == 0.10
    assert regimes["2026-03-01"].stt_sell_pct == 0.10
    assert regimes["2026-04-01"].stt_sell_pct == 0.15
    assert regimes["2023-03-31"].exchange_txn_pct == 0.053
    assert regimes["2023-04-01"].exchange_txn_pct == 0.050
    assert regimes["2024-10-01"].exchange_txn_pct == 0.03503
    assert regimes["2026-03-01"].exchange_txn_pct == 0.03552
    assert regimes["2026-02-28"].ipft_pct == 0.0005
    assert regimes["2026-03-01"].ipft_pct == 0.0000001


def test_label_config_is_part_of_fingerprint_and_cannot_change_on_resume(
    tmp_path: Path,
):
    event = _event()
    conservative = LongOptionLabelConfig(minimum_pre_entry_volume=2_000)
    permissive = LongOptionLabelConfig(minimum_pre_entry_volume=0)
    first = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=_underlying(),
        label_config=conservative,
    ).plan
    second = plan_historical_option_episode(
        event,
        membership_history=_membership(),
        underlying_1m=_underlying(),
        label_config=permissive,
    ).plan
    assert first is not None and second is not None
    assert first.input_fingerprint != second.input_fingerprint
    with pytest.raises(ValueError, match="label config differs"):
        acquire_and_label_historical_option(
            first,
            underlying_1m=_underlying(),
            source=FakeHistoricalSource(),
            archive=ImmutableOptionArchive(tmp_path),
            label_config=permissive,
        )


def test_atm_and_itm1_variants_have_stable_ids_and_share_raw_cache(tmp_path: Path):
    event = _event()
    plans = {
        variant: plan_historical_option_episode(
            event,
            membership_history=_membership(),
            underlying_1m=_underlying(),
            moneyness_variant=variant,
        ).plan
        for variant in PREREGISTERED_MONEYNESS_VARIANTS
    }
    assert all(plan is not None for plan in plans.values())
    atm = plans["ATM"]
    itm = plans["ITM1"]
    assert atm is not None and itm is not None
    assert atm.entry_offset == 0
    assert itm.entry_offset == -1
    assert atm.candidate.candidate_id == historical_option_variant_candidate_id(
        event, "ATM"
    )
    assert itm.candidate.candidate_id == historical_option_variant_candidate_id(
        event, "ITM1"
    )
    assert atm.candidate.candidate_id != itm.candidate.candidate_id
    assert atm.input_fingerprint != itm.input_fingerprint

    source = FakeHistoricalSource()
    archive = ImmutableOptionArchive(
        tmp_path,
        max_network_requests=MAX_NETWORK_REQUESTS_PER_SETUP,
    )
    atm_row = acquire_and_label_historical_option(
        atm,
        underlying_1m=_underlying(),
        source=source,
        archive=archive,
    )
    requests_after_atm = archive.network_requests
    itm_row = acquire_and_label_historical_option(
        itm,
        underlying_1m=_underlying(),
        source=source,
        archive=archive,
    )

    assert atm_row["moneyness_variant"] == "ATM"
    assert itm_row["moneyness_variant"] == "ITM1"
    assert atm_row["fingerprint_scope"] == "full_option_path"
    assert itm_row["fingerprint_scope"] == "full_option_path"
    assert atm_row["actual_strike"] == 105
    assert itm_row["actual_strike"] == 100
    assert itm_row["archive_cache_hits"] >= 1
    assert archive.network_requests < requests_after_atm + 2
    assert len(source.calls) == archive.network_requests
    assert archive.network_requests <= MAX_NETWORK_REQUESTS_PER_SETUP


def test_all_same_day_setup_candidate_ids_are_unique_and_stable():
    common = {
        "episode_id": "2026-01-05|ABC|09:45",
        "symbol": "ABC",
        "timestamp": pd.Timestamp("2026-01-05 10:00"),
        "direction": "call",
    }
    events = [
        {**common, "setup_family": "direct_mover_continuation"},
        {**common, "setup_family": "higher_low"},
        {**common, "setup_family": "vwap_reclaim"},
        {
            **common,
            "timestamp": pd.Timestamp("2026-01-05 11:00"),
            "setup_family": "higher_low",
        },
    ]
    first = [historical_setup_candidate_id(event) for event in events]
    second = [historical_setup_candidate_id(event) for event in events]
    assert first == second
    assert len(first) == len(set(first)) == 4
    ordered = _ordered_events(
        pd.DataFrame(
            [
                {
                    **event,
                    "security_id": 123,
                    "structure_stop": 100.0,
                    "first_side": "gainer",
                }
                for event in events
            ]
        )
    )
    assert ordered["candidate_id"].is_unique


def test_exact_duplicate_setup_candidate_is_rejected():
    duplicate = {
        "episode_id": "2026-01-05|ABC|09:45",
        "symbol": "ABC",
        "security_id": 123,
        "timestamp": pd.Timestamp("2026-01-05 10:00"),
        "direction": "call",
        "first_side": "gainer",
        "setup_family": "higher_low",
        "structure_stop": 100.0,
    }
    with pytest.raises(ValueError, match="duplicate candidate identities"):
        _ordered_events(pd.DataFrame([duplicate, duplicate]))


def test_archive_request_budget_counts_only_cache_misses(tmp_path: Path):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    source = FakeHistoricalSource()
    archive = ImmutableOptionArchive(tmp_path, max_network_requests=1)
    first = requests_for_offset(plan, -1)[0]
    archive.get_or_fetch(first, source)
    # Re-reading the same immutable partition consumes no budget.
    archive.get_or_fetch(first, source)
    assert archive.network_requests == 1
    second = requests_for_offset(plan, -2)[0]
    with pytest.raises(HistoricalOptionFetchError) as caught:
        archive.get_or_fetch(second, source)
    assert caught.value.reason == "NETWORK_REQUEST_BUDGET_EXHAUSTED"
    assert len(source.calls) == 1


def test_authentication_error_pauses_without_finalizing_label(tmp_path: Path):
    class ExpiredTokenSource:
        def rolling_option_history(self, *args, **kwargs):
            raise RuntimeError("POST /charts/rollingoption -> HTTP 401: expired")

    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=ExpiredTokenSource(),
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert row["archive_status"] == "paused_authentication"
    assert row["unavailable_reason"] == "OPTION_ARCHIVE_AUTHENTICATION_PAUSE"
    assert row["path_labeled"] is False


@pytest.mark.parametrize(
    ("error_detail", "expected_status", "expected_reason"),
    [
        (
            "HTTP 200 API error: {'errorCode': '807'}",
            "paused_authentication",
            "OPTION_ARCHIVE_AUTHENTICATION_PAUSE",
        ),
        (
            "HTTP 200 API error: {'errorCode': '805'}",
            "paused_rate_limit",
            "OPTION_ARCHIVE_RATE_LIMIT_PAUSE",
        ),
        (
            "HTTP 200 API error: {'errorCode': '811'}",
            "paused_request_configuration",
            "OPTION_ARCHIVE_REQUEST_CONFIGURATION_PAUSE",
        ),
    ],
)
def test_dhan_api_error_payloads_pause_instead_of_caching_empty(
    tmp_path: Path,
    error_detail: str,
    expected_status: str,
    expected_reason: str,
):
    class ApiErrorSource:
        def rolling_option_history(self, *args, **kwargs):
            raise RuntimeError(error_detail)

    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=ApiErrorSource(),
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert row["archive_status"] == expected_status
    assert row["unavailable_reason"] == expected_reason
    assert list((tmp_path / "raw").rglob("*.csv.gz")) == []


def test_rate_limit_and_budget_are_explicit_acquisition_pauses(tmp_path: Path):
    class RateLimitedSource:
        def rolling_option_history(self, *args, **kwargs):
            raise RuntimeError("POST /charts/rollingoption -> HTTP 429")

    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    rate = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=RateLimitedSource(),
        archive=ImmutableOptionArchive(tmp_path / "rate"),
    )
    budget = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=FakeHistoricalSource(),
        archive=ImmutableOptionArchive(
            tmp_path / "budget",
            max_network_requests=1,
        ),
    )
    assert rate["archive_status"] == "paused_rate_limit"
    assert rate["unavailable_reason"] == "OPTION_ARCHIVE_RATE_LIMIT_PAUSE"
    assert budget["archive_status"] == "paused_request_budget"
    assert budget["unavailable_reason"] == "NETWORK_REQUEST_BUDGET_EXHAUSTED"


def test_invalid_option_ohlc_is_explicitly_ineligible_not_a_crash(tmp_path: Path):
    class InvalidExitSource(FakeHistoricalSource):
        def rolling_option_history(self, *args, **kwargs):
            frame = super().rolling_option_history(*args, **kwargs)
            if pd.Timestamp("2026-01-06 15:15") in frame.index:
                frame.loc[pd.Timestamp("2026-01-06 15:15"), "close"] = float(
                    "nan"
                )
            return frame

    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=InvalidExitSource(),
        archive=ImmutableOptionArchive(tmp_path),
    )
    assert row["invalid_fixed_contract_bar_count"] >= 1
    assert row["data_fixed_path_coverage_ok"] is False
    assert row["eligible_for_model_selection"] is False
    assert row["failure_reason"] == "FIXED_STRIKE_PATH_COVERAGE_LOW"


def test_label_resume_rechecks_raw_checksum(tmp_path: Path):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    archive = ImmutableOptionArchive(tmp_path)
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=FakeHistoricalSource(),
        archive=archive,
    )
    store = ImmutableEpisodeLabelStore(tmp_path)
    store.save(plan, row)
    assert store.load(plan) is not None
    raw_path = Path(json.loads(row["raw_archive_paths_json"])[0])
    raw_path.write_bytes(raw_path.read_bytes() + b"corrupt")
    with pytest.raises(
        ImmutableArchiveIntegrityError,
        match="checksum mismatch",
    ):
        store.load(plan)


def test_label_resume_rechecks_sidecar_request_and_empty_confirmation(
    tmp_path: Path,
):
    plan = plan_historical_option_episode(
        _event(),
        membership_history=_membership(),
        underlying_1m=_underlying(),
    ).plan
    assert plan is not None
    row = acquire_and_label_historical_option(
        plan,
        underlying_1m=_underlying(),
        source=FakeHistoricalSource(empty=True),
        archive=ImmutableOptionArchive(tmp_path),
    )
    store = ImmutableEpisodeLabelStore(tmp_path)
    store.save(plan, row)
    assert store.load(plan) is not None

    raw_path = Path(json.loads(row["raw_archive_paths_json"])[0])
    sidecar_path = raw_path.with_suffix("").with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text())
    sidecar["request"]["security_id"] = 999
    sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises(
        ImmutableArchiveIntegrityError,
        match="request/provenance",
    ):
        store.load(plan)

    sidecar["request"]["security_id"] = plan.security_id
    sidecar["empty_response_confirmations"] = 1
    sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises(
        ImmutableArchiveIntegrityError,
        match="lacks two independent confirmations",
    ):
        store.load(plan)


def test_acquisition_run_rejects_nonfinal_setup_ledger(tmp_path: Path):
    events_path = tmp_path / "events.parquet"
    pd.DataFrame(
        [
            {
                **_event(),
                "policy_direction_eligible": True,
            }
        ]
    ).to_parquet(events_path, index=False)
    with pytest.raises(RuntimeError, match="requires the final setup ledger"):
        run_option_label_experiment(
            events_path=events_path,
            max_events=1,
            plan_only=False,
        )


def test_final_setup_ledger_gate_verifies_source_and_output_hashes(
    tmp_path: Path,
    monkeypatch,
):
    import experiments.build_mover_option_labels as experiment

    monkeypatch.setattr(experiment, "CACHE_DIR", tmp_path)
    setup_root = tmp_path / "option_mover" / "kronos_first" / "setups"
    setup_root.mkdir(parents=True)
    episodes_path = tmp_path / "option_mover" / "kronos_first" / "episodes.parquet"
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"episode_id": ["E1"], "symbol": ["ABC"]}
    ).to_parquet(episodes_path, index=False)
    events = pd.DataFrame(
        [
            {
                **_event(),
                "episode_id": "E1",
                "policy_data_eligible": True,
                "holding_date": pd.Timestamp("2026-01-06"),
            }
        ]
    )
    events_path = setup_root / "events.parquet"
    events.to_parquet(events_path, index=False)
    audit_path = setup_root / "episode_setup_audit.parquet"
    pd.DataFrame({"episode_id": ["E1"]}).to_parquet(audit_path, index=False)
    sources = {}
    for name in (
        "cash.parquet",
        "minute_manifest.csv",
        "minute_summary.json",
        "entry_validation.csv",
        "holding_validation.csv",
        "holding_requirements.parquet",
    ):
        path = tmp_path / name
        path.write_text(name)
        sources[name] = path
    pd.DataFrame(
        [{"security_id": 123, "status": "complete"}]
    ).to_csv(sources["minute_manifest.csv"], index=False)
    sources["minute_summary.json"].write_text(
        json.dumps(
            {
                "status": "complete",
                "security_ids_failed": 0,
                "data_end_cap": "2026-01-06",
                "live_or_order_endpoints_used": False,
            }
        )
    )
    summary = {
        "status": "complete",
        "symbols_failed": 0,
        "events": 1,
        "episodes_audited": 1,
        "symbols_requested": 1,
        "events_data_eligible": 1,
        "live_or_order_endpoints_used": False,
        "setup_engine_version": "test",
        "minute_data_end": "2026-01-06",
        "output_events_sha256": _sha256(events_path),
        "output_episode_setup_audit_sha256": _sha256(audit_path),
        "input_episodes_path": str(episodes_path),
        "input_episodes_sha256": _sha256(episodes_path),
        "input_cash_reference_path": str(sources["cash.parquet"]),
        "input_cash_reference_sha256": _sha256(sources["cash.parquet"]),
        "input_minute_manifest_path": str(sources["minute_manifest.csv"]),
        "input_minute_manifest_sha256": _sha256(
            sources["minute_manifest.csv"]
        ),
        "input_minute_summary_path": str(sources["minute_summary.json"]),
        "input_minute_summary_sha256": _sha256(
            sources["minute_summary.json"]
        ),
        "entry_validation_source": str(sources["entry_validation.csv"]),
        "entry_validation_sha256": _sha256(
            sources["entry_validation.csv"]
        ),
        "holding_validation_source": str(sources["holding_validation.csv"]),
        "holding_validation_sha256": _sha256(
            sources["holding_validation.csv"]
        ),
        "holding_requirements_source": str(
            sources["holding_requirements.parquet"]
        ),
        "holding_requirements_sha256": _sha256(
            sources["holding_requirements.parquet"]
        ),
    }
    (setup_root / "summary.json").write_text(json.dumps(summary))

    verified = _setup_ledger_audit(events_path, events)
    assert verified["final"] is True
    invalid_policy = events.copy()
    invalid_policy["policy_data_eligible"] = invalid_policy[
        "policy_data_eligible"
    ].astype(object)
    invalid_policy.loc[0, "policy_data_eligible"] = pd.NA
    rejected_policy = _setup_ledger_audit(events_path, invalid_policy)
    assert rejected_policy["final"] is False
    assert (
        rejected_policy["checks"][
            "policy_data_eligibility_is_canonical_boolean"
        ]
        is False
    )
    sources["entry_validation.csv"].write_text("mutated")
    rejected = _setup_ledger_audit(events_path, events)
    assert rejected["final"] is False
    assert rejected["checks"]["entry_validation_sha256_matches"] is False
