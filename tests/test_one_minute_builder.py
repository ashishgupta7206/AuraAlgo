import importlib.util
from pathlib import Path

import pandas as pd

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "build_option_mover_one_minute_csv.py"
)
SPEC = importlib.util.spec_from_file_location("one_minute_builder", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_requirements_use_first_entries_context_and_exit_cap():
    selected = pd.DataFrame(
        [
            {"date": "2023-01-03", "checkpoint": "09:45", "symbol": "AAA"},
            {"date": "2023-01-03", "checkpoint": "10:45", "symbol": "AAA"},
            {"date": "2023-03-01", "checkpoint": "09:45", "symbol": "BBB"},
            {"date": "2023-04-01", "checkpoint": "13:45", "symbol": "AAA"},
        ]
    )
    mapping = pd.DataFrame(
        [
            {
                "historical_symbol": "AAA",
                "security_id": 1,
                "resolution": "direct",
            },
            {
                "historical_symbol": "BBB",
                "security_id": 1,
                "resolution": "rename_alias",
            },
        ]
    )
    result = MODULE.build_download_requirements(
        selected,
        mapping,
        context_calendar_days=45,
        exit_business_days=2,
        data_end="2023-04-02",
    )
    assert len(result) == 1
    row = result.iloc[0]
    assert row["candidate_episodes"] == 3
    assert row["requested_start"] == pd.Timestamp("2022-11-19")
    assert row["requested_end"] == pd.Timestamp("2023-04-02")
    assert row["historical_symbols"] == "AAA,BBB"


def test_requirements_reject_unmapped_symbols():
    selected = pd.DataFrame(
        [{"date": "2023-01-03", "checkpoint": "09:45", "symbol": "AAA"}]
    )
    mapping = pd.DataFrame(
        [
            {
                "historical_symbol": "BBB",
                "security_id": 2,
                "resolution": "direct",
            }
        ]
    )
    try:
        MODULE.build_download_requirements(selected, mapping)
    except ValueError as exc:
        assert "AAA" in str(exc)
    else:
        raise AssertionError("expected unresolved candidate failure")


def test_missing_ranges_fetch_only_uncovered_edges():
    previous = pd.DataFrame(
        [
            {
                "security_id": 7,
                "status": "complete",
                "requested_start": "2023-01-10",
                "requested_end": "2023-02-10",
            }
        ]
    )
    assert MODULE.missing_download_ranges(
        previous,
        7,
        pd.Timestamp("2023-01-05"),
        pd.Timestamp("2023-02-15"),
    ) == [
        (pd.Timestamp("2023-01-05"), pd.Timestamp("2023-01-09")),
        (pd.Timestamp("2023-02-11"), pd.Timestamp("2023-02-15")),
    ]
    assert MODULE.missing_download_ranges(
        previous,
        7,
        pd.Timestamp("2023-01-15"),
        pd.Timestamp("2023-02-01"),
    ) == []


def test_authentication_failures_are_identified_without_token_text():
    assert MODULE.is_authentication_error(
        "POST /charts/intraday -> HTTP 401: DH-901"
    )
    assert MODULE.is_authentication_error("DH-906 Invalid Token")
    assert not MODULE.is_authentication_error("HTTP 429 rate limited")
