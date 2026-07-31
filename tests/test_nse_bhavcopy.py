from __future__ import annotations

from datetime import date, time
import importlib.util
import io
from pathlib import Path
import zipfile

import pandas as pd
import pytest

from kronos_dhan.minute_csv import write_security_csv
from kronos_dhan.nse_bhavcopy import (
    BhavcopyCacheError,
    ValidationReason,
    ValidationTolerances,
    archive_filename,
    bhavcopy_cache_path,
    download_bhavcopy,
    normalize_bhavcopy,
    official_bhavcopy_urls,
    read_bhavcopy_archive,
    read_bhavcopy_bytes,
    validate_minute_session,
)


def _zip_csv(filename: str, csv_text: str) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(filename, csv_text)
    return output.getvalue()


def _legacy_payload(day: str = "03-JAN-2023") -> bytes:
    text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,"
        "TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
        f"ABC,EQ,100,105,99,104.5,104.5,98,150,15300,{day},42,"
        "INE000A01000,\n"
    )
    return _zip_csv("cm03JAN2023bhav.csv", text)


def _udiff_payload(day: str = "2025-07-25") -> bytes:
    text = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,"
        "TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,"
        "PrvsClsgPric,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId\n"
        f"{day},{day},CM,NSE,STK,123,INE000A01000,ABC,EQ,"
        "100,105,99,104.5,98,150,15300,42,F1\n"
    )
    return _zip_csv(
        f"BhavCopy_NSE_CM_0_0_0_{day.replace('-', '')}_F_0000.csv",
        text,
    )


def _minute_bars() -> pd.DataFrame:
    index = pd.date_range("2023-01-03 09:15", periods=5, freq="1min")
    opens = pd.Series([100, 101, 102, 103, 104], index=index, dtype=float)
    return pd.DataFrame(
        {
            "open": opens,
            "high": opens + 1,
            "low": opens - 1,
            "close": opens + 0.5,
            "volume": [10, 20, 30, 40, 50],
        },
        index=index,
    )


def _short_session_limits(**overrides) -> ValidationTolerances:
    values = {
        "session_open": time(9, 15),
        "session_close": time(9, 20),
        "min_regular_bars": 5,
        "latest_acceptable_first_bar": time(9, 15),
        "earliest_acceptable_last_bar": time(9, 19),
        "max_consecutive_missing": 0,
    }
    values.update(overrides)
    return ValidationTolerances(**values)


def test_official_url_and_filename_cutover():
    legacy = date(2024, 7, 5)
    current = date(2024, 7, 8)
    assert archive_filename(legacy) == "cm05JUL2024bhav.csv.zip"
    assert archive_filename(current) == (
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip"
    )
    legacy_urls = official_bhavcopy_urls(legacy)
    assert len(legacy_urls) == 2
    assert all("nseindia.com" in url for url in legacy_urls)
    assert "/2024/JUL/cm05JUL2024bhav.csv.zip" in legacy_urls[0]
    assert official_bhavcopy_urls(current) == (
        "https://nsearchives.nseindia.com/content/cm/"
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip",
    )


def test_legacy_and_udiff_schemas_normalize_identically():
    legacy = read_bhavcopy_bytes(
        _legacy_payload(),
        expected_date="2023-01-03",
    )
    udiff = read_bhavcopy_bytes(
        _udiff_payload(),
        expected_date="2025-07-25",
    )
    comparable = [
        "symbol",
        "series",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "turnover",
        "trades",
        "isin",
        "segment",
        "source",
    ]
    assert legacy.loc[0, comparable].to_dict() == udiff.loc[
        0, comparable
    ].to_dict()
    assert legacy.loc[0, "schema"] == "legacy_cm_bhavcopy"
    assert udiff.loc[0, "schema"] == "udiff_cm_bhavcopy"
    assert udiff.loc[0, "instrument_id"] == 123
    assert udiff.loc[0, "session_id"] == "F1"


def test_normalize_rejects_wrong_embedded_date():
    raw = pd.DataFrame(
        [
            {
                "SYMBOL": "ABC",
                "SERIES": "EQ",
                "OPEN": 1,
                "HIGH": 1,
                "LOW": 1,
                "CLOSE": 1,
                "TOTTRDQTY": 1,
                "TIMESTAMP": "03-JAN-2023",
            }
        ]
    )
    with pytest.raises(Exception, match="does not match"):
        normalize_bhavcopy(raw, expected_date="2023-01-04")


def test_unrelated_blank_debt_series_does_not_break_equity_archive():
    raw = pd.DataFrame(
        [
            {
                "SYMBOL": "ABC",
                "SERIES": "EQ",
                "OPEN": 1,
                "HIGH": 1,
                "LOW": 1,
                "CLOSE": 1,
                "TOTTRDQTY": 1,
                "TIMESTAMP": "03-JAN-2023",
            },
            {
                "SYMBOL": "DEBTROW",
                "SERIES": None,
                "OPEN": 100,
                "HIGH": 100,
                "LOW": 100,
                "CLOSE": 100,
                "TOTTRDQTY": 1,
                "TIMESTAMP": "03-JAN-2023",
            },
        ]
    )
    normalized = normalize_bhavcopy(raw, expected_date="2023-01-03")
    assert normalized.loc[0, "series"] == "EQ"
    assert pd.isna(normalized.loc[1, "series"])


class _Response:
    def __init__(self, status_code: int, content: bytes = b""):
        self.status_code = status_code
        self.content = content


class _Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_downloader_falls_back_then_reuses_cache_without_network(tmp_path: Path):
    first_session = _Session(
        [_Response(503), _Response(200, _legacy_payload())]
    )
    path = download_bhavcopy(
        "2023-01-03",
        tmp_path,
        session=first_session,
    )
    assert len(first_session.calls) == 2
    assert path == bhavcopy_cache_path(tmp_path, "2023-01-03")
    assert read_bhavcopy_archive(path).loc[0, "symbol"] == "ABC"

    no_network = _Session([AssertionError("network must not be used")])
    assert download_bhavcopy(
        "2023-01-03",
        tmp_path,
        session=no_network,
    ) == path
    assert no_network.calls == []


def test_invalid_existing_cache_is_not_overwritten(tmp_path: Path):
    path = bhavcopy_cache_path(tmp_path, "2023-01-03")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a zip")
    session = _Session([_Response(200, _legacy_payload())])
    with pytest.raises(BhavcopyCacheError, match="will not be overwritten"):
        download_bhavcopy("2023-01-03", tmp_path, session=session)
    assert path.read_bytes() == b"not a zip"
    assert session.calls == []


def test_minute_session_passes_exact_daily_aggregation():
    official = read_bhavcopy_bytes(_legacy_payload())
    result = validate_minute_session(
        _minute_bars(),
        official,
        symbol="abc",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert result.passed
    assert result.reason_codes == (ValidationReason.PASS.value,)
    assert result.metrics["minute_bars"] == 5
    assert result.metrics["absolute_error_close"] == 0
    assert result.metrics["absolute_error_volume"] == 0


def test_price_and_volume_mismatches_have_separate_reason_codes():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    minute.loc[minute.index[-1], "close"] = 104.7
    minute.loc[minute.index[-1], "volume"] = 49
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert not result.passed
    assert ValidationReason.CLOSE_MISMATCH.value in result.reason_codes
    assert ValidationReason.VOLUME_MISMATCH.value in result.reason_codes
    assert ValidationReason.OPEN_MISMATCH.value not in result.reason_codes
    assert result.metrics["intraday_structure_status"] == "pass"
    assert result.metrics["intraday_structure_reason_codes"] == "PASS"


def test_adjusted_intraday_prices_pass_separate_structure_gate():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    for column in ("open", "high", "low", "close"):
        minute[column] = minute[column] * 0.5
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert not result.passed
    assert result.metrics["official_price_scale"] == pytest.approx(0.5)
    assert result.metrics["intraday_structure_status"] == "pass"
    assert result.metrics["adjusted_absolute_error_high"] == pytest.approx(0)
    assert result.metrics["adjusted_absolute_error_low"] == pytest.approx(0)


def test_regular_session_open_gap_is_not_treated_as_corporate_action():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    minute.loc[minute.index[0], "open"] = 102.5
    minute.loc[minute.index[0], "high"] = 102.5
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert result.metrics["official_price_scale_raw"] == pytest.approx(1.025)
    assert result.metrics["official_price_scale"] == pytest.approx(1.0)
    assert result.metrics["intraday_structure_status"] == "pass"


def test_adjusted_high_mismatch_fails_structure_gate():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    minute.loc[minute.index[-1], "high"] = 110
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert result.metrics["intraday_structure_status"] == "quarantine"
    assert (
        ValidationReason.ADJUSTED_HIGH_MISMATCH.value
        in result.metrics["intraday_structure_reason_codes"]
    )


def test_small_official_auction_extreme_gap_is_not_regular_bar_corruption():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    minute.loc[minute.index[-1], "high"] = 104.75
    minute.loc[minute.index[0], "low"] = 99.20
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(
            intraday_extreme_atol=0.01,
            intraday_extreme_rtol=0.003,
        ),
    )
    assert result.metrics["intraday_structure_status"] == "pass"


def test_large_inward_official_auction_extreme_is_diagnostic_only():
    official = read_bhavcopy_bytes(_legacy_payload())
    official.loc[official.index[0], "high"] = 120.0
    official.loc[official.index[0], "low"] = 80.0
    result = validate_minute_session(
        _minute_bars(),
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(),
    )
    assert result.metrics["intraday_structure_status"] == "pass"


def test_missing_and_duplicate_minutes_are_quarantined_even_if_ohlcv_matches():
    official = read_bhavcopy_bytes(_legacy_payload())
    minute = _minute_bars()
    # Drop two interior zero-volume-shaped rows while preserving aggregate
    # extrema, final close, and total volume in the remaining bars.
    minute.loc[minute.index[0], "volume"] += 50
    minute = minute.drop(minute.index[[1, 2]])
    duplicate = minute.iloc[[0]].copy()
    minute = pd.concat([minute, duplicate])
    result = validate_minute_session(
        minute,
        official,
        symbol="ABC",
        session_date="2023-01-03",
        tolerances=_short_session_limits(
            min_regular_bars=4,
            max_consecutive_missing=1,
        ),
    )
    assert ValidationReason.MINUTE_TIMESTAMP_DUPLICATE.value in result.reason_codes
    assert ValidationReason.MINUTE_COVERAGE_LOW.value in result.reason_codes
    assert ValidationReason.MINUTE_GAP_TOO_LARGE.value in result.reason_codes


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "validate_minute_csv_against_nse.py"
)
SPEC = importlib.util.spec_from_file_location("nse_validation_cli", MODULE_PATH)
CLI = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CLI)


def test_validation_utility_runs_from_local_cache_only(tmp_path: Path):
    candidates = tmp_path / "candidates.csv"
    mapping = tmp_path / "mapping.csv"
    minute_root = tmp_path / "minute"
    cache = tmp_path / "bhavcopy"
    output = tmp_path / "audit"
    pd.DataFrame(
        [
            {"date": "2023-01-03", "symbol": "ABC", "checkpoint": "09:45"},
            {"date": "2023-01-03", "symbol": "ABC", "checkpoint": "10:45"},
        ]
    ).to_csv(candidates, index=False)
    pd.DataFrame(
        [{"historical_symbol": "ABC", "security_id": 123}]
    ).to_csv(mapping, index=False)
    write_security_csv(
        _minute_bars(),
        minute_root,
        123,
        source="local_test",
    )
    archive = bhavcopy_cache_path(cache, "2023-01-03")
    archive.parent.mkdir(parents=True)
    archive.write_bytes(_legacy_payload())

    summary = CLI.run(
        candidates_path=candidates,
        mapping_path=mapping,
        minute_root=minute_root,
        bhavcopy_cache=cache,
        output_dir=output,
        start="2023-01-03",
        end="2023-01-03",
        download_missing=False,
        tolerances=_short_session_limits(),
    )
    assert summary["candidate_sessions"] == 1
    assert summary["passed"] == 1
    assert summary["intraday_structure_passed"] == 1
    assert summary["sessions_from_cache"] == 1
    report = pd.read_csv(output / "session_validation.csv")
    assert report.loc[0, "reason_codes"] == "PASS"
    assert report.loc[0, "security_id"] == 123
