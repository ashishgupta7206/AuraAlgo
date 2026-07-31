"""Fixed-strike reconstruction tests for Dhan rolling-option history."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.dhan_client import DhanClient, DhanError
from kronos_dhan.option_history import RollingOptionPanel, fetch_rolling_option_panel


def _frame(strikes, closes, volumes=None):
    index = pd.to_datetime(["2026-07-01 10:15", "2026-07-01 15:15"])
    volumes = volumes or [1000, 1000]
    return pd.DataFrame(
        {
            "open": closes,
            "high": [value + 1 for value in closes],
            "low": [value - 1 for value in closes],
            "close": closes,
            "iv": [15.0, 14.0],
            "volume": volumes,
            "strike": strikes,
            "oi": [5000, 5200],
            "spot": [25010, 25100],
        },
        index=pd.DatetimeIndex(index, name="time"),
    )


def test_fixed_strike_reconstruction_does_not_teleport():
    # ATM rolls from 25000 to 25100.  At exit, the original 25000 contract is
    # now in ATM-1 and must be used instead of the new ATM close.
    panel = RollingOptionPanel(
        {
            ("CALL", 0): _frame([25000, 25100], [100, 150]),
            ("CALL", -1): _frame([24900, 25000], [125, 70]),
        }
    )
    entry = panel.relative_bar("CALL", 0, "2026-07-01 10:15")
    assert entry is not None and entry.strike == 25000
    exit_bar = panel.fixed_strike_bar("CALL", entry.strike, "2026-07-01 15:15")
    assert exit_bar is not None
    assert exit_bar.requested_offset == -1
    assert exit_bar.close == 70
    assert exit_bar.close != 150


def test_inconsistent_duplicate_contract_bars_fail_closed():
    panel = RollingOptionPanel(
        {
            ("CALL", 0): _frame([25000, 25000], [100, 70]),
            ("CALL", -1): _frame([24900, 25000], [125, 72]),
        }
    )
    assert panel.fixed_strike_bar("CALL", 25000, "2026-07-01 15:15") is None


def test_vectorized_fixed_path_matches_single_bar_lookup():
    panel = RollingOptionPanel(
        {
            ("CALL", 0): _frame([25000, 25100], [100, 150]),
            ("CALL", -1): _frame([24900, 25000], [125, 70]),
        }
    )
    timestamps = panel.timestamps
    bulk = panel.fixed_strike_bars("CALL", 25000, timestamps)
    singles = [
        panel.fixed_strike_bar("CALL", 25000, timestamp)
        for timestamp in timestamps
    ]
    assert bulk == singles
    assert [bar.close if bar else None for bar in bulk] == [100, 70]


def test_fetch_panel_caches_each_request():
    class FakeClient:
        def __init__(self):
            self.calls = 0
            self.expiry_codes = []

        def rolling_option_history(self, *args, **kwargs):
            self.calls += 1
            self.expiry_codes.append(kwargs["expiry_code"])
            return _frame([25000, 25000], [100, 90])

    with tempfile.TemporaryDirectory() as temp:
        client = FakeClient()
        first = fetch_rolling_option_panel(
            client,
            13,
            "2026-07-01",
            "2026-07-10",
            offsets=(0, 1),
            option_types=("CALL",),
            cache_root=Path(temp),
        )
        assert client.calls == 2
        assert client.expiry_codes == [1, 1]
        assert len(first.frames) == 2
        second = fetch_rolling_option_panel(
            client,
            13,
            "2026-07-01",
            "2026-07-10",
            offsets=(0, 1),
            option_types=("CALL",),
            cache_root=Path(temp),
        )
        assert client.calls == 2
        assert len(second.frames) == 2


def test_expired_option_history_rejects_legacy_zero_based_expiry_code():
    client = DhanClient("client", "token")
    with pytest.raises(ValueError, match="1 \\(near\\)"):
        client.rolling_option_history(
            13,
            "2026-07-01",
            "2026-07-02",
            expiry_code=0,
        )


def test_http_200_dhan_error_payload_is_not_treated_as_empty_history(
    monkeypatch,
):
    class ErrorResponse:
        status_code = 200
        text = '{"errorCode":"807","errorMessage":"token expired"}'

        @staticmethod
        def json():
            return {
                "errorCode": "807",
                "errorMessage": "token expired",
            }

    client = DhanClient("client", "token")
    monkeypatch.setattr(
        client.session,
        "post",
        lambda *args, **kwargs: ErrorResponse(),
    )
    with pytest.raises(DhanError, match="HTTP 200 API error"):
        client.rolling_option_history(
            13,
            "2026-07-01",
            "2026-07-02",
        )


def test_fetch_chunks_overlap_boundaries_without_gaps():
    class FakeClient:
        def __init__(self):
            self.requests = []

        def rolling_option_history(self, _, from_date, to_date, **kwargs):
            self.requests.append(
                (pd.Timestamp(from_date).date(), pd.Timestamp(to_date).date())
            )
            return _frame([25000, 25000], [100, 90]).iloc[0:0]

    with tempfile.TemporaryDirectory() as temp:
        client = FakeClient()
        fetch_rolling_option_panel(
            client,
            13,
            "2026-01-01",
            "2026-03-05",
            offsets=(0,),
            option_types=("CALL",),
            cache_root=Path(temp),
        )
        assert len(client.requests) == 3
        assert client.requests[0][0] == pd.Timestamp("2026-01-01").date()
        assert client.requests[-1][1] == pd.Timestamp("2026-03-06").date()
        for (start, end), (next_start, _) in zip(
            client.requests, client.requests[1:]
        ):
            assert 0 < (end - start).days <= 29
            assert next_start == end


def test_read_only_history_fetch_retries_transient_dhan_failure():
    class FlakyClient:
        def __init__(self):
            self.calls = 0

        def rolling_option_history(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise DhanError("HTTP 502")
            return _frame([25000, 25000], [100, 90])

    with tempfile.TemporaryDirectory() as temp:
        client = FlakyClient()
        fetch_rolling_option_panel(
            client,
            13,
            "2026-07-01",
            "2026-07-02",
            offsets=(0,),
            option_types=("CALL",),
            cache_root=Path(temp),
            max_retries=1,
        )
        assert client.calls == 2


def test_fetch_panel_supports_one_trading_date():
    class FakeClient:
        def __init__(self):
            self.requests = []

        def rolling_option_history(self, _, from_date, to_date, **kwargs):
            self.requests.append((pd.Timestamp(from_date), pd.Timestamp(to_date)))
            return _frame([25000, 25000], [100, 90])

    with tempfile.TemporaryDirectory() as temp:
        client = FakeClient()
        fetch_rolling_option_panel(
            client,
            13,
            "2026-07-01",
            "2026-07-01",
            offsets=(0,),
            option_types=("CALL",),
            cache_root=Path(temp),
        )
        assert client.requests == [
            (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-02"))
        ]


if __name__ == "__main__":
    test_fixed_strike_reconstruction_does_not_teleport()
    test_inconsistent_duplicate_contract_bars_fail_closed()
    test_fetch_panel_caches_each_request()
    test_fetch_chunks_overlap_boundaries_without_gaps()
    test_read_only_history_fetch_retries_transient_dhan_failure()
    print("Option-history tests passed.")
