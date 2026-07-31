import pandas as pd

from experiments.full_option_mover_backtest import (
    _fetch_stitched_side_panel,
)
from experiments.option_mover_backtest import _label_event
from kronos_dhan.option_history import RollingOptionPanel
from kronos_dhan.option_mover import SetupEvent


def test_stitched_panel_rebases_next_expiry_after_front_expiry(monkeypatch):
    calls = []

    def fake_fetch(
        client,
        *,
        security_id,
        start,
        end,
        expiry_code,
        side,
        offsets,
    ):
        calls.append((pd.Timestamp(start), pd.Timestamp(end), expiry_code))
        timestamp = pd.Timestamp(start) + pd.Timedelta(hours=9, minutes=15)
        frame = pd.DataFrame(
            {
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "iv": [20.0],
                "volume": [1000],
                "strike": [100.0],
                "oi": [5000],
                "spot": [100.0],
            },
            index=pd.DatetimeIndex([timestamp], name="time"),
        )
        return RollingOptionPanel({(side, offsets[0]): frame})

    monkeypatch.setattr(
        "experiments.full_option_mover_backtest._fetch_side_panel",
        fake_fetch,
    )
    panel = _fetch_stitched_side_panel(
        object(),
        security_id=1,
        start="2026-01-27",
        end="2026-01-28",
        expiry_code=2,
        front_expiry="2026-01-27",
        side="CALL",
        offsets=(-1,),
    )
    assert calls == [
        (pd.Timestamp("2026-01-27"), pd.Timestamp("2026-01-27"), 2),
        (pd.Timestamp("2026-01-28"), pd.Timestamp("2026-01-28"), 1),
    ]
    assert panel.timestamps.tolist() == [
        pd.Timestamp("2026-01-27 09:15"),
        pd.Timestamp("2026-01-28 09:15"),
    ]


def test_missing_post_entry_history_charges_full_premium_loss():
    index = pd.to_datetime(
        [
            "2026-01-05 09:49",
            "2026-01-05 09:50",
            "2026-01-05 09:51",
        ]
    )
    option = pd.DataFrame(
        {
            "open": [10.0, 10.0, 10.0],
            "high": [10.2, 10.2, 10.2],
            "low": [9.8, 9.8, 9.8],
            "close": [10.0, 10.0, 10.0],
            "iv": [20.0, 20.0, 20.0],
            "volume": [1000, 1000, 1000],
            "strike": [95.0, 95.0, 95.0],
            "oi": [5000, 5000, 5000],
            "spot": [100.0, 100.0, 100.0],
        },
        index=index,
    )
    panel = RollingOptionPanel({("CALL", -1): option})
    underlying = pd.DataFrame(
        {
            "open": [100.0, 100.0],
            "high": [100.5, 100.5],
            "low": [99.5, 99.5],
            "close": [100.0, 100.0],
            "volume": [100, 100],
        },
        index=pd.to_datetime(
            ["2026-01-05 09:50", "2026-01-05 09:51"]
        ),
    )
    event = SetupEvent(
        "X",
        pd.Timestamp("2026-01-05 09:45"),
        "call",
        "higher_low",
        100,
        98,
        1,
        {"atr_pct": 1.0},
    )
    row = _label_event(
        event,
        panel,
        underlying,
        {"lot_size": 100},
    )
    assert row is not None
    assert row["exit_reason_1r"] == "missing_max_loss"
    assert row["net_1r"] < -3.33
