import pandas as pd
import pytest

from kronos_dhan.mover_universe import checkpoint_returns, true_mover_watchlists


def _bars(previous: float, today: list[float]) -> pd.DataFrame:
    prior_index = pd.date_range("2026-01-01 09:15", periods=75, freq="5min")
    today_index = pd.date_range("2026-01-02 09:15", periods=len(today), freq="5min")
    values = [previous] * 75 + today
    return pd.DataFrame(
        {
            "open": values,
            "high": values,
            "low": values,
            "close": values,
            "volume": 100,
        },
        index=prior_index.append(today_index),
    )


def test_checkpoint_return_uses_0940_completed_bar():
    today = [101, 102, 103, 104, 105, 106, 999]
    out = checkpoint_returns(_bars(100, today))
    row = out[out["date"] == pd.Timestamp("2026-01-02")].iloc[0]
    assert row["09:45"] == pytest.approx(6.0)


def test_checkpoint_return_uses_official_previous_close_for_first_session():
    frame = _bars(100, [110, 111, 112, 113, 114, 115])
    first_session = frame.index.normalize().min()
    official = pd.Series({first_session: 80.0})
    out = checkpoint_returns(
        frame,
        previous_close_by_session=official,
    )
    row = out[out["date"].eq(first_session)].iloc[0]
    # The first local 5m session has no preceding cached session, but the
    # official same-day bhavcopy previous close makes it rankable.
    assert row["previous_close"] == 80.0
    assert row["previous_close_source"] == "official_session_previous_close"


def test_official_previous_close_is_scaled_for_adjusted_intraday_history():
    frame = _bars(50, [51, 52, 53, 54, 55, 56])
    session = pd.Timestamp("2026-01-02")
    official_previous = pd.Series({session: 100.0})
    official_open = pd.Series({session: 102.0})
    out = checkpoint_returns(
        frame,
        previous_close_by_session=official_previous,
        official_open_by_session=official_open,
    )
    row = out[out["date"].eq(session)].iloc[0]
    # Dhan-like adjusted open 51 versus official 102 gives a 0.5 scale.
    assert row["corporate_action_scale"] == pytest.approx(0.5)
    assert row["previous_close"] == pytest.approx(50.0)
    assert row["09:45"] == pytest.approx(12.0)
    assert (
        row["previous_close_source"]
        == "official_previous_close_scaled_by_known_open"
    )


def test_small_auction_open_difference_is_not_a_corporate_action():
    session = pd.Timestamp("2026-01-05")
    index = pd.date_range("2026-01-05 09:15", periods=6, freq="5min")
    frame = pd.DataFrame(
        {
            "open": [100.4] * 6,
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.5] * 6,
            "volume": [100] * 6,
        },
        index=index,
    )
    result = checkpoint_returns(
        frame,
        previous_close_by_session=pd.Series({session: 99.0}),
        official_open_by_session=pd.Series({session: 100.0}),
    )
    row = result.iloc[0]
    assert row["raw_open_scale"] == pytest.approx(1.004)
    assert row["corporate_action_scale"] == pytest.approx(1.0)
    assert row["previous_close"] == pytest.approx(99.0)


def test_exact_membership_does_not_forward_fill_special_session():
    returns = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2026-01-03"),
                "symbol": f"S{i:02}",
                **{checkpoint: float(i) for checkpoint in (
                    "09:45", "10:45", "11:45", "12:45", "13:45"
                )},
            }
            for i in range(10)
        ]
    )
    history = pd.DataFrame(
        {
            "date": pd.Timestamp("2026-01-02"),
            "symbol": [f"S{i:02}" for i in range(10)],
        }
    )
    selected, audit = true_mover_watchlists(
        returns,
        history,
        top_n=2,
        min_universe_coverage=1.0,
        require_exact_membership=True,
    )
    assert selected.empty
    assert not audit["accepted"].any()


def test_true_ranking_uses_point_in_time_membership():
    rows = []
    symbols = [f"S{i:02}" for i in range(12)]
    for index, symbol in enumerate(symbols):
        rows.append(
            {
                "date": pd.Timestamp("2026-01-02"),
                "symbol": symbol,
                "09:45": float(index),
                "10:45": float(-index),
                "11:45": float(index),
                "12:45": float(index),
                "13:45": float(index),
            }
        )
    returns = pd.DataFrame(rows)
    history = pd.DataFrame(
        {"date": pd.Timestamp("2026-01-01"), "symbol": symbols[:-1]}
    )
    selected, audit = true_mover_watchlists(
        returns, history, top_n=2, min_universe_coverage=1.0
    )
    first = selected[selected["checkpoint"] == "09:45"]
    assert "S11" not in set(first["symbol"])
    assert set(first[first["side"] == "gainer"]["symbol"]) == {"S09", "S10"}
    assert audit["accepted"].all()


def test_one_failed_checkpoint_excludes_whole_session():
    symbols = [f"S{i:02}" for i in range(10)]
    rows = []
    for index, symbol in enumerate(symbols):
        rows.append(
            {
                "date": pd.Timestamp("2026-01-02"),
                "symbol": symbol,
                "09:45": float(index),
                "10:45": float(index) if index < 9 else float("nan"),
                "11:45": float(index),
                "12:45": float(index),
                "13:45": float(index),
            }
        )
    history = pd.DataFrame(
        {"date": pd.Timestamp("2026-01-01"), "symbol": symbols}
    )
    selected, audit = true_mover_watchlists(
        pd.DataFrame(rows), history, top_n=2, min_universe_coverage=1.0
    )
    assert not audit["accepted"].all()
    assert selected.empty
