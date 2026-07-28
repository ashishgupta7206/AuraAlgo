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
