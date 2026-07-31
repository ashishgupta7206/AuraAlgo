import numpy as np
import pandas as pd

from kronos_dhan.fno_history import (
    BhavcopyFile,
    bhavcopy_url,
    build_daily_history,
    contract_metadata_at,
    map_history_to_dhan_master,
    normalize_stock_snapshot,
)


def test_bhavcopy_url_switches_at_udiff_date():
    old, old_schema = bhavcopy_url("2024-07-05")
    new, new_schema = bhavcopy_url("2024-07-08")
    assert old_schema == "legacy"
    assert "FO05JUL2024BHAV.CSV.ZIP" in old.upper()
    assert new_schema == "udiff"
    assert "20240708" in new


def test_legacy_snapshot_infers_lot_and_nearest_expiry():
    raw = pd.DataFrame(
        {
            "INSTRUMENT": ["FUTSTK", "FUTSTK", "OPTSTK", "OPTSTK"],
            "SYMBOL": ["ABC", "ABC", "ABC", "ABC"],
            "EXPIRY_DT": ["25-Jan-2024", "29-Feb-2024", "25-Jan-2024", "25-Jan-2024"],
            "STRIKE_PR": [0, 0, 100, 105],
            "OPTION_TYP": ["XX", "XX", "CE", "CE"],
            "CLOSE": [200, 205, 10, 8],
            "CONTRACTS": [100, 10, 1, 1],
            "VAL_INLAKH": [100, 10.25, 0.01, 0.01],
            "OPEN_INT": [1000, 1000, 1000, 500],
            "CHG_IN_OI": [500, 0, -500, 0],
        }
    )
    out = normalize_stock_snapshot(
        raw, trading_date=pd.Timestamp("2024-01-02"), schema="legacy"
    )
    assert len(out) == 1
    assert out.iloc[0]["nearest_expiry"] == pd.Timestamp("2024-01-25")
    assert out.iloc[0]["lot_size"] == 500
    assert out.iloc[0]["lot_source"] == "open_interest_gcd"
    assert out.iloc[0]["strike_interval"] == 5


def test_udiff_snapshot_uses_reported_lot():
    raw = pd.DataFrame(
        {
            "FinInstrmTp": ["STF", "STO", "STO"],
            "TckrSymb": ["ABC", "ABC", "ABC"],
            "XpryDt": ["2025-07-29"] * 3,
            "StrkPric": [0, 100, 110],
            "OptnTp": [np.nan, "CE", "PE"],
            "ClsPric": [200, 10, 9],
            "TtlTradgVol": [20, 10, 10],
            "TtlTrfVal": [1000, 500, 500],
            "NewBrdLotQty": [75, 75, 75],
            "OpnIntrst": [750, 750, 750],
            "ChngInOpnIntrst": [75, 75, 75],
        }
    )
    out = normalize_stock_snapshot(
        raw, trading_date=pd.Timestamp("2025-07-01"), schema="udiff"
    )
    assert out.iloc[0]["lot_size"] == 75
    assert out.iloc[0]["lot_source"] == "reported"
    assert out.iloc[0]["strike_interval"] == 10


def test_historical_symbol_mapping_uses_original_id_not_successor():
    history = pd.DataFrame({"symbol": ["ZOMATO", "HDFC", "SAME"]})
    master = pd.DataFrame(
        {
            "SEM_EXM_EXCH_ID": ["NSE", "NSE", "NSE"],
            "SEM_INSTRUMENT_NAME": ["EQUITY"] * 3,
            "SEM_SERIES": ["EQ"] * 3,
            "SEM_TRADING_SYMBOL": ["ETERNAL", "HDFCBANK", "SAME"],
            "SEM_SMST_SECURITY_ID": [5097, 1333, 1],
        }
    )
    out = map_history_to_dhan_master(history, master).set_index("historical_symbol")
    assert out.loc["ZOMATO", "security_id"] == 5097
    assert out.loc["ZOMATO", "resolution"] == "rename_alias"
    assert out.loc["HDFC", "security_id"] == 1330
    assert out.loc["HDFC", "resolution"] == "retired_security_id"
    assert out.loc["SAME", "resolution"] == "direct"


def test_contract_metadata_rolls_to_next_month_inside_seven_dte():
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-02", "2026-02-02"]),
            "symbol": ["ABC", "ABC"],
            "nearest_expiry": pd.to_datetime(["2026-01-27", "2026-02-24"]),
            "next_expiry": pd.to_datetime(["2026-02-24", "2026-03-31"]),
            "lot_size": [100, 100],
            "lot_source": ["reported", "reported"],
            "strike_interval": [5.0, 5.0],
        }
    )
    contract = contract_metadata_at(
        history, symbol="ABC", event_date="2026-01-23"
    )
    assert contract is not None
    assert contract["expiry_code"] == 2
    assert contract["front_expiry"] == pd.Timestamp("2026-01-27")
    assert contract["expiry"] == pd.Timestamp("2026-02-24")
    assert contract["dte"] == 32


def test_contract_metadata_rebases_expiry_code_after_front_expiry():
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-02"]),
            "symbol": ["ABC"],
            "nearest_expiry": pd.to_datetime(["2026-01-27"]),
            "next_expiry": pd.to_datetime(["2026-02-24"]),
            "far_expiry": pd.to_datetime(["2026-03-31"]),
            "lot_size": [100],
            "lot_source": ["reported"],
            "strike_interval": [5.0],
        }
    )
    contract = contract_metadata_at(
        history, symbol="ABC", event_date="2026-01-29"
    )
    assert contract is not None
    assert contract["expiry_code"] == 1
    assert contract["front_expiry"] == pd.Timestamp("2026-02-24")
    assert contract["expiry"] == pd.Timestamp("2026-02-24")


def test_daily_history_records_non_trading_weekdays(monkeypatch, tmp_path):
    def fake_fetch(day, **kwargs):
        day = pd.Timestamp(day)
        if day == pd.Timestamp("2026-01-01"):
            return None
        return BhavcopyFile(
            day,
            tmp_path / "x.zip",
            "https://example.test/x",
            "udiff",
        )

    monkeypatch.setattr("kronos_dhan.fno_history.fetch_bhavcopy", fake_fetch)
    monkeypatch.setattr(
        "kronos_dhan.fno_history.read_bhavcopy",
        lambda item: pd.DataFrame({"unused": [1]}),
    )
    monkeypatch.setattr(
        "kronos_dhan.fno_history.normalize_stock_snapshot",
        lambda raw, trading_date, schema, source_url: pd.DataFrame(
            {
                "date": [pd.Timestamp(trading_date)],
                "symbol": ["ABC"],
                "lot_size": [100],
                "strike_interval": [5.0],
            }
        ),
    )
    history, manifest = build_daily_history("2026-01-01", "2026-01-03")
    assert len(manifest) == 2
    assert manifest["schema"].tolist() == ["non_trading_day", "udiff"]
    assert history["date"].tolist() == [pd.Timestamp("2026-01-02")]


def test_daily_history_accepts_observed_special_weekend_session(
    monkeypatch, tmp_path
):
    def fake_fetch(day, **kwargs):
        day = pd.Timestamp(day)
        return BhavcopyFile(
            day,
            tmp_path / "x.zip",
            "https://example.test/x",
            "udiff",
        )

    monkeypatch.setattr("kronos_dhan.fno_history.fetch_bhavcopy", fake_fetch)
    monkeypatch.setattr(
        "kronos_dhan.fno_history.read_bhavcopy",
        lambda item: pd.DataFrame({"unused": [1]}),
    )
    monkeypatch.setattr(
        "kronos_dhan.fno_history.normalize_stock_snapshot",
        lambda raw, trading_date, schema, source_url: pd.DataFrame(
            {
                "date": [pd.Timestamp(trading_date)],
                "symbol": ["ABC"],
                "lot_size": [100],
                "strike_interval": [5.0],
            }
        ),
    )
    sessions = ["2026-01-02", "2026-01-03"]
    history, manifest = build_daily_history(
        "2026-01-01",
        "2026-01-03",
        sessions=sessions,
    )
    assert manifest["date"].tolist() == [
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
    ]
    assert history["date"].tolist() == [
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
    ]
