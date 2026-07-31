import importlib.util
from pathlib import Path
import zipfile

import pandas as pd

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "build_nse_cash_reference.py"
)
SPEC = importlib.util.spec_from_file_location("nse_cash_reference", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_extract_equity_reference_is_exact_and_hashed(tmp_path: Path):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("sample.csv", "x\n1\n")
    frame = pd.DataFrame(
        [
            {
                "date": "2026-07-27",
                "symbol": "ABC",
                "series": "EQ",
                "open": 100,
                "high": 110,
                "low": 90,
                "close": 105,
                "prev_close": 99,
                "volume": 1000,
                "schema": "udiff_cm_bhavcopy",
            },
            {
                "date": "2026-07-27",
                "symbol": "ABC",
                "series": "BE",
                "open": 1,
                "high": 1,
                "low": 1,
                "close": 1,
                "prev_close": 1,
                "volume": 1,
                "schema": "udiff_cm_bhavcopy",
            },
        ]
    )
    result = MODULE.extract_equity_reference(
        frame,
        session_date="2026-07-27",
        archive_path=archive,
    )
    assert result["symbol"].tolist() == ["ABC"]
    assert result.loc[0, "prev_close"] == 99
    assert len(result.loc[0, "archive_sha256"]) == 64
