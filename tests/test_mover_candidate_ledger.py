import importlib.util
from pathlib import Path

import pandas as pd

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "build_mover_candidate_ledger.py"
)
SPEC = importlib.util.spec_from_file_location("mover_candidate_ledger", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_build_candidate_tables_tracks_exact_and_accumulated():
    rows = []
    for checkpoint in ("09:45", "10:45"):
        symbols = [f"S{i}" for i in range(10)]
        if checkpoint == "10:45":
            symbols[-1] = "NEW"
        for rank, symbol in enumerate(symbols[:5], 1):
            rows.append(
                {
                    "date": "2026-07-27",
                    "checkpoint": checkpoint,
                    "symbol": symbol,
                    "side": "loser",
                    "rank": rank,
                    "return_pct": -float(rank),
                }
            )
        for rank, symbol in enumerate(symbols[5:], 1):
            rows.append(
                {
                    "date": "2026-07-27",
                    "checkpoint": checkpoint,
                    "symbol": symbol,
                    "side": "gainer",
                    "rank": rank,
                    "return_pct": float(6 - rank),
                }
            )
    mapping = pd.DataFrame(
        {
            "historical_symbol": [f"S{i}" for i in range(10)] + ["NEW"],
            "current_symbol": [f"S{i}" for i in range(10)] + ["NEW"],
            "security_id": list(range(10)) + [10],
            "resolution": "direct",
        }
    )
    exact, decisions, episodes = MODULE.build_candidate_tables(
        pd.DataFrame(rows),
        mapping,
    )
    assert len(exact) == 20
    assert len(decisions[decisions["checkpoint"].eq("09:45")]) == 10
    assert len(decisions[decisions["checkpoint"].eq("10:45")]) == 11
    assert len(episodes) == 11
    carried = decisions[
        decisions["checkpoint"].eq("10:45")
        & decisions["symbol"].eq("S9")
    ].iloc[0]
    assert carried["candidate_cohort"] == "accumulated_carryforward"
