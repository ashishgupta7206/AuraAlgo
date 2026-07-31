from __future__ import annotations

import pandas as pd

from experiments.build_kronos_first_setups import (
    attach_data_validation_eligibility,
)


def _report(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "date",
            "symbol",
            "intraday_structure_status",
            "intraday_structure_reason_codes",
        ],
    )


def test_entry_and_holding_validation_are_both_required():
    episodes = pd.DataFrame(
        {
            "episode_id": ["a", "b"],
            "date": ["2026-07-27", "2026-07-27"],
            "symbol": ["AAA", "BBB"],
        }
    )
    holding_requirements = pd.DataFrame(
        {
            "episode_id": ["a", "b"],
            "date": ["2026-07-28", "2026-07-28"],
            "symbol": ["AAA", "BBB"],
        }
    )
    entry = _report(
        [
            ("2026-07-27", "AAA", "pass", "PASS"),
            ("2026-07-27", "BBB", "quarantine", "MINUTE_GAP_TOO_LARGE"),
        ]
    )
    holding = _report(
        [
            ("2026-07-28", "AAA", "quarantine", "MINUTE_COVERAGE_LOW"),
            ("2026-07-28", "BBB", "pass", "PASS"),
        ]
    )
    result = attach_data_validation_eligibility(
        episodes,
        entry,
        holding_requirements,
        holding,
    ).set_index("episode_id")
    assert not result["policy_data_eligible"].any()
    assert result.loc["a", "entry_data_valid"]
    assert not result.loc["a", "holding_data_valid"]
    assert not result.loc["b", "entry_data_valid"]
    assert result.loc["b", "holding_data_valid"]
