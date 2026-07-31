from __future__ import annotations

import pandas as pd

from experiments.build_holding_validation_candidates import map_next_sessions


def test_maps_each_episode_to_strictly_next_observed_session():
    episodes = pd.DataFrame(
        {
            "episode_id": ["a", "b", "c"],
            "date": ["2026-07-24", "2026-07-27", "2026-07-25"],
            "symbol": ["AAA", "BBB", "CCC"],
            "security_id": [1, 2, 3],
        }
    )
    membership = pd.DataFrame(
        {"date": ["2026-07-24", "2026-07-27"]}
    )
    result = map_next_sessions(
        episodes,
        membership,
        terminal_session="2026-07-28",
    ).set_index("episode_id")
    assert result.loc["a", "date"] == pd.Timestamp("2026-07-27")
    assert result.loc["b", "date"] == pd.Timestamp("2026-07-28")
    assert result.loc["c", "date"] == pd.Timestamp("2026-07-27")
    assert result["holding_session_available"].all()
