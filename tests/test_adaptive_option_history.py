import pandas as pd

from kronos_dhan.adaptive_option_history import required_offsets_for_fixed_strike
from kronos_dhan.option_history import RollingOptionPanel


def test_adaptive_offsets_follow_same_strike_as_atm_moves():
    index = pd.date_range("2026-01-01 09:59", periods=3, freq="min")
    # CALL ATM-1 moves from strike 95 to 105 as ATM rises 100 -> 110.
    frame = pd.DataFrame(
        {
            "strike": [95, 100, 105],
            "open": [10, 10, 10],
            "high": [11, 11, 11],
            "low": [9, 9, 9],
            "close": [10, 10, 10],
            "iv": [20, 20, 20],
            "volume": [1000, 1000, 1000],
            "oi": [5000, 5000, 5000],
            "spot": [100, 105, 110],
        },
        index=index,
    )
    panel = RollingOptionPanel({("CALL", -1): frame})
    need = required_offsets_for_fixed_strike(
        panel,
        option_type="CALL",
        entry_offset=-1,
        signal_complete=index[1],
        strike_interval=5,
    )
    assert need is not None
    assert need.strike == 95
    assert need.entry_time == index[2]
    assert need.required_offsets == (-3, -1)
    assert not need.outside_available_window
