import numpy as np
import pandas as pd

from experiments.evaluate_underlying_setups import hac_t_stat, weekly_block_lcb


def test_hac_t_stat_is_positive_for_persistent_positive_edge():
    values = pd.Series(np.tile([0.1, 0.2, 0.3], 100))
    assert hac_t_stat(values) > 2


def test_weekly_block_lcb_detects_large_setup_delta():
    dates = pd.date_range("2024-01-01", periods=80, freq="W")
    setup = pd.DataFrame({"timestamp": dates, "return_12bar_pct": 1.0})
    placebo = pd.DataFrame({"timestamp": dates, "return_12bar_pct": -1.0})
    assert weekly_block_lcb(setup, placebo, samples=200) > 0
