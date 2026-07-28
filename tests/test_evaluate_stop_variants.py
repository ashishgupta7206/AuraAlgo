import pandas as pd

from experiments.evaluate_stop_variants import _max_drawdown, _profit_factor


def test_profit_factor_and_drawdown():
    values = pd.Series([1.0, -0.5, 1.0, -0.5])
    assert _profit_factor(values) == 2.0
    assert _max_drawdown(values) == 0.5
