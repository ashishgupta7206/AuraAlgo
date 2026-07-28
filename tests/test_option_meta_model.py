import numpy as np
import pandas as pd

from kronos_dhan.ml.option_meta_model import (
    NestedOptionMetaModel,
    expected_calibration_error,
    uniqueness_weights,
)


def test_uniqueness_weights_downweight_all_same_session_events():
    times = pd.Series(pd.to_datetime(["2026-01-01 10:00", "2026-01-01 11:00", "2026-01-02 10:00"]))
    symbols = pd.Series(["A", "B", "A"])
    assert uniqueness_weights(symbols, times).tolist() == [0.5, 0.5, 1.0]


def test_ece_is_zero_for_exact_bin_frequencies():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == 0.0


def test_nested_outer_predictions_are_monotone_and_not_in_sample():
    rng = np.random.default_rng(7)
    n = 420
    signal = rng.normal(size=n)
    X = pd.DataFrame({"signal": signal, "noise": rng.normal(size=n)})
    thresholds = {1: -0.4, 2: 0.0, 3: 0.35, 4: 0.7}
    labels = pd.DataFrame(
        {
            f"hit_{target}r": (signal + rng.normal(0, 0.35, n) > cutoff).astype(int)
            for target, cutoff in thresholds.items()
        }
    )
    times = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
    model = NestedOptionMetaModel(seed=9)
    oof = model.evaluate(
        X,
        labels,
        times=times,
        end_times=times + pd.Timedelta(hours=1),
        symbols=pd.Series([f"S{i % 8}" for i in range(n)]),
        n_splits=3,
        embargo_days=2,
    )
    predicted = oof.dropna(subset=["p1"])
    assert 0 < len(predicted) < n
    assert (predicted["p1"] >= predicted["p2"]).all()
    assert (predicted["p2"] >= predicted["p3"]).all()
    assert (predicted["p3"] >= predicted["p4"]).all()
