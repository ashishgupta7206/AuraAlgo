import importlib.util
from pathlib import Path

import pandas as pd
import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "build_mover_kronos_features.py"
)
SPEC = importlib.util.spec_from_file_location(
    "mover_kronos_feature_builder", MODULE_PATH
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_stable_batch_seed_changes_only_with_identity():
    first = MODULE.stable_batch_seed(7, "abc", "1m", 42, 0)
    assert first == MODULE.stable_batch_seed(7, "abc", "1m", 42, 0)
    assert first != MODULE.stable_batch_seed(7, "abc", "5m", 42, 0)
    assert first != MODULE.stable_batch_seed(7, "abc", "1m", 42, 1)


def test_actual_future_timestamps_uses_observed_grid():
    frame = pd.DataFrame(
        {"close": [1, 2, 3]},
        index=pd.DatetimeIndex(
            [
                "2026-01-02 15:29:00",
                "2026-01-05 09:15:00",
                "2026-01-05 09:16:00",
            ]
        ),
    )
    result = MODULE.actual_future_timestamps(
        frame,
        cutoff=pd.Timestamp("2026-01-02 15:29:00"),
        length=2,
    )
    assert result.tolist() == [
        pd.Timestamp("2026-01-05 09:15:00"),
        pd.Timestamp("2026-01-05 09:16:00"),
    ]
    assert (
        MODULE.actual_future_timestamps(
            frame,
            cutoff=pd.Timestamp("2026-01-02 15:29:00"),
            length=3,
        )
        is None
    )


def test_future_labels_are_directional_and_censored():
    frame = pd.DataFrame(
        {"close": [100.0, 98.0, 97.0]},
        index=pd.date_range("2026-01-02 09:15", periods=3, freq="1min"),
    )
    context = frame.iloc[:1]
    result = MODULE._future_labels(
        frame,
        context,
        (1, 2, 3),
        desired_sign=-1,
        prefix="1m",
    )
    assert result["realized_1m_1_raw_pct"] == pytest.approx(-2.0)
    assert result["realized_1m_1_direction_pct"] == pytest.approx(2.0)
    assert result["realized_1m_3_available"] == 0.0
