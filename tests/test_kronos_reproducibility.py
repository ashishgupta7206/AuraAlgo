"""Offline reproducibility and timestamp-grid tests for Kronos."""

from __future__ import annotations

import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kronos_dhan.kronos_model as kronos_model
from kronos_dhan.kronos_model import KRONOS_COLS, KronosForecaster


def _fake_torch(*, cuda_available: bool = False) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.__version__ = "test-torch"
    module.manual_seeds = []
    module.cuda_seeds = []
    module.deterministic_calls = []
    module._deterministic = False
    module.manual_seed = lambda seed: module.manual_seeds.append(seed)

    def use_deterministic_algorithms(enabled, warn_only=False):
        module._deterministic = bool(enabled)
        module.deterministic_calls.append((enabled, warn_only))

    module.use_deterministic_algorithms = use_deterministic_algorithms
    module.are_deterministic_algorithms_enabled = lambda: module._deterministic
    module.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        manual_seed_all=lambda seed: module.cuda_seeds.append(seed),
        get_device_name=lambda index: f"fake-cuda-{index}",
    )
    module.backends = types.SimpleNamespace(
        cudnn=types.SimpleNamespace(benchmark=True, deterministic=False)
    )
    module.version = types.SimpleNamespace(cuda="test-cuda")
    return module


def _frame(end: str = "2026-07-24 15:25") -> pd.DataFrame:
    index = pd.date_range(end=pd.Timestamp(end), periods=80, freq="5min")
    close = np.linspace(100.0, 102.0, len(index))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": 10_000.0,
            "amount": close * 10_000.0,
        },
        index=index,
    )


def _predicted_frame(grid: pd.Series, last: float) -> pd.DataFrame:
    closes = np.linspace(last, last + 1.0, len(grid))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.2,
            "low": closes - 0.2,
            "close": closes,
            "volume": 10_000.0,
            "amount": closes * 10_000.0,
        },
        index=pd.DatetimeIndex(grid),
    )


def test_reseed_resets_python_numpy_and_all_torch_rngs(monkeypatch):
    torch = _fake_torch(cuda_available=True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    forecaster = KronosForecaster({"random_seed": 7})

    assert forecaster.reseed(1234) == 1234
    first = (random.random(), np.random.random())
    forecaster.reseed(1234)
    second = (random.random(), np.random.random())

    assert first == second
    assert torch.manual_seeds == [1234, 1234]
    assert torch.cuda_seeds == [1234, 1234]
    assert torch.deterministic_calls == [(True, False), (True, False)]
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        forecaster.reseed(-1)


def test_load_pins_revisions_and_puts_both_modules_in_eval(
    monkeypatch, tmp_path: Path
):
    torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    vendor = tmp_path / "Kronos"
    vendor.mkdir()
    monkeypatch.setattr(kronos_model, "VENDOR_KRONOS", vendor)

    class Component:
        def __init__(self, revision):
            self.config = {"_commit_hash": f"loaded-{revision}"}
            self.eval_calls = 0

        def eval(self):
            self.eval_calls += 1
            return self

    class Tokenizer:
        calls = []

        @classmethod
        def from_pretrained(cls, identifier, **kwargs):
            cls.calls.append((identifier, kwargs))
            cls.instance = Component(kwargs.get("revision"))
            return cls.instance

    class Model:
        calls = []

        @classmethod
        def from_pretrained(cls, identifier, **kwargs):
            cls.calls.append((identifier, kwargs))
            cls.instance = Component(kwargs.get("revision"))
            return cls.instance

    class Predictor:
        def __init__(self, model, tokenizer, **kwargs):
            self.model = model
            self.tokenizer = tokenizer
            self.kwargs = kwargs

    fake_vendor_model = types.ModuleType("model")
    fake_vendor_model.Kronos = Model
    fake_vendor_model.KronosTokenizer = Tokenizer
    fake_vendor_model.KronosPredictor = Predictor
    monkeypatch.setitem(sys.modules, "model", fake_vendor_model)

    forecaster = KronosForecaster(
        {
            "model": "org/model",
            "model_revision": "model-sha",
            "tokenizer": "org/tokenizer",
            "tokenizer_revision": "tokenizer-sha",
            "device": "cpu",
            "max_context": 512,
            "random_seed": 99,
        }
    )
    try:
        forecaster._load()
    finally:
        if str(vendor) in sys.path:
            sys.path.remove(str(vendor))

    assert Model.calls == [("org/model", {"revision": "model-sha"})]
    assert Tokenizer.calls == [
        ("org/tokenizer", {"revision": "tokenizer-sha"})
    ]
    assert Model.instance.eval_calls == 1
    assert Tokenizer.instance.eval_calls == 1
    assert forecaster._predictor.model is Model.instance
    assert torch.manual_seeds == [99]
    assert (
        forecaster._component_provenance["model"]["loaded_revision"]
        == "loaded-model-sha"
    )


def test_fingerprint_covers_runtime_sources_snapshots_and_settings(
    monkeypatch, tmp_path: Path
):
    torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    source = vendor / "model.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    model_snapshot = tmp_path / "model-snapshot"
    tokenizer_snapshot = tmp_path / "tokenizer-snapshot"
    model_snapshot.mkdir()
    tokenizer_snapshot.mkdir()
    monkeypatch.setattr(kronos_model, "VENDOR_KRONOS", vendor)

    def fake_git(root, *args):
        return "abc123" if args[0] == "rev-parse" else " M model.py"

    monkeypatch.setattr(kronos_model, "_git_text", fake_git)
    forecaster = KronosForecaster(
        {
            "model": str(model_snapshot),
            "tokenizer": str(tokenizer_snapshot),
            "device": "cpu",
            "context": 400,
            "max_context": 512,
            "temperature": 0.8,
            "top_p": 0.95,
            "sample_count": 5,
            "random_seed": 42,
        }
    )

    provenance = forecaster.reproducibility_provenance()
    first = forecaster.reproducibility_fingerprint()
    assert first == forecaster.reproducibility_fingerprint()
    assert len(first) == 64
    assert provenance["vendor"]["git_commit"] == "abc123"
    assert provenance["vendor"]["dirty"] is True
    assert provenance["vendor"]["dirty_source_sha256"]
    assert provenance["wrapper"]["sha256"]
    assert provenance["runtime"]["python"]
    assert provenance["runtime"]["numpy"] == np.__version__
    assert provenance["runtime"]["torch"] == "test-torch"
    assert provenance["runtime"]["device"] == "cpu"
    assert provenance["model"]["local_snapshot"] == str(
        model_snapshot.resolve()
    )
    assert provenance["inference"]["context"] == 400

    source.write_text("VALUE = 2\n", encoding="utf-8")
    assert forecaster.reproducibility_fingerprint() != first


class BatchPredictor:
    def __init__(self):
        self.reviewed_grids = None

    def predict_batch(
        self,
        frames,
        x_timestamps,
        y_timestamps,
        pred_len,
        **kwargs,
    ):
        self.reviewed_grids = [
            pd.DatetimeIndex(grid) for grid in y_timestamps
        ]
        assert all(list(frame.columns) == KRONOS_COLS for frame in frames)
        return [
            [
                _predicted_frame(grid, float(frame["close"].iloc[-1]))
                for _ in range(kwargs["sample_count"])
            ]
            for frame, grid in zip(frames, y_timestamps)
        ]


def test_batch_forecast_uses_per_frame_reviewed_session_grids():
    predictor = BatchPredictor()
    forecaster = KronosForecaster({"context": 80})
    forecaster._predictor = predictor
    frames = [_frame(), _frame()]
    grids = [
        pd.to_datetime(["2026-07-27 09:15", "2026-07-27 09:20"]),
        pd.to_datetime(["2026-07-28 09:15", "2026-07-28 09:20"]),
    ]

    result = forecaster.forecast_distributions_batch(
        frames,
        "5m",
        2,
        path_count=2,
        y_timestamps=grids,
    )

    assert len(result) == 2
    assert all(distribution is not None for distribution in result)
    assert all(
        actual.equals(pd.DatetimeIndex(expected))
        for actual, expected in zip(predictor.reviewed_grids, grids)
    )


def test_batch_forecast_rejects_missing_or_invalid_reviewed_grids():
    forecaster = KronosForecaster({"context": 80})
    forecaster._predictor = BatchPredictor()
    frame = _frame()
    with pytest.raises(ValueError, match="one grid per frame"):
        forecaster.forecast_distributions_batch(
            [frame, frame],
            "5m",
            2,
            path_count=2,
            y_timestamps=[
                pd.to_datetime(["2026-07-27 09:15", "2026-07-27 09:20"])
            ],
        )
    with pytest.raises(ValueError, match="unique, increasing"):
        forecaster.forecast_distributions_batch(
            [frame],
            "5m",
            2,
            path_count=2,
            y_timestamps=[
                pd.to_datetime(["2026-07-27 09:15", "2026-07-27 09:15"])
            ],
        )
