"""Kronos foundation-model wrapper.

Kronos (https://github.com/shiyu-coder/Kronos) predicts future OHLCV candles
from historical ones. The repo must be cloned into vendor/Kronos (see README);
weights download automatically from Hugging Face on first use.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ROOT
from .data import future_timestamps

VENDOR_KRONOS = ROOT / "vendor" / "Kronos"

KRONOS_COLS = ["open", "high", "low", "close", "volume", "amount"]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _source_tree_sha256(root: Path) -> str | None:
    """Hash executable Python source without reading model weights or caches."""
    if not root.exists():
        return None
    digest = hashlib.sha256()
    files = sorted(
        (
            path
            for path in root.rglob("*.py")
            if ".git" not in path.parts and "__pycache__" not in path.parts
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _git_text(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    return result.stdout.strip()


def _snapshot_identity(identifier: str, revision: str | None) -> dict[str, Any]:
    """Resolve local paths/Hugging Face cache snapshots without network access."""
    requested = Path(identifier).expanduser() if identifier else None
    resolved: Path | None = (
        requested.resolve()
        if requested is not None and requested.exists()
        else None
    )
    if resolved is None and identifier:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(
                identifier,
                "config.json",
                revision=revision or "main",
            )
            if isinstance(cached, str):
                # Keep the cache's snapshots/<commit>/ path rather than
                # resolving the config symlink into blobs/.  The former is the
                # auditable revision identity; the latter loses that identity.
                resolved = Path(cached).absolute().parent
        except (ImportError, OSError, ValueError):
            resolved = None

    identity: dict[str, Any] = {
        "requested_identifier": identifier,
        "requested_revision": revision,
        "local_snapshot": str(resolved) if resolved is not None else None,
    }
    if resolved is not None:
        parts = resolved.parts
        if "snapshots" in parts:
            index = parts.index("snapshots")
            if index + 1 < len(parts):
                identity["snapshot_revision"] = parts[index + 1]
    return identity


def _loaded_revision(component: object) -> str | None:
    for source in (component, getattr(component, "config", None)):
        if source is None:
            continue
        for field in ("_commit_hash", "commit_hash", "revision"):
            value = (
                source.get(field)
                if isinstance(source, dict)
                else getattr(source, field, None)
            )
            if value:
                return str(value)
    return None


@dataclass
class Forecast:
    tf: str
    last_close: float
    pred: pd.DataFrame          # predicted candles indexed by future timestamps
    exp_move_pct: float         # (mean predicted close / last close - 1) * 100
    pred_high: float            # max predicted high over horizon
    pred_low: float             # min predicted low over horizon
    terminal_move_pct: float = float("nan")
    predicted_rv_pct: float = float("nan")
    predicted_range_pct: float = float("nan")

    @property
    def direction(self) -> str:
        return "up" if self.exp_move_pct > 0 else "down"

    def is_bullish(self, min_edge_pct: float) -> bool:
        return self.exp_move_pct >= min_edge_pct


@dataclass(frozen=True)
class ForecastDistribution:
    """Uncalibrated stochastic Kronos paths for scenario research."""

    tf: str
    paths: tuple[Forecast, ...]
    p_terminal_up: float
    terminal_q10_pct: float
    terminal_q50_pct: float
    terminal_q90_pct: float
    rv_q50_pct: float
    range_q50_pct: float


class KronosForecaster:
    def __init__(self, kronos_cfg: dict):
        self.cfg = kronos_cfg
        self._predictor = None
        self._device: str | None = None
        self._last_seed: int | None = None
        self._component_provenance: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _configured_revision(cfg: dict, component: str) -> str | None:
        value = cfg.get(f"{component}_revision", cfg.get("revision"))
        return None if value in (None, "") else str(value)

    @staticmethod
    def _resolved_device(cfg: dict, torch_module: object) -> str:
        device = str(cfg.get("device", "auto"))
        if device == "auto":
            cuda = getattr(torch_module, "cuda", None)
            available = bool(cuda is not None and cuda.is_available())
            return "cuda:0" if available else "cpu"
        return device

    def reseed(self, seed: int | None = None) -> int:
        """Reset every Kronos RNG and request deterministic torch algorithms.

        This deliberately changes process-global Python, NumPy, and torch RNG
        state. Batch builders should call it with a stable batch-derived seed
        immediately before each inference batch so an interrupted resume emits
        the same paths.
        """
        # CUDA >=10.2 requires this workspace choice for deterministic cuBLAS
        # GEMMs.  It must be present before the first CUDA context is created.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        resolved = int(
            self.cfg.get("random_seed", 20260728) if seed is None else seed
        )
        if not 0 <= resolved <= np.iinfo(np.uint32).max:
            raise ValueError("seed must fit in an unsigned 32-bit integer")
        random.seed(resolved)
        np.random.seed(resolved)
        torch.manual_seed(resolved)
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.manual_seed_all(resolved)
        deterministic = getattr(torch, "use_deterministic_algorithms", None)
        if callable(deterministic):
            deterministic(
                True,
                warn_only=bool(
                    self.cfg.get("deterministic_warn_only", False)
                ),
            )
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is not None:
            cudnn.benchmark = False
            cudnn.deterministic = True
        cuda_backends = getattr(getattr(torch, "backends", None), "cuda", None)
        if cuda_backends is not None and cuda is not None and cuda.is_available():
            # PyTorch 2.0's memory-efficient scaled-dot-product attention is
            # not deterministic on this CUDA runtime.  Force the auditable
            # math implementation; Kronos remains otherwise GPU-resident.
            for name, enabled in (
                ("enable_flash_sdp", False),
                ("enable_mem_efficient_sdp", False),
                ("enable_math_sdp", True),
            ):
                setter = getattr(cuda_backends, name, None)
                if callable(setter):
                    setter(enabled)
        self._last_seed = resolved
        return resolved

    def reproducibility_provenance(self) -> dict[str, Any]:
        """Return the complete inputs needed to audit a cached forecast."""
        import torch

        model_revision = self._configured_revision(self.cfg, "model")
        tokenizer_revision = self._configured_revision(self.cfg, "tokenizer")
        model = self._component_provenance.get("model")
        if model is None:
            model = _snapshot_identity(
                str(self.cfg.get("model", "")), model_revision
            )
        tokenizer = self._component_provenance.get("tokenizer")
        if tokenizer is None:
            tokenizer = _snapshot_identity(
                str(self.cfg.get("tokenizer", "")), tokenizer_revision
            )
        vendor_commit = _git_text(VENDOR_KRONOS, "rev-parse", "HEAD")
        dirty_status = _git_text(
            VENDOR_KRONOS,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "*.py",
        )
        vendor_source_hash = _source_tree_sha256(VENDOR_KRONOS)
        wrapper_path = Path(__file__).resolve()
        deterministic_enabled = getattr(
            torch, "are_deterministic_algorithms_enabled", None
        )
        cuda = getattr(torch, "cuda", None)
        return {
            "schema": 1,
            "model": model,
            "tokenizer": tokenizer,
            "vendor": {
                "git_commit": vendor_commit,
                "source_sha256": vendor_source_hash,
                "dirty": bool(dirty_status),
                "dirty_source_sha256": (
                    vendor_source_hash if dirty_status else None
                ),
            },
            "wrapper": {
                "path": str(wrapper_path),
                "sha256": _sha256_bytes(wrapper_path.read_bytes()),
            },
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": str(getattr(torch, "__version__", "unknown")),
                "device": self._device or self._resolved_device(self.cfg, torch),
                "cuda_runtime": str(
                    getattr(getattr(torch, "version", None), "cuda", None)
                ),
                "cuda_device": (
                    str(cuda.get_device_name(0))
                    if cuda is not None and cuda.is_available()
                    else None
                ),
            },
            "inference": {
                "context": int(self.cfg.get("context", 400)),
                "max_context": int(self.cfg.get("max_context", 512)),
                "temperature": float(self.cfg.get("temperature", 1.0)),
                "top_p": float(self.cfg.get("top_p", 0.9)),
                "sample_count": int(self.cfg.get("sample_count", 3)),
                "configured_seed": int(
                    self.cfg.get("random_seed", 20260728)
                ),
                "last_seed": self._last_seed,
                "deterministic_algorithms": (
                    bool(deterministic_enabled())
                    if callable(deterministic_enabled)
                    else None
                ),
                "deterministic_warn_only": bool(
                    self.cfg.get("deterministic_warn_only", False)
                ),
                "cublas_workspace_config": os.environ.get(
                    "CUBLAS_WORKSPACE_CONFIG"
                ),
                "cuda_math_sdp_forced": bool(
                    cuda is not None and cuda.is_available()
                ),
            },
        }

    def reproducibility_fingerprint(self) -> str:
        """Stable SHA-256 cache/provenance key for this Kronos runtime."""
        payload = json.dumps(
            self.reproducibility_provenance(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return _sha256_bytes(payload)

    def _load(self):
        if self._predictor is not None:
            return
        if not VENDOR_KRONOS.exists():
            raise SystemExit(
                f"Kronos repo not found at {VENDOR_KRONOS}.\n"
                "Run: git clone https://github.com/shiyu-coder/Kronos vendor/Kronos"
            )
        sys.path.insert(0, str(VENDOR_KRONOS))
        import torch  # noqa: F401  (fail early with a clear message if missing)
        from model import Kronos, KronosPredictor, KronosTokenizer

        self.reseed()
        device = self._resolved_device(self.cfg, torch)
        self._device = device

        print(f"Loading Kronos ({self.cfg['model']}) on {device}...")
        tokenizer_revision = self._configured_revision(self.cfg, "tokenizer")
        model_revision = self._configured_revision(self.cfg, "model")
        tokenizer_kwargs = (
            {"revision": tokenizer_revision} if tokenizer_revision else {}
        )
        model_kwargs = {"revision": model_revision} if model_revision else {}
        tokenizer = KronosTokenizer.from_pretrained(
            self.cfg["tokenizer"], **tokenizer_kwargs
        )
        model = Kronos.from_pretrained(self.cfg["model"], **model_kwargs)
        tokenizer.eval()
        model.eval()
        self._component_provenance = {
            "tokenizer": {
                **_snapshot_identity(
                    str(self.cfg["tokenizer"]), tokenizer_revision
                ),
                "loaded_revision": _loaded_revision(tokenizer),
            },
            "model": {
                **_snapshot_identity(str(self.cfg["model"]), model_revision),
                "loaded_revision": _loaded_revision(model),
            },
        }
        self._predictor = KronosPredictor(
            model, tokenizer, device=device, max_context=int(self.cfg.get("max_context", 512))
        )

    @staticmethod
    def _validated_y_timestamps(
        x_end: pd.Timestamp | None,
        pred_len: int,
        y_timestamps: pd.Series | pd.DatetimeIndex,
    ) -> pd.Series:
        reviewed = pd.Series(pd.to_datetime(list(y_timestamps)))
        if (
            len(reviewed) != int(pred_len)
            or reviewed.isna().any()
            or not reviewed.is_monotonic_increasing
            or reviewed.duplicated().any()
            or (
                x_end is not None
                and pd.Timestamp(reviewed.iloc[0]) <= pd.Timestamp(x_end)
            )
        ):
            raise ValueError(
                "y_timestamps must contain pred_len unique, increasing "
                "timestamps strictly after the context"
            )
        return reviewed

    def forecast(
        self,
        df: pd.DataFrame,
        tf_name: str,
        pred_len: int,
        *,
        y_timestamps: pd.Series | pd.DatetimeIndex | None = None,
    ) -> Forecast | None:
        """Predict the next pred_len candles for one timeframe."""
        return self._forecast_with_sample_count(
            df,
            tf_name,
            pred_len,
            int(self.cfg.get("sample_count", 3)),
            y_timestamps=y_timestamps,
        )

    def _forecast_with_sample_count(
        self,
        df: pd.DataFrame,
        tf_name: str,
        pred_len: int,
        sample_count: int,
        *,
        y_timestamps: pd.Series | pd.DatetimeIndex | None = None,
    ) -> Forecast | None:
        if df is None or df.empty:
            return None
        self._load()

        context = int(self.cfg.get("context", 400))
        x_df = df.tail(context)
        if len(x_df) < 60:
            print(f"    warn: only {len(x_df)} bars for {tf_name}, skipping forecast")
            return None

        x_timestamp = pd.Series(x_df.index)
        if y_timestamps is None:
            y_timestamp = future_timestamps(x_df.index[-1], tf_name, pred_len)
        else:
            y_timestamp = self._validated_y_timestamps(
                x_df.index[-1], pred_len, y_timestamps
            )

        pred = self._predictor.predict(
            df=x_df[KRONOS_COLS].reset_index(drop=True),
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=float(self.cfg.get("temperature", 1.0)),
            top_p=float(self.cfg.get("top_p", 0.9)),
            sample_count=int(sample_count),
            verbose=False,
        )

        last_close = float(x_df["close"].iloc[-1])
        exp_move_pct = (float(pred["close"].mean()) / last_close - 1.0) * 100.0
        predicted_closes = np.r_[last_close, pred["close"].to_numpy(dtype=float)]
        predicted_rv_pct = (
            float(np.sqrt(np.sum(np.diff(np.log(predicted_closes)) ** 2)) * 100.0)
            if np.all(predicted_closes > 0)
            else float("nan")
        )
        return Forecast(
            tf=tf_name,
            last_close=last_close,
            pred=pred,
            exp_move_pct=exp_move_pct,
            pred_high=float(pred["high"].max()),
            pred_low=float(pred["low"].min()),
            terminal_move_pct=(float(pred["close"].iloc[-1]) / last_close - 1.0) * 100.0,
            predicted_rv_pct=predicted_rv_pct,
            predicted_range_pct=(
                (float(pred["high"].max()) - float(pred["low"].min()))
                / last_close
                * 100.0
            ),
        )

    def forecast_distribution(
        self,
        df: pd.DataFrame,
        tf_name: str,
        pred_len: int,
        *,
        path_count: int = 5,
        y_timestamps: pd.Series | pd.DatetimeIndex | None = None,
    ) -> ForecastDistribution | None:
        """Retain independent paths instead of Kronos' internal path average.

        These empirical quantiles are not probabilities until their coverage is
        calibrated on a strictly out-of-sample history.  They are exposed for
        scenario filtering and diagnostics, never as automatic position size.
        """
        if path_count < 2:
            raise ValueError("path_count must be at least 2")
        if df is None or df.empty:
            return None
        self._load()
        context = int(self.cfg.get("context", 400))
        x_df = df.tail(context)
        if len(x_df) < 60:
            return None
        x_timestamp = pd.Series(x_df.index)
        if y_timestamps is None:
            y_timestamp = future_timestamps(x_df.index[-1], tf_name, pred_len)
        else:
            y_timestamp = self._validated_y_timestamps(
                x_df.index[-1], pred_len, y_timestamps
            )
        if hasattr(self._predictor, "predict_samples"):
            predicted_paths = self._predictor.predict_samples(
                df=x_df[KRONOS_COLS].reset_index(drop=True),
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=float(self.cfg.get("temperature", 1.0)),
                top_p=float(self.cfg.get("top_p", 0.9)),
                sample_count=int(path_count),
                verbose=False,
            )
        else:
            predicted_paths = [
                self._predictor.predict(
                    df=x_df[KRONOS_COLS].reset_index(drop=True),
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    pred_len=pred_len,
                    T=float(self.cfg.get("temperature", 1.0)),
                    top_p=float(self.cfg.get("top_p", 0.9)),
                    sample_count=1,
                    verbose=False,
                )
                for _ in range(int(path_count))
            ]
        last_close = float(x_df["close"].iloc[-1])
        paths = []
        for pred in predicted_paths:
            predicted_closes = np.r_[last_close, pred["close"].to_numpy(dtype=float)]
            paths.append(
                Forecast(
                    tf=tf_name,
                    last_close=last_close,
                    pred=pred,
                    exp_move_pct=(float(pred["close"].mean()) / last_close - 1.0) * 100.0,
                    pred_high=float(pred["high"].max()),
                    pred_low=float(pred["low"].min()),
                    terminal_move_pct=(float(pred["close"].iloc[-1]) / last_close - 1.0) * 100.0,
                    predicted_rv_pct=(
                        float(np.sqrt(np.sum(np.diff(np.log(predicted_closes)) ** 2)) * 100.0)
                        if np.all(predicted_closes > 0)
                        else float("nan")
                    ),
                    predicted_range_pct=(
                        (float(pred["high"].max()) - float(pred["low"].min()))
                        / last_close
                        * 100.0
                    ),
                )
            )
        return self._distribution_from_paths(tf_name, paths)

    @staticmethod
    def _distribution_from_paths(
        tf_name: str,
        paths: list[Forecast],
    ) -> ForecastDistribution | None:
        if len(paths) < 2:
            return None
        terminal = np.array([path.terminal_move_pct for path in paths], dtype=float)
        rv = np.array([path.predicted_rv_pct for path in paths], dtype=float)
        ranges = np.array([path.predicted_range_pct for path in paths], dtype=float)
        return ForecastDistribution(
            tf=tf_name,
            paths=tuple(paths),
            p_terminal_up=float(np.mean(terminal > 0)),
            terminal_q10_pct=float(np.nanquantile(terminal, 0.10)),
            terminal_q50_pct=float(np.nanquantile(terminal, 0.50)),
            terminal_q90_pct=float(np.nanquantile(terminal, 0.90)),
            rv_q50_pct=float(np.nanquantile(rv, 0.50)),
            range_q50_pct=float(np.nanquantile(ranges, 0.50)),
        )

    def forecast_distributions_batch(
        self,
        frames: list[pd.DataFrame],
        tf_name: str,
        pred_len: int,
        *,
        path_count: int = 10,
        y_timestamps: (
            list[pd.Series | pd.DatetimeIndex]
            | tuple[pd.Series | pd.DatetimeIndex, ...]
            | None
        ) = None,
    ) -> list[ForecastDistribution | None]:
        """Batch equal-context series while retaining every reviewed path.

        ``y_timestamps`` is an optional grid per input frame. Supplying exchange-
        reviewed grids prevents a historical prediction horizon from inventing
        overnight, holiday, or other non-session candles.
        """
        if path_count < 2:
            raise ValueError("path_count must be at least 2")
        if not frames:
            return []
        if y_timestamps is not None and len(y_timestamps) != len(frames):
            raise ValueError("y_timestamps must provide one grid per frame")
        self._load()
        context = int(self.cfg.get("context", 400))
        contexts = [frame.tail(context) for frame in frames]
        reviewed_y_timestamps = (
            [
                self._validated_y_timestamps(
                    frame.index[-1] if not frame.empty else None,
                    pred_len,
                    y_timestamps[index],
                )
                for index, frame in enumerate(contexts)
            ]
            if y_timestamps is not None
            else None
        )
        if any(len(frame) < 60 for frame in contexts):
            return [
                self.forecast_distribution(
                    frame,
                    tf_name,
                    pred_len,
                    path_count=path_count,
                    y_timestamps=(
                        reviewed_y_timestamps[index]
                        if reviewed_y_timestamps is not None
                        else None
                    ),
                )
                for index, frame in enumerate(frames)
            ]
        lengths = {len(frame) for frame in contexts}
        if len(lengths) != 1 or not hasattr(self._predictor, "predict_batch"):
            return [
                self.forecast_distribution(
                    frame,
                    tf_name,
                    pred_len,
                    path_count=path_count,
                    y_timestamps=(
                        reviewed_y_timestamps[index]
                        if reviewed_y_timestamps is not None
                        else None
                    ),
                )
                for index, frame in enumerate(frames)
            ]
        x_timestamps = [pd.Series(frame.index) for frame in contexts]
        batch_y_timestamps = reviewed_y_timestamps or [
            future_timestamps(frame.index[-1], tf_name, pred_len)
            for frame in contexts
        ]
        try:
            batches = self._predictor.predict_batch(
                [frame[KRONOS_COLS].reset_index(drop=True) for frame in contexts],
                x_timestamps,
                batch_y_timestamps,
                pred_len,
                T=float(self.cfg.get("temperature", 1.0)),
                top_p=float(self.cfg.get("top_p", 0.9)),
                sample_count=int(path_count),
                verbose=False,
                return_samples=True,
            )
        except TypeError:
            return [
                self.forecast_distribution(
                    frame,
                    tf_name,
                    pred_len,
                    path_count=path_count,
                    y_timestamps=(
                        reviewed_y_timestamps[index]
                        if reviewed_y_timestamps is not None
                        else None
                    ),
                )
                for index, frame in enumerate(frames)
            ]
        output = []
        for frame, predicted_paths in zip(contexts, batches):
            last_close = float(frame["close"].iloc[-1])
            paths = []
            for pred in predicted_paths:
                closes = np.r_[last_close, pred["close"].to_numpy(dtype=float)]
                paths.append(
                    Forecast(
                        tf=tf_name,
                        last_close=last_close,
                        pred=pred,
                        exp_move_pct=(float(pred["close"].mean()) / last_close - 1) * 100,
                        pred_high=float(pred["high"].max()),
                        pred_low=float(pred["low"].min()),
                        terminal_move_pct=(float(pred["close"].iloc[-1]) / last_close - 1) * 100,
                        predicted_rv_pct=(
                            float(np.sqrt(np.sum(np.diff(np.log(closes)) ** 2)) * 100)
                            if np.all(closes > 0)
                            else float("nan")
                        ),
                        predicted_range_pct=(
                            (float(pred["high"].max()) - float(pred["low"].min()))
                            / last_close
                            * 100
                        ),
                    )
                )
            output.append(self._distribution_from_paths(tf_name, paths))
        return output
