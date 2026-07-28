"""Kronos foundation-model wrapper.

Kronos (https://github.com/shiyu-coder/Kronos) predicts future OHLCV candles
from historical ones. The repo must be cloned into vendor/Kronos (see README);
weights download automatically from Hugging Face on first use.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ROOT
from .data import future_timestamps

VENDOR_KRONOS = ROOT / "vendor" / "Kronos"

KRONOS_COLS = ["open", "high", "low", "close", "volume", "amount"]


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

        seed = int(self.cfg.get("random_seed", 20260728))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        device = self.cfg.get("device", "auto")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print(f"Loading Kronos ({self.cfg['model']}) on {device}...")
        tokenizer = KronosTokenizer.from_pretrained(self.cfg["tokenizer"])
        model = Kronos.from_pretrained(self.cfg["model"])
        self._predictor = KronosPredictor(
            model, tokenizer, device=device, max_context=int(self.cfg.get("max_context", 512))
        )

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
            y_timestamp = pd.Series(pd.to_datetime(list(y_timestamps)))
            if (
                len(y_timestamp) != int(pred_len)
                or y_timestamp.isna().any()
                or not y_timestamp.is_monotonic_increasing
                or y_timestamp.duplicated().any()
                or pd.Timestamp(y_timestamp.iloc[0])
                <= pd.Timestamp(x_df.index[-1])
            ):
                raise ValueError(
                    "y_timestamps must contain pred_len unique, increasing "
                    "timestamps strictly after the context"
                )
            if (
                len(y_timestamp) != int(pred_len)
                or y_timestamp.isna().any()
                or not y_timestamp.is_monotonic_increasing
                or y_timestamp.duplicated().any()
                or pd.Timestamp(y_timestamp.iloc[0])
                <= pd.Timestamp(x_df.index[-1])
            ):
                raise ValueError(
                    "y_timestamps must contain pred_len unique, increasing "
                    "timestamps strictly after the context"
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
            y_timestamp = pd.Series(pd.to_datetime(list(y_timestamps)))
            if (
                len(y_timestamp) != int(pred_len)
                or y_timestamp.isna().any()
                or not y_timestamp.is_monotonic_increasing
                or y_timestamp.duplicated().any()
                or pd.Timestamp(y_timestamp.iloc[0])
                <= pd.Timestamp(x_df.index[-1])
            ):
                raise ValueError(
                    "y_timestamps must contain pred_len unique, increasing "
                    "timestamps strictly after the context"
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
    ) -> list[ForecastDistribution | None]:
        """Batch several equal-context series while retaining every path."""
        if path_count < 2:
            raise ValueError("path_count must be at least 2")
        if not frames:
            return []
        self._load()
        context = int(self.cfg.get("context", 400))
        contexts = [frame.tail(context) for frame in frames]
        if any(len(frame) < 60 for frame in contexts):
            return [
                self.forecast_distribution(
                    frame, tf_name, pred_len, path_count=path_count
                )
                for frame in frames
            ]
        lengths = {len(frame) for frame in contexts}
        if len(lengths) != 1 or not hasattr(self._predictor, "predict_batch"):
            return [
                self.forecast_distribution(
                    frame, tf_name, pred_len, path_count=path_count
                )
                for frame in frames
            ]
        x_timestamps = [pd.Series(frame.index) for frame in contexts]
        y_timestamps = [
            future_timestamps(frame.index[-1], tf_name, pred_len)
            for frame in contexts
        ]
        try:
            batches = self._predictor.predict_batch(
                [frame[KRONOS_COLS].reset_index(drop=True) for frame in contexts],
                x_timestamps,
                y_timestamps,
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
                    frame, tf_name, pred_len, path_count=path_count
                )
                for frame in frames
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
