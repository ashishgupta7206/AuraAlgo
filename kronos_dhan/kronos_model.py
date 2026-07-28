"""Kronos foundation-model wrapper.

Kronos (https://github.com/shiyu-coder/Kronos) predicts future OHLCV candles
from historical ones. The repo must be cloned into vendor/Kronos (see README);
weights download automatically from Hugging Face on first use.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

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

    @property
    def direction(self) -> str:
        return "up" if self.exp_move_pct > 0 else "down"

    def is_bullish(self, min_edge_pct: float) -> bool:
        return self.exp_move_pct >= min_edge_pct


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

        device = self.cfg.get("device", "auto")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print(f"Loading Kronos ({self.cfg['model']}) on {device}...")
        tokenizer = KronosTokenizer.from_pretrained(self.cfg["tokenizer"])
        model = Kronos.from_pretrained(self.cfg["model"])
        self._predictor = KronosPredictor(
            model, tokenizer, device=device, max_context=int(self.cfg.get("max_context", 512))
        )

    def forecast(self, df: pd.DataFrame, tf_name: str, pred_len: int) -> Forecast | None:
        """Predict the next pred_len candles for one timeframe."""
        if df is None or df.empty:
            return None
        self._load()

        context = int(self.cfg.get("context", 400))
        x_df = df.tail(context)
        if len(x_df) < 60:
            print(f"    warn: only {len(x_df)} bars for {tf_name}, skipping forecast")
            return None

        x_timestamp = pd.Series(x_df.index)
        y_timestamp = future_timestamps(x_df.index[-1], tf_name, pred_len)

        pred = self._predictor.predict(
            df=x_df[KRONOS_COLS].reset_index(drop=True),
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=float(self.cfg.get("temperature", 1.0)),
            top_p=float(self.cfg.get("top_p", 0.9)),
            sample_count=int(self.cfg.get("sample_count", 3)),
            verbose=False,
        )

        last_close = float(x_df["close"].iloc[-1])
        exp_move_pct = (float(pred["close"].mean()) / last_close - 1.0) * 100.0
        return Forecast(
            tf=tf_name,
            last_close=last_close,
            pred=pred,
            exp_move_pct=exp_move_pct,
            pred_high=float(pred["high"].max()),
            pred_low=float(pred["low"].min()),
        )
