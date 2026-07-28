"""End-to-end Kronos smoke test on synthetic candles (no Dhan credentials needed).

Downloads Kronos-small weights from Hugging Face on first run (~100 MB).
Run:  python tests/test_kronos_smoke.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.kronos_model import KronosForecaster

rng = np.random.default_rng(42)
n = 400
idx = pd.date_range("2026-05-01 09:15", periods=n, freq="15min")
close = 100 + np.cumsum(rng.normal(0.02, 0.4, n))
df = pd.DataFrame(
    {
        "open": close - rng.uniform(0, 0.3, n),
        "high": close + rng.uniform(0.1, 0.6, n),
        "low": close - rng.uniform(0.1, 0.6, n),
        "close": close,
        "volume": rng.integers(10_000, 60_000, n).astype(float),
    },
    index=idx,
)
df["amount"] = df["close"] * df["volume"]

forecaster = KronosForecaster(
    {
        "model": "NeoQuasar/Kronos-small",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "device": "auto",
        "max_context": 512,
        "context": 400,
        "temperature": 1.0,
        "top_p": 0.9,
        "sample_count": 1,
    }
)

fc = forecaster.forecast(df, "15m", pred_len=6)
assert fc is not None, "forecast returned None"
print("\nPredicted next 6 x 15m candles:")
print(fc.pred.round(2).to_string())
print(f"\nlast_close={fc.last_close:.2f}  exp_move={fc.exp_move_pct:+.2f}%  "
      f"direction={fc.direction}  predH={fc.pred_high:.2f}  predL={fc.pred_low:.2f}")

assert list(fc.pred.columns) == ["open", "high", "low", "close", "volume", "amount"]
assert len(fc.pred) == 6
assert fc.pred.index[0] == df.index[-1] + pd.Timedelta(minutes=15)
assert (fc.pred[["open", "high", "low", "close"]] > 0).all().all(), "non-positive prices predicted"
print("\nKronos smoke test passed.")
