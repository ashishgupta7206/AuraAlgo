"""Train/evaluate the option-mover probability layer, failing closed."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.ml.option_meta_model import NestedOptionMetaModel

BACKTEST = CACHE_DIR / "option_mover" / "full_option_backtest"
DATA = BACKTEST / "labeled_events.parquet"
REPORT = CACHE_DIR / "option_mover" / "training_report.json"


def run() -> dict:
    cfg = load_config()
    terms = cfg["option_mover"]["promotion"]
    backtest_summary_path = BACKTEST / "summary.json"
    backtest_summary = (
        json.loads(backtest_summary_path.read_text(encoding="utf-8"))
        if backtest_summary_path.exists()
        else {}
    )
    if backtest_summary.get("status") != "complete":
        result = {
            "status": "INCOMPLETE_BACKTEST",
            "eligible": False,
            "message": "Probability training requires a complete option backtest.",
        }
    elif not DATA.exists():
        result = {"status": "NO_DATA", "eligible": False}
    else:
        frame = pd.read_parquet(DATA)
        minimum = int(terms["minimum_development_events"])
        if len(frame) < minimum:
            result = {
                "status": "INSUFFICIENT_EVENTS",
                "eligible": False,
                "events": len(frame),
                "minimum_required": minimum,
                "message": "No model was trained; collecting more observations cannot be skipped.",
            }
        else:
            excluded = {
                "symbol", "signal_time", "strike_selection_time", "entry_time",
                "setup", "direction", "strike", "entry_premium",
                *(f"hit_{r}r" for r in (1, 2, 3, 4)),
                *(f"net_{r}r" for r in (1, 2, 3, 4)),
                *(f"exit_reason_{r}r" for r in (1, 2, 3, 4)),
                *(f"end_{r}r" for r in (1, 2, 3, 4)),
            }
            feature_columns = [
                column
                for column in frame.columns
                if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
            ]
            labels = frame[[f"hit_{r}r" for r in (1, 2, 3, 4)]]
            model = NestedOptionMetaModel()
            oof = model.evaluate(
                frame[feature_columns],
                labels,
                times=frame["signal_time"],
                end_times=frame["end_4r"],
                symbols=frame["symbol"],
                n_splits=int(terms["minimum_outer_folds"]),
            )
            out_path = CACHE_DIR / "option_mover" / "oof_probabilities.parquet"
            oof.to_parquet(out_path, index=False)
            # Evaluation alone does not promote. Profit/cost and calibration
            # gates are assessed from untouched OOF results in a later report.
            result = {
                "status": "OUTER_EVALUATION_COMPLETE",
                "eligible": False,
                "events": len(frame),
                "features": feature_columns,
                "metrics": model.metrics,
                "message": "Research artifact remains non-deployable pending every promotion gate.",
            }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))
    return result


if __name__ == "__main__":
    run()
