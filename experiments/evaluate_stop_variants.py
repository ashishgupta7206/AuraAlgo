"""Development-only stop/target selection for authorized setups."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.evaluate_underlying_setups import (
    DEVELOPMENT_END,
    daily_hac_t_stat,
)
from kronos_dhan.config import CACHE_DIR
from kronos_dhan.option_mover import SetupEvent
from kronos_dhan.underlying_study import event_outcome

STUDY = CACHE_DIR / "option_mover" / "underlying_study"
UNDERLYINGS = CACHE_DIR / "option_mover" / "full_underlyings"
MIN_EVENTS = 200
MIN_SESSIONS = 100
MIN_PROFIT_FACTOR = 1.10
MIN_HAC_T = 2.0
MAX_DRAWDOWN_R = 12.0
FEATURE_COLUMNS = (
    "rank_return_pct",
    "distance_vwap_atr",
    "bar_range_atr",
    "volume_ratio",
    "atr_pct",
    "minutes_from_open",
    "selection_side",
    "selection_rank",
    "selection_return_pct",
    "selection_checkpoint_minute",
    "selection_accumulated_count",
)


def _profit_factor(values: pd.Series) -> float:
    positive = float(values[values > 0].sum())
    negative = float(-values[values < 0].sum())
    return positive / negative if negative > 0 else float("inf")


def _max_drawdown(values: pd.Series) -> float:
    equity = values.cumsum()
    return float((equity.cummax() - equity).max()) if len(equity) else float("nan")


def _weekly_lcb(frame: pd.DataFrame, column: str, samples: int = 2_000) -> float:
    weekly = frame.assign(
        week=pd.to_datetime(frame["timestamp"]).dt.to_period("W")
    ).groupby("week")[column].mean().dropna()
    if len(weekly) < 10:
        return float("nan")
    rng = np.random.default_rng(20260728)
    means = [
        rng.choice(weekly.to_numpy(), len(weekly), replace=True).mean()
        for _ in range(samples)
    ]
    return float(np.quantile(means, 0.025))


def _materialize_stop_grid(development: pd.DataFrame) -> pd.DataFrame:
    if development.empty:
        return development.copy()
    mapping = pd.read_parquet(
        UNDERLYINGS / "symbol_mapping.parquet"
    ).set_index("historical_symbol")
    rows = []
    variant_columns = [
        f"{stop_kind}_{target}r_net_r"
        for stop_kind in ("structure", "structure_buffer", "atr")
        for target in (1, 2, 3, 4)
    ]
    for symbol, group in development.groupby("symbol"):
        if symbol not in mapping.index or pd.isna(
            mapping.loc[symbol, "security_id"]
        ):
            raise RuntimeError(f"missing security id for {symbol}")
        path = UNDERLYINGS / (
            f"{int(mapping.loc[symbol, 'security_id'])}_5m.parquet"
        )
        if not path.exists():
            raise RuntimeError(f"missing underlying history for {symbol}")
        bars = pd.read_parquet(path)
        for row in group.itertuples(index=False):
            features = {
                name: float(getattr(row, name))
                for name in FEATURE_COLUMNS
                if hasattr(row, name) and pd.notna(getattr(row, name))
            }
            event = SetupEvent(
                symbol=symbol,
                timestamp=pd.Timestamp(row.timestamp),
                direction=row.direction,
                setup=row.source_setup,
                reference_price=float(row.reference_price),
                structure_stop=float(row.structure_stop),
                rank_return_pct=float(row.rank_return_pct),
                features=features,
                eligible_from=(
                    pd.Timestamp(row.eligible_from)
                    if hasattr(row, "eligible_from")
                    and pd.notna(row.eligible_from)
                    else None
                ),
            )
            outcome = event_outcome(event, bars)
            if outcome is None:
                continue
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp": event.timestamp,
                    "source_signal_time": getattr(
                        row,
                        "source_signal_time",
                        event.timestamp,
                    ),
                    "source_setup": event.setup,
                    "direction": event.direction,
                    **{
                        column: outcome.get(column, np.nan)
                        for column in variant_columns
                    },
                }
            )
    return pd.DataFrame(rows)


def run() -> dict:
    study_summary = json.loads(
        (STUDY / "summary.json").read_text(encoding="utf-8")
    )
    if study_summary.get("status") != "complete":
        raise RuntimeError(
            "underlying study is incomplete; refusing stop selection"
        )
    setup_selection = json.loads(
        (STUDY / "locked_setup_summary.json").read_text(encoding="utf-8")
    )
    allowed = {
        (item["setup"], item["direction"])
        for item in setup_selection["selected_setup_directions"]
    }
    frame = pd.read_parquet(STUDY / "events.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    development = frame[
        frame["sample"].eq("setup")
        & frame["timestamp"].le(DEVELOPMENT_END)
        & frame.apply(
            lambda row: (row["source_setup"], row["direction"]) in allowed, axis=1
        )
    ]
    development = _materialize_stop_grid(development)
    development.to_parquet(
        STUDY / "selected_stop_grid.parquet",
        index=False,
    )
    rows, selections = [], []
    for setup, direction in sorted(allowed):
        group = development[
            development["source_setup"].eq(setup)
            & development["direction"].eq(direction)
        ].sort_values("timestamp")
        candidates = []
        for stop_kind in ("structure", "structure_buffer", "atr"):
            for target in (1, 2, 3, 4):
                column = f"{stop_kind}_{target}r_net_r"
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                valid_group = group.dropna(subset=[column])
                daily_hac_t, sessions = daily_hac_t_stat(
                    valid_group,
                    column,
                )
                metrics = {
                    "setup": setup,
                    "direction": direction,
                    "stop_kind": stop_kind,
                    "target_r": target,
                    "events": len(values),
                    "sessions": sessions,
                    "mean_net_r": float(values.mean()) if len(values) else np.nan,
                    "profit_factor": _profit_factor(values),
                    "daily_hac_t": daily_hac_t,
                    "weekly_lcb_r": _weekly_lcb(valid_group, column),
                    "max_drawdown_r": _max_drawdown(values),
                }
                metrics["passed"] = (
                    metrics["events"] >= MIN_EVENTS
                    and metrics["sessions"] >= MIN_SESSIONS
                    and metrics["mean_net_r"] > 0
                    and metrics["profit_factor"] >= MIN_PROFIT_FACTOR
                    and metrics["daily_hac_t"] >= MIN_HAC_T
                    and metrics["weekly_lcb_r"] > 0
                    and metrics["max_drawdown_r"] <= MAX_DRAWDOWN_R
                )
                rows.append(metrics)
                if metrics["passed"]:
                    candidates.append(metrics)
        if candidates:
            best_mean = max(item["mean_net_r"] for item in candidates)
            close = [
                item for item in candidates
                if best_mean - item["mean_net_r"] <= 0.05
            ]
            best = min(close, key=lambda item: item["target_r"])
            selections.append(
                {
                    "setup": setup,
                    "direction": direction,
                    "stop_kind": best["stop_kind"],
                    "target_r": best["target_r"],
                }
            )
    report = pd.DataFrame(rows)
    report.to_csv(STUDY / "stop_variant_evaluation.csv", index=False)
    result = {
        "status": "complete",
        "selected": selections,
        "option_history_fetch_authorized": bool(selections),
        "terms": {
            "minimum_events": MIN_EVENTS,
            "minimum_sessions": MIN_SESSIONS,
            "minimum_profit_factor": MIN_PROFIT_FACTOR,
            "minimum_hac_t": MIN_HAC_T,
            "maximum_drawdown_r": MAX_DRAWDOWN_R,
            "positive_weekly_lcb": True,
        },
    }
    (STUDY / "locked_stop_selection.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(report.to_string(index=False))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
