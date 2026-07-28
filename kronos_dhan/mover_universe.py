"""Vectorized, point-in-time F&O mover ranking."""

from __future__ import annotations

from datetime import time
from typing import Mapping

import numpy as np
import pandas as pd

from .option_mover import CHECKPOINTS


def checkpoint_returns(
    frame: pd.DataFrame,
    *,
    max_abs_return_pct: float = 20.0,
) -> pd.DataFrame:
    """One row per session with previous close and completed checkpoint returns."""
    if frame.empty:
        return pd.DataFrame()
    data = frame.sort_index().copy()
    data.index = pd.DatetimeIndex(pd.to_datetime(data.index), name="time")
    data["session"] = data.index.normalize()
    last = data.groupby("session")["close"].last()
    previous = last.shift(1)
    rows = pd.DataFrame(index=last.index)
    rows["previous_close"] = previous
    for checkpoint in CHECKPOINTS:
        completed_start = (
            pd.Timestamp("2000-01-01")
            + pd.Timedelta(hours=checkpoint.hour, minutes=checkpoint.minute)
            - pd.Timedelta(minutes=5)
        ).time()
        values = data[data.index.time == completed_start].groupby("session")["close"].last()
        ret = (values / previous - 1.0) * 100.0
        rows[checkpoint.strftime("%H:%M")] = ret.where(ret.abs() <= max_abs_return_pct)
    rows.index.name = "date"
    return rows.reset_index()


def membership_by_session(
    history: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> dict[pd.Timestamp, set[str]]:
    snapshots = {
        pd.Timestamp(day).normalize(): set(group["symbol"].astype(str))
        for day, group in history.groupby("date")
    }
    dates = sorted(snapshots)
    output = {}
    for session in sorted(pd.DatetimeIndex(sessions).normalize().unique()):
        eligible = [day for day in dates if day <= session]
        output[session] = snapshots[max(eligible)] if eligible else set()
    return output


def true_mover_watchlists(
    returns: pd.DataFrame,
    history: pd.DataFrame,
    *,
    top_n: int = 5,
    min_universe_coverage: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the full point-in-time universe and accumulate selected names."""
    required = {"date", "symbol", *(item.strftime("%H:%M") for item in CHECKPOINTS)}
    missing = required.difference(returns.columns)
    if missing:
        raise ValueError(f"return table missing columns: {sorted(missing)}")
    membership = membership_by_session(
        history, pd.DatetimeIndex(pd.to_datetime(returns["date"]))
    )
    selected_rows, audits = [], []
    for session, day_rows in returns.groupby(pd.to_datetime(returns["date"]).dt.normalize()):
        eligible = membership.get(session, set())
        day_rows = day_rows[day_rows["symbol"].isin(eligible)].copy()
        accumulated: dict[str, dict] = {}
        for checkpoint in CHECKPOINTS:
            label = checkpoint.strftime("%H:%M")
            values = day_rows[["symbol", label]].dropna().drop_duplicates("symbol")
            coverage = len(values) / len(eligible) if eligible else 0.0
            audits.append(
                {
                    "date": session,
                    "checkpoint": label,
                    "eligible_symbols": len(eligible),
                    "available_symbols": len(values),
                    "coverage": coverage,
                    "accepted": coverage >= min_universe_coverage,
                }
            )
            if coverage < min_universe_coverage or len(values) < top_n * 2:
                continue
            values = values.sort_values([label, "symbol"])
            losers = values.head(top_n)
            gainers = values.tail(top_n).sort_values(label, ascending=False)
            for side, block in (("loser", losers), ("gainer", gainers)):
                for rank, row in enumerate(block.itertuples(index=False), 1):
                    symbol = str(row[0])
                    ret = float(row[1])
                    if symbol not in accumulated:
                        accumulated[symbol] = {
                            "first_checkpoint": label,
                            "first_side": side,
                            "first_rank": rank,
                        }
                    selected_rows.append(
                        {
                            "date": session,
                            "checkpoint": label,
                            "symbol": symbol,
                            "side": side,
                            "rank": rank,
                            "return_pct": ret,
                            "first_checkpoint": accumulated[symbol]["first_checkpoint"],
                            "accumulated_count": len(accumulated),
                        }
                    )
    selected = pd.DataFrame(selected_rows)
    audit = pd.DataFrame(audits)
    if len(audit):
        valid_sessions = (
            audit.groupby("date")["accepted"]
            .agg(["count", "all"])
            .query("count == 5 and `all`")
            .index
        )
        if len(selected):
            selected = selected[selected["date"].isin(valid_sessions)].reset_index(
                drop=True
            )
    return selected, audit


def accumulated_symbols_at(
    selected: pd.DataFrame,
    session: pd.Timestamp,
    checkpoint: str,
) -> set[str]:
    """Names selected at or before a checkpoint on one session."""
    rows = selected[
        pd.to_datetime(selected["date"]).dt.normalize().eq(pd.Timestamp(session).normalize())
        & selected["checkpoint"].le(checkpoint)
    ]
    return set(rows["symbol"].astype(str))
