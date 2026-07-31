"""Vectorized, point-in-time F&O mover ranking."""

from __future__ import annotations

from datetime import time
from typing import Mapping

import numpy as np
import pandas as pd

from .option_mover import CHECKPOINTS


def causal_open_scale(
    intraday_open: pd.Series,
    official_open: pd.Series,
    *,
    neutral_band: float = 0.02,
) -> tuple[pd.Series, pd.Series]:
    """Return raw and material corporate-action price scales.

    The first regular-session candle can differ slightly from NSE's opening
    auction price even with no corporate action.  Ratios within two percent of
    one are therefore neutralized; material split/bonus-style adjustments are
    retained.  Both inputs are known before the first 09:45 checkpoint.
    """
    if not 0 <= neutral_band < 1:
        raise ValueError("neutral_band must be in [0, 1)")
    intraday = pd.to_numeric(pd.Series(intraday_open), errors="coerce")
    official = pd.to_numeric(pd.Series(official_open), errors="coerce")
    raw = intraday / official
    raw = raw.where(
        np.isfinite(raw)
        & raw.between(0.01, 100.0)
        & intraday.gt(0)
        & official.gt(0)
    )
    material = raw.mask(
        raw.between(1.0 - neutral_band, 1.0 + neutral_band),
        1.0,
    )
    return raw, material


def checkpoint_returns(
    frame: pd.DataFrame,
    *,
    max_abs_return_pct: float = 20.0,
    previous_close_by_session: Mapping[pd.Timestamp, float] | pd.Series | None = None,
    official_open_by_session: Mapping[pd.Timestamp, float] | pd.Series | None = None,
) -> pd.DataFrame:
    """One row per session with previous close and completed checkpoint returns."""
    if frame.empty:
        return pd.DataFrame()
    data = frame.sort_index().copy()
    data.index = pd.DatetimeIndex(pd.to_datetime(data.index), name="time")
    data["session"] = data.index.normalize()
    last = data.groupby("session")["close"].last()
    if previous_close_by_session is None:
        previous = last.shift(1)
        previous_source = "prior_5m_last"
        adjustment_factor = pd.Series(1.0, index=last.index)
        raw_open_scale = pd.Series(1.0, index=last.index)
    else:
        supplied = pd.Series(previous_close_by_session, dtype=float)
        supplied.index = pd.DatetimeIndex(
            pd.to_datetime(supplied.index)
        ).normalize()
        if supplied.index.has_duplicates:
            raise ValueError("previous-close session mapping is not unique")
        previous = pd.to_numeric(
            supplied.reindex(last.index), errors="coerce"
        )
        previous = previous.where(previous.gt(0))
        if official_open_by_session is None:
            adjustment_factor = pd.Series(1.0, index=last.index)
            raw_open_scale = pd.Series(1.0, index=last.index)
            previous_source = "official_session_previous_close"
        else:
            official_open = pd.Series(
                official_open_by_session, dtype=float
            )
            official_open.index = pd.DatetimeIndex(
                pd.to_datetime(official_open.index)
            ).normalize()
            if official_open.index.has_duplicates:
                raise ValueError("official-open session mapping is not unique")
            official_open = pd.to_numeric(
                official_open.reindex(last.index), errors="coerce"
            )
            intraday_open = data.groupby("session")["open"].first().reindex(
                last.index
            )
            raw_open_scale, adjustment_factor = causal_open_scale(
                intraday_open,
                official_open,
            )
            previous = previous * adjustment_factor
            previous_source = (
                "official_previous_close_scaled_by_known_open"
            )
    rows = pd.DataFrame(index=last.index)
    rows["previous_close"] = previous
    rows["previous_close_source"] = previous_source
    rows["raw_open_scale"] = raw_open_scale
    rows["corporate_action_scale"] = adjustment_factor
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
    *,
    require_exact: bool = False,
) -> dict[pd.Timestamp, set[str]]:
    snapshots = {
        pd.Timestamp(day).normalize(): set(group["symbol"].astype(str))
        for day, group in history.groupby("date")
    }
    dates = sorted(snapshots)
    output = {}
    for session in sorted(pd.DatetimeIndex(sessions).normalize().unique()):
        if require_exact:
            output[session] = snapshots.get(session, set())
        else:
            eligible = [day for day in dates if day <= session]
            output[session] = snapshots[max(eligible)] if eligible else set()
    return output


def true_mover_watchlists(
    returns: pd.DataFrame,
    history: pd.DataFrame,
    *,
    top_n: int = 5,
    min_universe_coverage: float = 0.95,
    require_exact_membership: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the full point-in-time universe and accumulate selected names."""
    required = {"date", "symbol", *(item.strftime("%H:%M") for item in CHECKPOINTS)}
    missing = required.difference(returns.columns)
    if missing:
        raise ValueError(f"return table missing columns: {sorted(missing)}")
    membership = membership_by_session(
        history,
        pd.DatetimeIndex(pd.to_datetime(returns["date"])),
        require_exact=require_exact_membership,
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
            checkpoint_rows = []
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
                    checkpoint_rows.append(
                        {
                            "date": session,
                            "checkpoint": label,
                            "symbol": symbol,
                            "side": side,
                            "rank": rank,
                            "return_pct": ret,
                            "first_checkpoint": accumulated[symbol]["first_checkpoint"],
                        }
                    )
            accumulated_count = len(accumulated)
            for selected_row in checkpoint_rows:
                selected_row["accumulated_count"] = accumulated_count
            selected_rows.extend(checkpoint_rows)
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
