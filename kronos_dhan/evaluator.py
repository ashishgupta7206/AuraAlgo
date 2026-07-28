"""Autonomous performance evaluation + risk circuit breaker.

Scores past paper/live trades against what the market actually did afterwards
(same triple-barrier rules the backtest uses), keeps a rolling live scorecard,
and — critically for unattended operation — creates the KILL_SWITCH file
automatically when realized performance breaks down. The system polices itself.
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from .config import ROOT
from .costs import CostModel
from .data import fetch_timeframe
from .dhan_client import DhanClient
from .instruments import resolve_symbols
from .ml.labeling import triple_barrier_outcome
from .trader import KILL_SWITCH, ORDERS_FILE, PAPER_FILE


def _load(path) -> list[dict]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def evaluate_trades(cfg: dict, client: DhanClient) -> dict:
    """Resolve outcomes of recorded trades; return a rolling scorecard."""
    cost_model = CostModel.from_cfg(cfg.get("costs"))
    trigger_tf = cfg["breakout"]["trigger_timeframe"]
    max_bars = int(cfg["ml"]["max_holding_bars"])
    changed = False
    summary = {"resolved": 0, "open": 0, "wins": 0, "total_net_r": 0.0, "recent": []}

    for path in (PAPER_FILE, ORDERS_FILE):
        trades = _load(path)
        if not trades:
            continue
        sec_ids = {}
        for tr in trades:
            if "outcome" in tr:
                continue
            sym = tr["symbol"]
            if sym not in sec_ids:
                try:
                    sec_ids.update(resolve_symbols([sym]))
                except Exception:
                    continue
            try:
                df = fetch_timeframe(client, sec_ids[sym], trigger_tf,
                                     cfg["exchange_segment"], cfg["instrument"], days_back=40)
            except Exception as e:
                print(f"  eval fetch failed {sym}: {e}")
                continue
            t0 = pd.Timestamp(tr["time"])
            pos = df.index.searchsorted(t0) - 1  # bar at/just before signal time
            if pos < 0 or pos >= len(df) - 1:
                continue
            out = triple_barrier_outcome(
                df, pos, float(tr["entry"]), float(tr["stop_loss"]),
                float(tr["target"]), max_bars, cost_model, int(tr["quantity"]),
            )
            if out is None:
                continue
            tr["outcome"] = {
                "exit_reason": out.exit_reason,
                "exit_time": str(out.exit_time),
                "exit_price": out.exit_price,
                "net_r": out.net_r,
                "label": out.label,
                "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            }
            changed = True
        if changed:
            path.write_text(json.dumps(trades, indent=2, default=str), encoding="utf-8")

        for tr in trades:
            if "outcome" in tr:
                summary["resolved"] += 1
                summary["wins"] += int(tr["outcome"]["label"])
                summary["total_net_r"] += float(tr["outcome"]["net_r"])
                summary["recent"].append(
                    (tr["outcome"].get("exit_time", ""), float(tr["outcome"]["net_r"]))
                )
            else:
                summary["open"] += 1

    summary["recent"] = [r for _, r in sorted(summary["recent"])]
    return summary


def apply_auto_halt(cfg: dict, summary: dict) -> bool:
    """Create KILL_SWITCH when the rolling live EV breaks down. Returns True if halted."""
    risk = cfg["risk"]
    n = int(risk.get("auto_halt_trades", 10))
    floor = float(risk.get("auto_halt_ev", -0.30))
    recent = summary.get("recent", [])[-n:]
    if len(recent) < n:
        return False
    ev = sum(recent) / len(recent)
    if ev < floor:
        KILL_SWITCH.write_text(
            f"AUTO-HALT {datetime.now().isoformat(timespec='seconds')}\n"
            f"rolling EV over last {n} resolved trades = {ev:+.3f}R < floor {floor:+.2f}R\n"
            "Review the report and retrain before deleting this file.\n",
            encoding="utf-8",
        )
        print(f"!! AUTO-HALT: rolling EV {ev:+.3f}R over last {n} trades — KILL_SWITCH created.")
        return True
    print(f"rolling EV over last {len(recent)} trades: {ev:+.3f}R (floor {floor:+.2f}R) — OK")
    return False
