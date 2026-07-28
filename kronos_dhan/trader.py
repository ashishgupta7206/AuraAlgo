"""Trade execution: paper by default, live via Dhan Super Order when enabled."""

from __future__ import annotations

import json
from datetime import datetime

from .config import ROOT
from .dhan_client import DhanClient, DhanError
from .signals import TradeSignal

PAPER_FILE = ROOT / "paper_trades.json"
ORDERS_FILE = ROOT / "orders_log.json"
# Defense-in-depth (arXiv:2603.09219): create this file to instantly halt all
# order placement — delete it to resume. Works mid-loop with no restart.
KILL_SWITCH = ROOT / "KILL_SWITCH"


def _append_json(path, record: dict):
    records = []
    if path.exists():
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []
    records.append(record)
    path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")


class Trader:
    def __init__(self, cfg: dict, client: DhanClient):
        self.cfg = cfg
        self.client = client
        self.live = cfg["mode"] == "live" and cfg["live_confirm"]
        if cfg["mode"] == "live" and not cfg["live_confirm"]:
            print("mode=live but DHAN_LIVE_CONFIRM is not YES -> falling back to PAPER mode.")

    # ------------------------------------------------------------------
    def _traded_today(self, symbol: str) -> bool:
        path = ORDERS_FILE if self.live else PAPER_FILE
        if not path.exists():
            return False
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        today = datetime.now().strftime("%Y-%m-%d")
        return any(r.get("symbol") == symbol and str(r.get("time", "")).startswith(today) for r in records)

    def _open_positions_today(self) -> int:
        path = ORDERS_FILE if self.live else PAPER_FILE
        if not path.exists():
            return 0
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return 0
        today = datetime.now().strftime("%Y-%m-%d")
        return sum(1 for r in records if str(r.get("time", "")).startswith(today))

    # ------------------------------------------------------------------
    def execute(self, signal: TradeSignal) -> bool:
        if KILL_SWITCH.exists():
            print(f"    KILL_SWITCH file present ({KILL_SWITCH}) -> no orders will be placed.")
            return False
        if self._traded_today(signal.symbol):
            print(f"    {signal.symbol}: already traded today, skipping duplicate signal.")
            return False
        if self._open_positions_today() >= int(self.cfg["risk"]["max_open_positions"]):
            print("    max_open_positions reached for today, skipping.")
            return False

        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "symbol": signal.symbol,
            "security_id": signal.security_id,
            "side": "BUY",
            "entry": signal.entry,
            "stop_loss": signal.stop_loss,
            "target": signal.target,
            "quantity": signal.quantity,
            "breakout_level": round(signal.breakout.level.price, 2) if signal.breakout else None,
            "volume_ratio": round(signal.breakout.volume_ratio, 2) if signal.breakout else None,
            "votes": signal.votes,
            "mode": "live" if self.live else "paper",
        }

        if not self.live:
            _append_json(PAPER_FILE, record)
            print(f"    PAPER TRADE logged -> {signal}")
            return True

        try:
            resp = self.client.place_super_order(
                security_id=signal.security_id,
                quantity=signal.quantity,
                entry_price=signal.entry,
                target_price=signal.target,
                stop_loss_price=signal.stop_loss,
                product_type=self.cfg["risk"]["product_type"],
                exchange_segment=self.cfg["exchange_segment"],
            )
            record["order_response"] = resp
            _append_json(ORDERS_FILE, record)
            print(f"    LIVE ORDER placed -> {signal} | resp: {resp}")
            return True
        except DhanError as e:
            print(f"    Super order failed ({e}); trying plain LIMIT order without SL/target.")
            try:
                resp = self.client.place_order(
                    security_id=signal.security_id,
                    quantity=signal.quantity,
                    order_type="LIMIT",
                    price=signal.entry,
                    product_type=self.cfg["risk"]["product_type"],
                    exchange_segment=self.cfg["exchange_segment"],
                )
                record["order_response"] = resp
                record["warning"] = "plain order placed; SET STOP LOSS MANUALLY"
                _append_json(ORDERS_FILE, record)
                print(f"    LIVE ORDER placed (no SL leg!) -> {signal} | resp: {resp}")
                return True
            except DhanError as e2:
                print(f"    Order placement failed: {e2}")
                return False
