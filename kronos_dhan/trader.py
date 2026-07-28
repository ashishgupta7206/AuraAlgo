"""Trade execution: paper by default, live via Dhan Super Order when enabled."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from .config import ROOT
from .data import MARKET_CLOSE, MARKET_OPEN, now_ist
from .dhan_client import DhanClient, DhanError
from .nse_calendar import CalendarCoverageError, is_nse_fno_session
from .signals import TradeSignal

PAPER_FILE = ROOT / "paper_trades.json"
ORDERS_FILE = ROOT / "orders_log.json"
# Defense-in-depth (arXiv:2603.09219): create this file to instantly halt all
# order placement — delete it to resume. Works mid-loop with no restart.
KILL_SWITCH = ROOT / "KILL_SWITCH"


class TradeJournalError(RuntimeError):
    """The local trade journal is unreadable or cannot be updated safely."""


def _load_json_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TradeJournalError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise TradeJournalError(f"{path.name} must contain a JSON array of objects")
    return value


@contextmanager
def _journal_lock(path: Path) -> Iterator[None]:
    """Serialize writers through a sidecar lock on Windows and POSIX."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with open(lock_path, "a+b") as lock_file:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, records: list[dict]) -> None:
    """Replace a complete journal in one filesystem operation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(records, handle, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _append_json(path: Path, record: dict) -> None:
    with _journal_lock(path):
        records = _load_json_records(path)
        records.append(record)
        try:
            _atomic_write_json(path, records)
        except OSError as exc:
            raise TradeJournalError(f"cannot update {path.name}: {exc}") from exc


def _reviewed_nse_live_order_session() -> tuple[bool, str]:
    """Validate the current IST instant against the reviewed NSE calendar."""
    observed_at = now_ist()
    try:
        is_session = is_nse_fno_session(observed_at.date())
    except CalendarCoverageError as exc:
        return False, f"NSE calendar coverage unavailable: {exc}"
    except Exception as exc:
        return False, f"NSE session calendar validation failed: {exc}"
    if not is_session:
        return (
            False,
            f"{observed_at.date().isoformat()} is not a reviewed NSE trading session",
        )
    if not MARKET_OPEN <= observed_at.time() < MARKET_CLOSE:
        return (
            False,
            (
                f"{observed_at.isoformat()} is outside the reviewed NSE "
                f"session hours {MARKET_OPEN.strftime('%H:%M')}-"
                f"{MARKET_CLOSE.strftime('%H:%M')} IST"
            ),
        )
    return True, observed_at.isoformat()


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
        records = _load_json_records(path)
        today = datetime.now().strftime("%Y-%m-%d")
        return any(r.get("symbol") == symbol and str(r.get("time", "")).startswith(today) for r in records)

    def _open_positions_today(self) -> int:
        path = ORDERS_FILE if self.live else PAPER_FILE
        records = _load_json_records(path)
        today = datetime.now().strftime("%Y-%m-%d")
        return sum(1 for r in records if str(r.get("time", "")).startswith(today))

    # ------------------------------------------------------------------
    @staticmethod
    def _accepted_submission(resp: dict) -> tuple[bool, str]:
        """Validate broker acknowledgement without pretending it is a fill."""
        if not isinstance(resp, dict):
            return False, "non-object broker response"
        order_id = resp.get("orderId") or resp.get("order_id")
        status = str(
            resp.get("orderStatus")
            or resp.get("order_status")
            or resp.get("status")
            or ""
        ).upper()
        rejected = {"REJECTED", "CANCELLED", "CANCELED", "FAILED", "ERROR"}
        if status in rejected:
            reason = (
                resp.get("omsErrorDescription")
                or resp.get("errorMessage")
                or resp.get("remarks")
                or status
            )
            return False, str(reason)
        if not order_id:
            return False, "broker response has no orderId"
        return True, status or "ACKNOWLEDGED"

    # ------------------------------------------------------------------
    def execute(self, signal: TradeSignal) -> bool:
        if KILL_SWITCH.exists():
            print(f"    KILL_SWITCH file present ({KILL_SWITCH}) -> no orders will be placed.")
            return False
        try:
            if self._traded_today(signal.symbol):
                print(f"    {signal.symbol}: already traded today, skipping duplicate signal.")
                return False
            if self._open_positions_today() >= int(self.cfg["risk"]["max_open_positions"]):
                print("    max_open_positions reached for today, skipping.")
                return False
        except TradeJournalError as exc:
            print(f"    trade journal unavailable; failing closed without an order: {exc}")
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
            try:
                _append_json(PAPER_FILE, record)
            except TradeJournalError as exc:
                print(f"    paper journal unavailable; signal was not recorded: {exc}")
                return False
            print(f"    PAPER TRADE logged -> {signal}")
            return True

        session_allowed, session_detail = _reviewed_nse_live_order_session()
        if not session_allowed:
            print(
                "    LIVE order blocked by reviewed NSE session gate: "
                f"{session_detail}"
            )
            return False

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
            accepted, detail = self._accepted_submission(resp)
            if not accepted:
                print(f"    Super order was not accepted: {detail} | resp: {resp}")
                return False
            record["submission_status"] = detail
            try:
                _append_json(ORDERS_FILE, record)
            except TradeJournalError as exc:
                # The broker may already have accepted the submission.  Never
                # retry here: without reconciliation that could duplicate it.
                print(
                    "    CRITICAL: broker accepted the order but the local "
                    f"journal failed: {exc}. Reconcile manually; no retry sent."
                )
                return False
            print(
                "    LIVE Super Order accepted by broker (fill not yet verified) "
                f"-> {signal} | resp: {resp}"
            )
            return True
        except DhanError as e:
            # Never replace a failed protected order with a naked position.
            # Manual review/reconciliation is safer than silently changing the
            # risk profile of the trade.
            print(f"    Super order failed; no fallback order sent: {e}")
            return False
