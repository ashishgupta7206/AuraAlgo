"""Thin REST client for DhanHQ v2 APIs.

Docs: https://dhanhq.co/docs/v2/
- Historical daily:   POST /v2/charts/historical
- Historical intraday: POST /v2/charts/intraday  (intervals: 1, 5, 15, 25, 60 min; max 90 days per call)
- LTP:                POST /v2/marketfeed/ltp
- Orders:             POST /v2/orders
- Super order (entry + target + SL): POST /v2/super/orders
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import pandas as pd
import requests

BASE_URL = "https://api.dhan.co/v2"
IST = "Asia/Kolkata"

# Dhan allows 90 days per intraday call; stay under it.
INTRADAY_CHUNK_DAYS = 75
# Be polite with the rate limiter.
REQUEST_GAP_SEC = 0.35


class DhanError(RuntimeError):
    pass


class DhanClient:
    def __init__(self, client_id: str, access_token: str):
        self.client_id = client_id
        self.session = requests.Session()
        self.session.headers.update(
            {
                "access-token": access_token,
                "client-id": client_id,
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )
        self._last_request_ts = 0.0

    # ------------------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        wait = REQUEST_GAP_SEC - (time.time() - self._last_request_ts)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.post(f"{BASE_URL}{path}", json=payload, timeout=30)
        self._last_request_ts = time.time()
        if resp.status_code != 200:
            raise DhanError(f"POST {path} -> HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    @staticmethod
    def _candles_to_df(data: dict) -> pd.DataFrame:
        if not data or not data.get("timestamp"):
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        idx = (
            pd.to_datetime(pd.Series(data["timestamp"]), unit="s", utc=True)
            .dt.tz_convert(IST)
            .dt.tz_localize(None)
        )
        df = pd.DataFrame(
            {
                "open": pd.to_numeric(data["open"]),
                "high": pd.to_numeric(data["high"]),
                "low": pd.to_numeric(data["low"]),
                "close": pd.to_numeric(data["close"]),
                "volume": pd.to_numeric(data["volume"]),
            },
            index=pd.DatetimeIndex(idx, name="time"),
        )
        return df[~df.index.duplicated(keep="last")].sort_index()

    # ------------------------------------------------------------------
    def daily_history(
        self,
        security_id: str,
        days_back: int,
        exchange_segment: str = "NSE_EQ",
        instrument: str = "EQUITY",
    ) -> pd.DataFrame:
        to_d = datetime.now()
        from_d = to_d - timedelta(days=days_back)
        try:
            data = self._post(
                "/charts/historical",
                {
                    "securityId": str(security_id),
                    "exchangeSegment": exchange_segment,
                    "instrument": instrument,
                    "fromDate": from_d.strftime("%Y-%m-%d"),
                    "toDate": to_d.strftime("%Y-%m-%d"),
                },
            )
            return self._candles_to_df(data)
        except DhanError as e:
            # Dhan's daily endpoint returns DH-905 for a subset of valid NSE
            # symbols (e.g. WIPRO/TITAN/BAJFINANCE — securityId verified against
            # both scrip masters); the intraday endpoint serves them fine, so
            # rebuild daily candles from 60-minute bars.
            if "DH-905" not in str(e):
                raise
            print(f"    daily endpoint rejected securityId {security_id}; "
                  f"falling back to 60m->daily aggregation")
            intra = self.intraday_history(
                security_id, 60, days_back, exchange_segment, instrument
            )
            if intra.empty:
                raise
            return self.aggregate_to_daily(intra)

    @staticmethod
    def aggregate_to_daily(intraday: pd.DataFrame) -> pd.DataFrame:
        """Collapse intraday candles into daily OHLCV (session-aligned)."""
        daily = intraday.groupby(intraday.index.normalize()).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"),
        )
        daily.index.name = "time"
        return daily

    def intraday_history(
        self,
        security_id: str,
        interval: int,
        days_back: int,
        exchange_segment: str = "NSE_EQ",
        instrument: str = "EQUITY",
    ) -> pd.DataFrame:
        """Fetch intraday candles, chunked to respect the 90-day-per-call limit."""
        assert interval in (1, 5, 15, 25, 60), f"Dhan interval must be 1/5/15/25/60, got {interval}"
        frames = []
        to_d = datetime.now()
        remaining = days_back
        while remaining > 0:
            chunk = min(remaining, INTRADAY_CHUNK_DAYS)
            from_d = to_d - timedelta(days=chunk)
            try:
                data = self._post(
                    "/charts/intraday",
                    {
                        "securityId": str(security_id),
                        "exchangeSegment": exchange_segment,
                        "instrument": instrument,
                        "interval": interval,
                        "fromDate": from_d.strftime("%Y-%m-%d"),
                        "toDate": to_d.strftime("%Y-%m-%d"),
                    },
                )
                frames.append(self._candles_to_df(data))
            except DhanError as e:
                # Older chunks may be empty/unavailable; keep what we have.
                if not frames:
                    raise
                print(f"    warn: intraday chunk {from_d.date()}..{to_d.date()} failed: {e}")
                break
            to_d = from_d
            remaining -= chunk
        if not frames:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.concat(frames)
        return df[~df.index.duplicated(keep="last")].sort_index()

    # ------------------------------------------------------------------
    def ltp(self, security_ids: list[str], exchange_segment: str = "NSE_EQ") -> dict[str, float]:
        data = self._post("/marketfeed/ltp", {exchange_segment: [int(s) for s in security_ids]})
        out = {}
        for seg in data.get("data", {}).values():
            for sec_id, quote in seg.items():
                out[str(sec_id)] = float(quote.get("last_price", 0.0))
        return out

    # ------------------------------------------------------------------
    def expiry_list(self, underlying_scrip: int, underlying_seg: str) -> list[str]:
        data = self._post(
            "/optionchain/expirylist",
            {"UnderlyingScrip": int(underlying_scrip), "UnderlyingSeg": underlying_seg},
        )
        return list(data.get("data", []))

    def option_chain(self, underlying_scrip: int, underlying_seg: str, expiry: str) -> dict:
        """Full chain with IV + greeks per strike. Rate limit: 1 req / 3 s."""
        wait = 3.1 - (time.time() - getattr(self, "_last_chain_ts", 0.0))
        if wait > 0:
            time.sleep(wait)
        data = self._post(
            "/optionchain",
            {
                "UnderlyingScrip": int(underlying_scrip),
                "UnderlyingSeg": underlying_seg,
                "Expiry": expiry,
            },
        )
        self._last_chain_ts = time.time()
        return data.get("data", {})

    # ------------------------------------------------------------------
    def place_order(
        self,
        security_id: str,
        quantity: int,
        transaction_type: str = "BUY",
        order_type: str = "MARKET",
        product_type: str = "INTRADAY",
        exchange_segment: str = "NSE_EQ",
        price: float = 0.0,
        trigger_price: float = 0.0,
        correlation_id: str = "",
    ) -> dict:
        payload = {
            "dhanClientId": self.client_id,
            "correlationId": correlation_id or f"kronos-{int(time.time())}",
            "transactionType": transaction_type,
            "exchangeSegment": exchange_segment,
            "productType": product_type,
            "orderType": order_type,
            "validity": "DAY",
            "securityId": str(security_id),
            "quantity": int(quantity),
            "price": float(price),
            "afterMarketOrder": False,
        }
        if trigger_price:
            payload["triggerPrice"] = float(trigger_price)
        return self._post("/orders", payload)

    def place_super_order(
        self,
        security_id: str,
        quantity: int,
        entry_price: float,
        target_price: float,
        stop_loss_price: float,
        transaction_type: str = "BUY",
        order_type: str = "LIMIT",
        product_type: str = "INTRADAY",
        exchange_segment: str = "NSE_EQ",
        correlation_id: str = "",
    ) -> dict:
        """Entry + target + stop-loss in one order (Dhan Super Order)."""
        payload = {
            "dhanClientId": self.client_id,
            "correlationId": correlation_id or f"kronos-{int(time.time())}",
            "transactionType": transaction_type,
            "exchangeSegment": exchange_segment,
            "productType": product_type,
            "orderType": order_type,
            "securityId": str(security_id),
            "quantity": int(quantity),
            "price": float(entry_price),
            "targetPrice": float(target_price),
            "stopLossPrice": float(stop_loss_price),
            "trailingJump": 0,
        }
        return self._post("/super/orders", payload)
