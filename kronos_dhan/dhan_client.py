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
from datetime import date, datetime, timedelta

import pandas as pd
import requests

BASE_URL = "https://api.dhan.co/v2"
IST = "Asia/Kolkata"

# Dhan allows 90 days per intraday call; stay under it.
INTRADAY_CHUNK_DAYS = 75
# Be polite with the rate limiter.
REQUEST_GAP_SEC = 0.35
QUOTE_REQUEST_GAP_SEC = 1.05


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
        self._last_quote_ts = 0.0

    # ------------------------------------------------------------------
    def _post(self, path: str, payload: dict) -> dict:
        wait = REQUEST_GAP_SEC - (time.time() - self._last_request_ts)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.post(f"{BASE_URL}{path}", json=payload, timeout=30)
        self._last_request_ts = time.time()
        if resp.status_code != 200:
            raise DhanError(f"POST {path} -> HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise DhanError(
                f"POST {path} -> HTTP 200 invalid JSON: {resp.text[:500]}"
            ) from exc
        if isinstance(data, dict) and (
            data.get("errorCode")
            or data.get("errorType")
            or data.get("errorMessage")
            or str(data.get("status", "")).lower()
            in {"error", "failed", "failure"}
        ):
            raise DhanError(
                f"POST {path} -> HTTP 200 API error: "
                f"{str(data)[:500]}"
            )
        return data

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
            data = None
            last_error = None
            for attempt in range(6):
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
                    break
                except DhanError as error:
                    last_error = error
                    if "HTTP 429" not in str(error) or attempt == 5:
                        break
                    time.sleep(min(2 ** (attempt + 1), 30))
            if data is not None:
                frames.append(self._candles_to_df(data))
            else:
                # Older chunks may be empty/unavailable; keep what we have.
                if not frames:
                    raise last_error
                print(
                    f"    warn: intraday chunk {from_d.date()}..{to_d.date()} "
                    f"failed: {last_error}"
                )
                break
            to_d = from_d
            remaining -= chunk
        if not frames:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.concat(frames)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def intraday_history_range(
        self,
        security_id: str,
        interval: int,
        from_date: date | str,
        to_date: date | str,
        exchange_segment: str = "NSE_EQ",
        instrument: str = "EQUITY",
    ) -> pd.DataFrame:
        """Fetch an inclusive date range without backfilling from today."""
        if interval not in (1, 5, 15, 25, 60):
            raise ValueError(
                f"Dhan interval must be 1/5/15/25/60, got {interval}"
            )
        start = pd.Timestamp(from_date).normalize()
        end = pd.Timestamp(to_date).normalize()
        if end < start:
            raise ValueError("to_date must be on or after from_date")
        cursor = start
        final_exclusive = end + pd.Timedelta(days=1)
        frames = []
        while cursor < final_exclusive:
            request_end = min(
                cursor + pd.Timedelta(days=INTRADAY_CHUNK_DAYS),
                final_exclusive,
            )
            data = None
            last_error = None
            for attempt in range(6):
                try:
                    data = self._post(
                        "/charts/intraday",
                        {
                            "securityId": str(security_id),
                            "exchangeSegment": exchange_segment,
                            "instrument": instrument,
                            "interval": interval,
                            "fromDate": cursor.strftime("%Y-%m-%d"),
                            "toDate": request_end.strftime("%Y-%m-%d"),
                        },
                    )
                    break
                except DhanError as error:
                    last_error = error
                    if "HTTP 429" not in str(error) or attempt == 5:
                        raise
                    time.sleep(min(2 ** (attempt + 1), 30))
            if data is None:
                raise last_error or DhanError("empty intraday response")
            frame = self._candles_to_df(data)
            if not frame.empty:
                frames.append(frame)
            cursor = request_end
        if not frames:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"]
            )
        output = pd.concat(frames)
        output = output[~output.index.duplicated(keep="last")].sort_index()
        return output[
            (output.index >= start)
            & (output.index < final_exclusive)
        ]

    # ------------------------------------------------------------------
    def _quote_post(self, path: str, payload: dict) -> dict:
        """Share Dhan's one-request/second budget across all quote routes."""
        wait = QUOTE_REQUEST_GAP_SEC - (
            time.monotonic() - self._last_quote_ts
        )
        if wait > 0:
            time.sleep(wait)
        try:
            return self._post(path, payload)
        finally:
            # Failed quote calls consume the broker-side rate window too.
            self._last_quote_ts = time.monotonic()

    def ltp(self, security_ids: list[str], exchange_segment: str = "NSE_EQ") -> dict[str, float]:
        data = self._quote_post(
            "/marketfeed/ltp",
            {exchange_segment: [int(s) for s in security_ids]},
        )
        out = {}
        for seg in data.get("data", {}).values():
            for sec_id, quote in seg.items():
                out[str(sec_id)] = float(quote.get("last_price", 0.0))
        return out

    def market_quote(
        self, security_ids: list[str | int], exchange_segment: str = "NSE_EQ"
    ) -> dict[str, dict]:
        """Full quote/depth snapshots, rate-limited to one request per second."""
        ids = [int(value) for value in security_ids]
        if not ids or len(ids) > 1_000:
            raise ValueError("market_quote requires between 1 and 1000 security IDs")
        data = self._quote_post(
            "/marketfeed/quote",
            {exchange_segment: ids},
        )
        block = (data.get("data") or {}).get(exchange_segment) or {}
        if not isinstance(block, dict):
            raise DhanError("market quote response has an invalid data block")
        return {str(security_id): quote for security_id, quote in block.items()}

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

    def rolling_option_history(
        self,
        underlying_security_id: int | str,
        from_date: date | str,
        to_date: date | str,
        *,
        instrument: str = "OPTIDX",
        expiry_flag: str = "WEEK",
        expiry_code: int = 1,
        strike: str = "ATM",
        option_type: str = "CALL",
        interval: int = 15,
        exchange_segment: str = "NSE_FNO",
    ) -> pd.DataFrame:
        """Fetch Dhan's continuous expired-option series.

        Dhan stores historical options by relative moneyness (ATM, ATM+1, ...)
        and rolling expiry code, so no expired security-id lookup is required.
        A single request may span at most 30 calendar days.
        """
        if interval not in (1, 5, 15, 25, 60):
            raise ValueError(f"option interval must be 1/5/15/25/60, got {interval}")
        instrument = instrument.upper()
        if instrument not in ("OPTIDX", "OPTSTK"):
            raise ValueError(f"instrument must be OPTIDX or OPTSTK, got {instrument}")
        expiry_flag = expiry_flag.upper()
        if expiry_flag not in ("WEEK", "MONTH"):
            raise ValueError(f"expiry_flag must be WEEK or MONTH, got {expiry_flag}")
        # `/charts/rollingoption` is one-based even though Dhan's generic
        # annexure has historically documented a conflicting zero-based enum.
        # The endpoint and Dhan support use 1=near, 2=next, 3=far; the server
        # rejects 0 as a missing expiryCode.
        if int(expiry_code) not in (1, 2, 3):
            raise ValueError(
                "rolling-option expiry_code must be 1 (near), 2 (next), "
                "or 3 (far)"
            )
        option_type = option_type.upper()
        if option_type not in ("CALL", "PUT"):
            raise ValueError(f"option_type must be CALL or PUT, got {option_type}")
        strike = strike.upper()
        # Dhan currently documents a wider expired-option window for indices
        # than for stock options.  Fail before making a request instead of
        # accepting a series that the endpoint cannot faithfully provide.
        max_offset = 10 if instrument == "OPTIDX" else 3
        valid_strikes = {"ATM"} | {
            f"ATM{sign}{n}" for sign in ("+", "-") for n in range(1, max_offset + 1)
        }
        if strike not in valid_strikes:
            raise ValueError(f"invalid rolling strike {strike}")

        from_d = pd.Timestamp(from_date).date()
        to_d = pd.Timestamp(to_date).date()
        if to_d <= from_d:
            raise ValueError("to_date must be after from_date")
        if (to_d - from_d).days > 30:
            raise ValueError("Dhan rolling-option requests may span at most 30 days")

        required = ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]
        payload = {
            "exchangeSegment": exchange_segment,
            "interval": str(interval),
            "securityId": int(underlying_security_id),
            "instrument": instrument,
            "expiryFlag": expiry_flag,
            "expiryCode": int(expiry_code),
            "strike": strike,
            "drvOptionType": option_type,
            "requiredData": required,
            "fromDate": from_d.isoformat(),
            "toDate": to_d.isoformat(),
        }
        response = self._post("/charts/rollingoption", payload)
        side = "ce" if option_type == "CALL" else "pe"
        block = (response.get("data") or {}).get(side) or {}
        timestamps = block.get("timestamp") or []
        columns = required
        if not timestamps:
            return pd.DataFrame(columns=columns)

        n = len(timestamps)
        values = {}
        for col in columns:
            raw = block.get(col) or []
            if len(raw) != n:
                raise DhanError(
                    f"rolling-option response length mismatch for {col}: "
                    f"{len(raw)} values vs {n} timestamps"
                )
            values[col] = pd.to_numeric(pd.Series(raw), errors="coerce").to_numpy()
        idx = (
            pd.to_datetime(pd.Series(timestamps), unit="s", utc=True)
            .dt.tz_convert(IST)
            .dt.tz_localize(None)
        )
        df = pd.DataFrame(values, index=pd.DatetimeIndex(idx, name="time"))
        return df[~df.index.duplicated(keep="last")].sort_index()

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
