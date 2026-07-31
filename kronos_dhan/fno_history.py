"""Point-in-time NSE F&O membership and contract metadata.

NSE changed its public bhavcopy schema in July 2024.  This module normalizes
both the legacy FO bhavcopy and the UDiFF common bhavcopy into one stock-level
snapshot with the actual listed expiry, board lot and strike interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path
import time
from typing import Iterable
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from .config import CACHE_DIR

ARCHIVE = CACHE_DIR / "nse_fno_bhavcopy"
UDIFF_START = pd.Timestamp("2024-07-08")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; kronos-dhan-research/1.0)",
    "Accept": "application/zip,*/*",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}

# Symbol-only corporate continuity. Merger targets such as HDFC->HDFCBANK and
# IDFC->IDFCFIRSTB are deliberately absent because their price histories are
# not economically continuous.
CURRENT_SYMBOL_ALIASES = {
    "GMRINFRA": "GMRAIRPORT",
    "GUJGASLTD": "GUJENERGY",
    "IBULHSGFIN": "SAMMAANCAP",
    "L&TFH": "LTF",
    "LTIM": "LTM",
    "MCDOWELL-N": "UNITDSPR",
    "PVR": "PVRINOX",
    "TATAMOTORS": "TMPV",
    "ZOMATO": "ETERNAL",
}

# Original NSE security IDs for companies that later merged, restructured, or
# left the active master. They retrieve the retired company's own candles;
# they are never aliases to a successor company's price series.
RETIRED_SECURITY_IDS = {
    "HDFC": 1330,
    "IDFC": 11957,
    "PEL": 2412,
}


@dataclass(frozen=True)
class BhavcopyFile:
    trading_date: pd.Timestamp
    path: Path
    url: str
    schema: str


def bhavcopy_url(day: date | pd.Timestamp) -> tuple[str, str]:
    day = pd.Timestamp(day)
    if day >= UDIFF_START:
        name = f"BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
        return f"https://nsearchives.nseindia.com/content/fo/{name}", "udiff"
    month = day.strftime("%b").upper()
    name = f"fo{day:%d}{month}{day:%Y}bhav.csv.zip"
    return (
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
        f"{day:%Y}/{month}/{name}",
        "legacy",
    )


def fetch_bhavcopy(
    day: date | pd.Timestamp,
    *,
    refresh: bool = False,
    timeout: float = 30.0,
    retries: int = 2,
    session: requests.Session | None = None,
) -> BhavcopyFile | None:
    """Download one official NSE file, returning None for non-trading days."""
    day = pd.Timestamp(day).normalize()
    url, schema = bhavcopy_url(day)
    folder = ARCHIVE / f"{day:%Y}" / f"{day:%m}"
    path = folder / url.rsplit("/", 1)[-1]
    if path.exists() and not refresh:
        return BhavcopyFile(day, path, url, schema)
    http = session or requests.Session()
    http.headers.update(HEADERS)
    for attempt in range(retries + 1):
        response = http.get(url, timeout=timeout)
        if response.status_code == 404:
            return None
        if response.status_code == 200 and response.content[:2] == b"PK":
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            return BhavcopyFile(day, path, url, schema)
        if attempt == retries:
            response.raise_for_status()
        time.sleep(1.5 * (attempt + 1))
    return None


def read_bhavcopy(item: BhavcopyFile) -> pd.DataFrame:
    with ZipFile(item.path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV in {item.path}, found {members}")
        return pd.read_csv(archive.open(members[0]), low_memory=False)


def _rounded_lot(value: float) -> float:
    """Round a turnover-implied legacy lot to a stable exchange-like integer."""
    if not np.isfinite(value) or value <= 0:
        return np.nan
    if value >= 100:
        # NSE stock-option lots are overwhelmingly quoted in 25-unit steps.
        # Turnover uses traded value rather than the closing price, so a finer
        # rounding grid would preserve VWAP noise (e.g. infer 740 instead of
        # the reported 750).
        step = 25
    else:
        step = 1
    return float(max(step, round(value / step) * step))


def _strike_interval(options: pd.DataFrame, symbol: str, expiry: pd.Timestamp) -> float:
    rows = options[
        options["symbol"].eq(symbol)
        & options["expiry"].eq(expiry)
        & options["strike"].gt(0)
    ]
    strikes = np.sort(rows["strike"].dropna().unique())
    differences = np.diff(strikes)
    differences = differences[differences > 1e-8]
    return float(np.min(differences)) if len(differences) else np.nan


def normalize_stock_snapshot(
    raw: pd.DataFrame,
    *,
    trading_date: pd.Timestamp,
    schema: str,
    source_url: str = "",
) -> pd.DataFrame:
    """Normalize a daily bhavcopy into one row per stock F&O underlying."""
    trading_date = pd.Timestamp(trading_date).normalize()
    if schema == "udiff":
        normalized = pd.DataFrame(
            {
                "instrument": raw["FinInstrmTp"].astype(str),
                "symbol": raw["TckrSymb"].astype(str).str.upper(),
                "expiry": pd.to_datetime(raw["XpryDt"], errors="coerce"),
                "strike": pd.to_numeric(raw["StrkPric"], errors="coerce"),
                "option_type": raw["OptnTp"].astype(str),
                "close": pd.to_numeric(raw["ClsPric"], errors="coerce"),
                "contracts": pd.to_numeric(raw["TtlTradgVol"], errors="coerce"),
                "turnover_rupees": pd.to_numeric(raw["TtlTrfVal"], errors="coerce"),
                "lot_reported": pd.to_numeric(raw["NewBrdLotQty"], errors="coerce"),
                "open_interest": pd.to_numeric(raw["OpnIntrst"], errors="coerce"),
                "change_oi": pd.to_numeric(raw["ChngInOpnIntrst"], errors="coerce"),
            }
        )
        futures_code, options_code = "STF", "STO"
    elif schema == "legacy":
        normalized = pd.DataFrame(
            {
                "instrument": raw["INSTRUMENT"].astype(str),
                "symbol": raw["SYMBOL"].astype(str).str.upper(),
                "expiry": pd.to_datetime(raw["EXPIRY_DT"], errors="coerce"),
                "strike": pd.to_numeric(raw["STRIKE_PR"], errors="coerce"),
                "option_type": raw["OPTION_TYP"].astype(str),
                "close": pd.to_numeric(raw["CLOSE"], errors="coerce"),
                "contracts": pd.to_numeric(raw["CONTRACTS"], errors="coerce"),
                "turnover_rupees": pd.to_numeric(raw["VAL_INLAKH"], errors="coerce")
                * 100_000.0,
                "lot_reported": np.nan,
                "open_interest": pd.to_numeric(raw["OPEN_INT"], errors="coerce"),
                "change_oi": pd.to_numeric(raw["CHG_IN_OI"], errors="coerce"),
            }
        )
        futures_code, options_code = "FUTSTK", "OPTSTK"
    else:
        raise ValueError(f"unknown bhavcopy schema {schema}")

    futures = normalized[
        normalized["instrument"].eq(futures_code)
        & normalized["expiry"].ge(trading_date)
    ].copy()
    options = normalized[normalized["instrument"].eq(options_code)].copy()
    if futures.empty:
        return pd.DataFrame(
            columns=[
                "date", "symbol", "nearest_expiry", "lot_size", "lot_source",
                "next_expiry", "far_expiry", "strike_interval", "source_schema",
                "source_url",
            ]
        )
    futures = futures.sort_values(["symbol", "expiry"])
    nearest = futures.groupby("symbol", as_index=False).first()
    rows = []
    for row in nearest.itertuples(index=False):
        listed_expiries = (
            futures.loc[futures["symbol"].eq(row.symbol), "expiry"]
            .dropna()
            .drop_duplicates()
            .sort_values()
            .tolist()
        )
        inferred = (
            row.turnover_rupees / (row.contracts * row.close)
            if row.contracts > 0 and row.close > 0
            else np.nan
        )
        if np.isfinite(row.lot_reported) and row.lot_reported > 0:
            lot, lot_source = float(row.lot_reported), "reported"
        else:
            symbol_rows = normalized[normalized["symbol"].eq(row.symbol)]
            oi_values = pd.concat(
                [
                    symbol_rows["open_interest"].abs(),
                    symbol_rows["change_oi"].abs(),
                ],
                ignore_index=True,
            )
            oi_values = (
                pd.to_numeric(oi_values, errors="coerce")
                .dropna()
                .astype(np.int64)
            )
            oi_values = oi_values[oi_values > 0]
            gcd_lot = (
                float(np.gcd.reduce(oi_values.to_numpy()))
                if len(oi_values)
                else np.nan
            )
            if (
                np.isfinite(gcd_lot)
                and gcd_lot > 0
                and np.isfinite(inferred)
                and 0.75 <= gcd_lot / inferred <= 1.25
            ):
                lot, lot_source = gcd_lot, "open_interest_gcd"
            else:
                lot, lot_source = _rounded_lot(float(inferred)), "turnover_inferred"
        rows.append(
            {
                "date": trading_date,
                "symbol": row.symbol,
                "nearest_expiry": pd.Timestamp(row.expiry).normalize(),
                "next_expiry": (
                    pd.Timestamp(listed_expiries[1]).normalize()
                    if len(listed_expiries) >= 2
                    else pd.NaT
                ),
                "far_expiry": (
                    pd.Timestamp(listed_expiries[2]).normalize()
                    if len(listed_expiries) >= 3
                    else pd.NaT
                ),
                "lot_size": lot,
                "lot_source": lot_source,
                "strike_interval": _strike_interval(options, row.symbol, row.expiry),
                "source_schema": schema,
                "source_url": source_url,
            }
        )
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def monthly_snapshot_dates(start: str | date, end: str | date) -> list[pd.Timestamp]:
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    months = pd.period_range(start, end, freq="M")
    return [max(start, period.start_time.normalize()) for period in months]


def build_monthly_history(
    start: str | date,
    end: str | date,
    *,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch the first available trading-day snapshot of every month."""
    snapshots, manifest = [], []
    for month_start in monthly_snapshot_dates(start, end):
        selected = None
        for offset in range(10):
            day = month_start + pd.Timedelta(days=offset)
            if day > pd.Timestamp(end) or day.weekday() >= 5:
                continue
            item = fetch_bhavcopy(day, refresh=refresh)
            if item is None:
                continue
            raw = read_bhavcopy(item)
            snapshot = normalize_stock_snapshot(
                raw,
                trading_date=day,
                schema=item.schema,
                source_url=item.url,
            )
            if snapshot.empty:
                continue
            snapshots.append(snapshot)
            selected = item
            manifest.append(
                {
                    "month": f"{month_start:%Y-%m}",
                    "snapshot_date": day,
                    "symbols": len(snapshot),
                    "schema": item.schema,
                    "path": str(item.path),
                    "source_url": item.url,
                }
            )
            break
        if selected is None:
            manifest.append(
                {
                    "month": f"{month_start:%Y-%m}",
                    "snapshot_date": pd.NaT,
                    "symbols": 0,
                    "schema": "missing",
                    "path": "",
                    "source_url": "",
                }
            )
    history = pd.concat(snapshots, ignore_index=True) if snapshots else pd.DataFrame()
    return history, pd.DataFrame(manifest)


def build_daily_history(
    start: str | date,
    end: str | date,
    *,
    refresh: bool = False,
    sessions: Iterable[str | date | pd.Timestamp] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch exact trading-date metadata.

    ``sessions`` should be the observed exchange-session calendar when it is
    available.  Falling back to weekdays preserves the standalone downloader's
    historical behavior, but would omit special weekend trading sessions.
    """
    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    if end_day < start_day:
        raise ValueError("end must not precede start")
    snapshots, manifest = [], []
    http = requests.Session()
    http.headers.update(HEADERS)
    if sessions is None:
        requested = pd.DatetimeIndex(pd.date_range(start_day, end_day, freq="B"))
    else:
        requested = pd.DatetimeIndex(pd.to_datetime(list(sessions))).normalize()
        requested = requested[
            (requested >= start_day) & (requested <= end_day)
        ].drop_duplicates().sort_values()
    for number, day in enumerate(requested, 1):
        try:
            item = fetch_bhavcopy(
                day,
                refresh=refresh,
                retries=4,
                session=http,
            )
            if item is None:
                manifest.append(
                    {
                        "date": day,
                        "symbols": 0,
                        "schema": "non_trading_day",
                        "path": "",
                        "source_url": "",
                        "error": "",
                    }
                )
                continue
            snapshot = normalize_stock_snapshot(
                read_bhavcopy(item),
                trading_date=day,
                schema=item.schema,
                source_url=item.url,
            )
            snapshots.append(snapshot)
            manifest.append(
                {
                    "date": day,
                    "symbols": len(snapshot),
                    "schema": item.schema,
                    "path": str(item.path),
                    "source_url": item.url,
                    "error": "",
                }
            )
        except Exception as exc:
            manifest.append(
                {
                    "date": day,
                    "symbols": 0,
                    "schema": "error",
                    "path": "",
                    "source_url": bhavcopy_url(day)[0],
                    "error": str(exc)[:500],
                }
            )
        if number % 25 == 0 or number == len(requested):
            print(f"{number}/{len(requested)} requested sessions", flush=True)
    history = (
        pd.concat(snapshots, ignore_index=True)
        if snapshots
        else pd.DataFrame()
    )
    return history, pd.DataFrame(manifest)


def map_history_to_dhan_master(
    history: pd.DataFrame,
    master: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve historical symbols to current Dhan equity security IDs."""
    equities = master[
        master["SEM_EXM_EXCH_ID"].astype(str).eq("NSE")
        & master["SEM_INSTRUMENT_NAME"].astype(str).eq("EQUITY")
        & master["SEM_SERIES"].astype(str).eq("EQ")
    ].copy()
    equities["current_symbol"] = equities["SEM_TRADING_SYMBOL"].astype(str).str.upper()
    equities["security_id"] = pd.to_numeric(
        equities["SEM_SMST_SECURITY_ID"], errors="coerce"
    )
    lookup = (
        equities.dropna(subset=["security_id"])
        .sort_values("security_id")
        .drop_duplicates("current_symbol")
        .set_index("current_symbol")["security_id"]
        .astype(int)
        .to_dict()
    )
    rows = []
    for symbol in sorted(history["symbol"].astype(str).str.upper().unique()):
        current = symbol if symbol in lookup else CURRENT_SYMBOL_ALIASES.get(symbol)
        security_id = (
            lookup.get(current)
            if current
            else RETIRED_SECURITY_IDS.get(symbol)
        )
        rows.append(
            {
                "historical_symbol": symbol,
                "current_symbol": current,
                "security_id": security_id,
                "resolution": (
                    "direct"
                    if current == symbol and security_id is not None
                    else "rename_alias"
                    if security_id is not None
                    and symbol not in RETIRED_SECURITY_IDS
                    else "retired_security_id"
                    if security_id is not None
                    else "unresolved"
                ),
            }
        )
    return pd.DataFrame(rows)


def contract_metadata_at(
    history: pd.DataFrame,
    *,
    symbol: str,
    event_date: date | pd.Timestamp,
    min_dte: int = 7,
    max_dte: int = 35,
) -> dict | None:
    """Point-in-time metadata and Dhan's one-based rolling-option expiry code."""
    day = pd.Timestamp(event_date).normalize()
    rows = history[
        history["symbol"].astype(str).eq(str(symbol))
        & pd.to_datetime(history["date"]).le(day)
    ].sort_values("date")
    if rows.empty:
        return None
    current = rows.iloc[-1]
    listed = []
    for column in ("nearest_expiry", "next_expiry", "far_expiry"):
        value = pd.to_datetime(current.get(column), errors="coerce")
        if not pd.isna(value):
            listed.append(pd.Timestamp(value).normalize())
    active = sorted({expiry for expiry in listed if expiry >= day})
    chosen = next(
        (
            (code, expiry, (expiry - day).days)
            for code, expiry in enumerate(active[:3], start=1)
            if min_dte <= (expiry - day).days <= max_dte
        ),
        None,
    )
    if chosen is None:
        return None
    expiry_code, chosen_expiry, dte = chosen
    return {
        "snapshot_date": pd.Timestamp(current["date"]).normalize(),
        "front_expiry": active[0],
        "expiry": chosen_expiry,
        "expiry_code": expiry_code,
        "dte": dte,
        "lot_size": int(current["lot_size"]),
        "lot_source": str(current["lot_source"]),
        "strike_interval": float(current["strike_interval"]),
    }
