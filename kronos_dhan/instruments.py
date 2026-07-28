"""Resolve NSE trading symbols to Dhan securityIds via the scrip master CSV."""

from __future__ import annotations

import time

import pandas as pd
import requests

from .config import CACHE_DIR

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
CACHE_FILE = CACHE_DIR / "api-scrip-master.csv"
CACHE_MAX_AGE_SEC = 24 * 3600  # refresh daily


def _load_scrip_master() -> pd.DataFrame:
    fresh = CACHE_FILE.exists() and (time.time() - CACHE_FILE.stat().st_mtime) < CACHE_MAX_AGE_SEC
    if not fresh:
        print("Downloading Dhan scrip master (once a day)...")
        resp = requests.get(SCRIP_MASTER_URL, timeout=120)
        resp.raise_for_status()
        CACHE_FILE.write_bytes(resp.content)
    return pd.read_csv(CACHE_FILE, low_memory=False)


def resolve_symbols(symbols: list[str]) -> dict[str, str]:
    """Map NSE equity trading symbols -> Dhan securityId (as string)."""
    df = _load_scrip_master()
    cols = {c.upper(): c for c in df.columns}

    exch_col = cols.get("SEM_EXM_EXCH_ID")
    sym_col = cols.get("SEM_TRADING_SYMBOL")
    id_col = cols.get("SEM_SMST_SECURITY_ID")
    instr_col = cols.get("SEM_INSTRUMENT_NAME")
    series_col = cols.get("SEM_SERIES")
    if not all([exch_col, sym_col, id_col]):
        raise RuntimeError(f"Unexpected scrip master columns: {list(df.columns)[:20]}")

    nse = df[df[exch_col].astype(str).str.upper() == "NSE"]
    if instr_col:
        nse = nse[nse[instr_col].astype(str).str.upper() == "EQUITY"]

    out: dict[str, str] = {}
    for sym in symbols:
        rows = nse[nse[sym_col].astype(str).str.upper() == sym.upper()]
        if series_col is not None and len(rows) > 1:
            eq_rows = rows[rows[series_col].astype(str).str.upper() == "EQ"]
            if len(eq_rows):
                rows = eq_rows
        if not len(rows):
            raise RuntimeError(f"Symbol not found in Dhan scrip master (NSE EQUITY): {sym}")
        sec_id = rows.iloc[0][id_col]
        out[sym.upper()] = str(int(sec_id))
    return out
