"""Configuration loading: config.yaml + .env credentials."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_cache"


def load_config(path: str | None = None) -> dict:
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["dhan_client_id"] = os.getenv("DHAN_CLIENT_ID", "").strip()
    cfg["dhan_access_token"] = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    cfg["live_confirm"] = os.getenv("DHAN_LIVE_CONFIRM", "NO").strip().upper() == "YES"

    if not cfg["dhan_client_id"] or not cfg["dhan_access_token"]:
        raise SystemExit(
            "Dhan credentials missing. Copy .env.example to .env and fill in "
            "DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN (dhan.co -> My Profile -> DhanHQ Trading APIs)."
        )

    CACHE_DIR.mkdir(exist_ok=True)
    return cfg
