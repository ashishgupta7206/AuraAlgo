"""Versioned model artifacts: ml_artifacts/<timestamp>/ + LATEST pointer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..config import ROOT
from .meta_model import MetaModel

ARTIFACT_ROOT = ROOT / "ml_artifacts"
LATEST_FILE = ARTIFACT_ROOT / "LATEST"


def save_artifact(meta_model: MetaModel, regime_model, report_md: str, extra: dict,
                  drift_monitor=None) -> Path:
    import joblib

    ARTIFACT_ROOT.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ARTIFACT_ROOT / stamp
    out.mkdir()
    meta_model.save(out / "model.joblib")
    if regime_model is not None:
        joblib.dump(regime_model, out / "regime.joblib")
    if drift_monitor is not None:
        joblib.dump(drift_monitor, out / "drift.joblib")
    (out / "metrics.json").write_text(
        json.dumps({**meta_model.metrics, **extra}, indent=2, default=str), encoding="utf-8"
    )
    (out / "report.md").write_text(report_md, encoding="utf-8")
    LATEST_FILE.write_text(stamp, encoding="utf-8")
    return out


def load_latest() -> tuple[MetaModel, object | None, dict] | None:
    import joblib

    if not LATEST_FILE.exists():
        return None
    stamp = LATEST_FILE.read_text(encoding="utf-8").strip()
    art = ARTIFACT_ROOT / stamp
    if not (art / "model.joblib").exists():
        return None
    meta = MetaModel.load(art / "model.joblib")
    regime = joblib.load(art / "regime.joblib") if (art / "regime.joblib").exists() else None
    metrics = {}
    if (art / "metrics.json").exists():
        metrics = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
    return meta, regime, metrics


def load_latest_file(name: str):
    """Load an auxiliary joblib file (e.g. drift.joblib) from the latest artifact."""
    import joblib

    if not LATEST_FILE.exists():
        return None
    path = ARTIFACT_ROOT / LATEST_FILE.read_text(encoding="utf-8").strip() / name
    return joblib.load(path) if path.exists() else None
