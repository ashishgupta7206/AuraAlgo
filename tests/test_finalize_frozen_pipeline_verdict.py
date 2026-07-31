from __future__ import annotations

import json

import experiments.finalize_frozen_pipeline_verdict as module


def test_completed_verdict_requires_no_order_safety(tmp_path, monkeypatch) -> None:
    verdict = tmp_path / "verdict.json"
    monkeypatch.setattr(module, "FINAL_VERDICT", verdict)
    payload = {
        "status": "complete",
        "historical_backtest_complete": True,
        "promotion_verdict": "REJECT",
        "live_trading_authorized": False,
        "order_endpoints_authorized": False,
    }
    verdict.write_text(json.dumps(payload), encoding="utf-8")
    assert module.completed_verdict() == payload
    payload["order_endpoints_authorized"] = True
    verdict.write_text(json.dumps(payload), encoding="utf-8")
    assert module.completed_verdict() is None
