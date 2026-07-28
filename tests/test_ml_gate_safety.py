"""Fail-closed deployment gates for weak or unavailable ML artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kronos_dhan.ml_gate as gate_mod


CFG = {
    "ml": {
        "enabled": True,
        "fail_closed": True,
        "min_train_events": 150,
        "min_oof_auc": 0.52,
        "min_oof_avg_net_r": 0.0,
        "min_oof_gated_trades": 30,
    }
}


def test_missing_artifact_rejects_instead_of_bypassing():
    original = gate_mod.load_latest
    gate_mod.load_latest = lambda: None
    try:
        gate = gate_mod.MLGate(CFG)
        result = gate.evaluate(None)
        assert gate.enabled
        assert not gate.ready
        assert not result.accept
        assert result.size_factor == 0.0
    finally:
        gate_mod.load_latest = original


def test_negative_artifact_cannot_deploy():
    class FakeMeta:
        metrics = {
            "n_events": 500,
            "auc_oof": 0.47,
            "gated_avg_net_r": -0.10,
            "gated_n": 200,
        }

    original = gate_mod.load_latest
    gate_mod.load_latest = lambda: (FakeMeta(), None, {})
    try:
        gate = gate_mod.MLGate(CFG)
        assert not gate.ready
        assert "AUC" in gate.block_reason
        assert not gate.evaluate(None).accept
    finally:
        gate_mod.load_latest = original


if __name__ == "__main__":
    test_missing_artifact_rejects_instead_of_bypassing()
    test_negative_artifact_cannot_deploy()
    print("ML-gate safety tests passed.")
