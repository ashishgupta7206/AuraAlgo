"""Offline checks for nested-walk-forward research artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.options_nested_walkforward import _strict_json


def test_manifest_sanitizer_emits_strict_json() -> None:
    payload = {
        "nan": float("nan"),
        "positive_infinity": float("inf"),
        "nested": [1.0, float("-inf")],
    }
    encoded = json.dumps(_strict_json(payload), allow_nan=False)
    assert json.loads(encoded) == {
        "nan": None,
        "positive_infinity": None,
        "nested": [1.0, None],
    }


if __name__ == "__main__":
    test_manifest_sanitizer_emits_strict_json()
    print("Options nested-walk-forward tests passed.")
