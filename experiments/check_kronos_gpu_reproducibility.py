"""Empirically verify exact repeated GPU Kronos feature outputs.

PyTorch 2.0 cannot formally certify two CUDA kernels used by Kronos sampling.
Before a long GPU experiment, this audit runs the same seeded batch twice in
one process and requires bit-identical feature rows after excluding wall-clock
timing diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.build_mover_kronos_features import (
    EPISODES,
    MINUTE_ROOT,
    build_feature_batch,
    experiment_specification,
)
from kronos_dhan.config import CACHE_DIR, load_config
from kronos_dhan.kronos_model import KronosForecaster
from kronos_dhan.minute_csv import (
    read_security_csv,
    resample_one_to_five,
    write_json_atomic,
)
from kronos_dhan.mover_kronos import MODEL_CONTEXT_BARS


OUT = (
    CACHE_DIR
    / "option_mover"
    / "kronos_first"
    / "features"
    / "gpu_reproducibility_audit.json"
)
TIMING_COLUMNS = {"inference_seconds_1m", "inference_seconds_5m"}


def _frame_sha256(frame: pd.DataFrame) -> str:
    comparable = frame.drop(
        columns=sorted(TIMING_COLUMNS.intersection(frame.columns))
    ).copy()
    comparable = comparable.reindex(sorted(comparable.columns), axis=1)
    return hashlib.sha256(
        pd.util.hash_pandas_object(
            comparable,
            index=True,
            categorize=True,
        ).to_numpy().tobytes()
    ).hexdigest()


def run(*, paths: int = 16, batch_size: int = 8) -> dict:
    episodes = pd.read_parquet(EPISODES).sort_values(
        ["security_id", "decision_time", "episode_id"], kind="stable"
    )
    first_security = int(episodes["security_id"].iloc[0])
    records = episodes.loc[
        episodes["security_id"].eq(first_security)
    ].head(int(batch_size))
    one = read_security_csv(MINUTE_ROOT, first_security)
    five = resample_one_to_five(one)

    cfg = dict(load_config()["kronos"])
    cfg.update(
        {
            "model": "NeoQuasar/Kronos-mini",
            "model_revision": (
                "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
            ),
            "tokenizer_revision": (
                "0e0117387f39004a9016484a186a908917e22426"
            ),
            "context": MODEL_CONTEXT_BARS,
            "max_context": MODEL_CONTEXT_BARS,
            "random_seed": 20260728,
            "deterministic_warn_only": False,
        }
    )
    forecaster = KronosForecaster(cfg)
    forecaster._load()
    _, fingerprint = experiment_specification(
        name="gpu_reproducibility_audit",
        forecaster=forecaster,
        horizons_1m=(5, 15),
        horizons_5m=(3, 12),
        path_count=int(paths),
        batch_size=int(batch_size),
        seed=20260728,
    )
    kwargs = {
        "forecaster": forecaster,
        "experiment_fingerprint": fingerprint,
        "security_id": first_security,
        "batch_number": 0,
        "global_seed": 20260728,
        "path_count": int(paths),
        "horizons_1m": (5, 15),
        "horizons_5m": (3, 12),
    }
    first, first_seeds = build_feature_batch(
        records,
        one,
        five,
        **kwargs,
    )
    second, second_seeds = build_feature_batch(
        records,
        one,
        five,
        **kwargs,
    )
    first_hash = _frame_sha256(first)
    second_hash = _frame_sha256(second)
    exact = first_hash == second_hash and first_seeds == second_seeds
    summary = {
        "status": "pass" if exact else "fail",
        "exact_feature_match_excluding_timing": exact,
        "first_sha256": first_hash,
        "second_sha256": second_hash,
        "batch_seeds_match": first_seeds == second_seeds,
        "rows": len(records),
        "paths": int(paths),
        "batch_size": int(batch_size),
        "complete_first": int(first["feature_status"].eq("complete").sum()),
        "complete_second": int(second["feature_status"].eq("complete").sum()),
        "experiment_fingerprint": fingerprint,
        "kronos": forecaster.reproducibility_provenance(),
        "live_or_order_endpoints_used": False,
    }
    write_json_atomic(OUT, summary)
    print(json.dumps(summary, indent=2, default=str))
    if not exact:
        raise RuntimeError("seeded GPU Kronos outputs are not exactly repeatable")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    run(paths=args.paths, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
