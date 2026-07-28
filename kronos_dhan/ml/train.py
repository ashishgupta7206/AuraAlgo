"""Training orchestrator: events dataset -> regime model + meta-model + report."""

from __future__ import annotations

import pandas as pd

from ..config import CACHE_DIR
from ..data import fetch_timeframe
from .artifacts import save_artifact
from .meta_model import MetaModel
from .regimes import REGIME_NAMES, RegimeModel
from .reports import build_report

EVENTS_FILE = CACHE_DIR / "events_v2.parquet"


def load_events() -> pd.DataFrame:
    if EVENTS_FILE.exists():
        return pd.read_parquet(EVENTS_FILE)
    csv = EVENTS_FILE.with_suffix(".csv")
    if csv.exists():
        return pd.read_csv(csv, parse_dates=["time", "exit_time"])
    raise SystemExit("No events dataset. Run `python main.py backtest` first.")


def train(cfg: dict, client=None, sec_ids: dict[str, str] | None = None) -> None:
    ml_cfg = cfg["ml"]
    events = load_events()
    n_min = int(ml_cfg.get("min_train_events", 150))
    print(f"events: {len(events)} (need >= {n_min})")
    if len(events) < n_min:
        raise SystemExit(
            f"Only {len(events)} events — not enough to train honestly. "
            "Backtest more symbols and/or more days_back."
        )

    # ---- regime model on daily data of the backtested symbols ----------
    regime_model = None
    if client is not None and sec_ids:
        daily_frames = []
        for sym, sid in sec_ids.items():
            try:
                daily_frames.append(
                    fetch_timeframe(client, sid, "1d", cfg["exchange_segment"], cfg["instrument"])
                )
            except Exception as e:
                print(f"  regime data fetch failed for {sym}: {e}")
        if daily_frames:
            try:
                regime_model = RegimeModel(int(ml_cfg.get("regimes", 3))).fit(daily_frames)
                print("regime model fitted.")
            except ValueError as e:
                print(f"regime model skipped: {e}")

    # regime features for each historical event, from that symbol's daily bars
    if regime_model is not None and client is not None and sec_ids:
        cache: dict[str, pd.DataFrame] = {}
        for sym, sid in sec_ids.items():
            try:
                cache[sym] = fetch_timeframe(
                    client, sid, "1d", cfg["exchange_segment"], cfg["instrument"]
                )
            except Exception:
                pass
        reg_rows = []
        for _, row in events.iterrows():
            daily = cache.get(row["symbol"])
            if daily is None:
                reg_rows.append({})
                continue
            cut = daily[daily.index.normalize() < pd.Timestamp(row["time"]).normalize()]
            reg_rows.append(regime_model.feature_dict(cut))
        reg_df = pd.DataFrame(reg_rows, index=events.index)
        for col in reg_df.columns:
            events[f"feat_{col}"] = reg_df[col]
        events["regime_name"] = events["feat_regime_id"].map(
            lambda r: REGIME_NAMES[int(r)] if pd.notna(r) else "unknown"
        )
    else:
        events["regime_name"] = "unknown"

    # ---- meta-model -----------------------------------------------------
    feat_cols = [c for c in events.columns if c.startswith("feat_")]
    X = events[feat_cols].rename(columns=lambda c: c[len("feat_"):])
    meta = MetaModel(backend=ml_cfg.get("backend", "auto"))
    metrics = meta.fit(
        X,
        events["label"].astype(int),
        pd.to_datetime(events["time"]),
        pd.to_datetime(events["exit_time"]),
        events["net_r"].astype(float),
        n_splits=int(ml_cfg.get("cv_splits", 5)),
        embargo_days=float(ml_cfg.get("embargo_days", 1.0)),
        min_accept_frac=float(ml_cfg.get("threshold_min_accept", 0.25)),
    )
    print("\n--- CV metrics ---")
    for k in ("n_events", "n_folds", "auc_oof", "brier_oof", "base_win_rate",
              "base_avg_net_r", "threshold", "gated_n", "gated_win_rate",
              "gated_avg_net_r", "importance_stability"):
        print(f"  {k}: {metrics.get(k)}")

    # ---- report + artifact ---------------------------------------------
    oof = meta._oof.copy()  # events were re-sorted by time inside fit
    ev_sorted = events.sort_values("time").reset_index(drop=True)
    ev_sorted["oof_p"] = oof.sort_values("time").reset_index(drop=True)["oof_p"]
    report_md = build_report(
        ev_sorted[["symbol", "time", "oof_p", "label", "net_r", "gross_r",
                   "regime_name", "exit_reason"]],
        {**metrics, "backend": meta.backend},
        meta.threshold,
    )
    from .drift import DriftMonitor

    art_dir = save_artifact(meta, regime_model, report_md,
                            {"backend": meta.backend,
                             "symbols": sorted(events["symbol"].unique().tolist()),
                             "backtest_schema_version": int(
                                 events.get(
                                     "backtest_schema_version",
                                     pd.Series([0]),
                                 ).min()
                             ),
                             "trained_at": pd.Timestamp.now().isoformat()},
                            drift_monitor=DriftMonitor().fit(X))
    print(f"\nartifact saved -> {art_dir}")
    print(f"report -> {art_dir / 'report.md'}")
