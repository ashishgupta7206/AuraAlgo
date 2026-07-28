"""Pre-registered paper-derived momentum strategy on the NSE F&O universe.

The strategy definition is deliberately fixed before results:

* 12-minus-1-month cross-sectional momentum score;
* positive own 12-month return as time-series confirmation;
* top 20% entry / top 30% retention buffer;
* 21-session rebalance;
* inverse 63-session volatility weights capped at 10% per name;
* no equity exposure when NIFTY's own 12-month return is negative;
* exposure capped at one and scaled to a 15% NIFTY trailing-volatility target.

Signals observed at close t first earn return t+1. Results are reported at
15 bps one-way cost and a 1.5x stressed 22.5 bps cost. There is no parameter
search and this module has no broker/order route.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.fno_universe_strategy_study import (
    AS_OF,
    CACHE,
    END,
    ONE_WAY_COST,
    START,
    STRESS_MULTIPLIER,
    TRADING_DAYS,
    _cache_path,
    _split_masks,
    active_equal_weights,
    benchmark_relative_metrics,
    current_fno_underlyings,
    performance_metrics,
    portfolio_returns,
)

OUT = ROOT / "data_cache" / "paper_momentum_strategy"
STRATEGY_ID = "paper_momentum_12_1_buffered_invvol_v1"
REBALANCE_EVERY = 21
ENTRY_FRACTION = 0.20
RETENTION_FRACTION = 0.30
VOL_LOOKBACK = 63
MOMENTUM_LOOKBACK = 252
SKIP_RECENT = 21
MAX_NAME_WEIGHT = 0.10
TARGET_VOL = 0.15


def _capped_proportional_weights(
    values: pd.Series,
    *,
    cap: float,
) -> pd.Series:
    """Normalize positive values with a hard cap, redistributing excess."""
    positive = pd.Series(values, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    positive = positive[positive > 0]
    result = pd.Series(0.0, index=values.index, dtype=float)
    if positive.empty or len(positive) * float(cap) < 1.0 - 1e-12:
        return result
    remaining = list(positive.index)
    remaining_mass = 1.0
    while remaining:
        raw = positive.loc[remaining]
        proposed = raw / raw.sum() * remaining_mass
        over = proposed[proposed > float(cap) + 1e-12]
        if over.empty:
            result.loc[remaining] = proposed
            break
        result.loc[over.index] = float(cap)
        remaining_mass -= float(cap) * len(over)
        remaining = [name for name in remaining if name not in set(over.index)]
    return result


def build_paper_momentum_weights(
    stock_close: pd.DataFrame,
    nifty_close: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return causal target weights and an auditable decision-state table."""
    stock_returns = stock_close.pct_change(fill_method=None)
    annualized_vol = stock_returns.rolling(
        VOL_LOOKBACK,
        min_periods=VOL_LOOKBACK,
    ).std() * math.sqrt(TRADING_DAYS)
    cross_sectional_score = (
        stock_close.shift(SKIP_RECENT)
        .div(stock_close.shift(MOMENTUM_LOOKBACK))
        .sub(1.0)
    )
    own_twelve_month = stock_close.div(
        stock_close.shift(MOMENTUM_LOOKBACK)
    ).sub(1.0)
    time_series_positive = own_twelve_month.gt(0.0)

    nifty_return_12m = nifty_close.div(
        nifty_close.shift(MOMENTUM_LOOKBACK)
    ).sub(1.0)
    nifty_vol = nifty_close.pct_change(fill_method=None).rolling(
        VOL_LOOKBACK,
        min_periods=VOL_LOOKBACK,
    ).std() * math.sqrt(TRADING_DAYS)

    weights = pd.DataFrame(
        np.nan,
        index=stock_close.index,
        columns=stock_close.columns,
        dtype=float,
    )
    decision_rows: list[dict] = []
    incumbents: set[str] = set()
    first = max(MOMENTUM_LOOKBACK, REBALANCE_EVERY - 1)
    for position in range(first, len(stock_close), REBALANCE_EVERY):
        date = stock_close.index[position]
        score = cross_sectional_score.loc[date]
        eligible = (
            time_series_positive.loc[date]
            & annualized_vol.loc[date].gt(0.0)
            & stock_close.loc[date].notna()
        )
        ranked = score.where(eligible).dropna().sort_values(ascending=False)
        risk_on = bool(nifty_return_12m.loc[date] > 0.0)
        row = pd.Series(0.0, index=stock_close.columns, dtype=float)
        entrants: set[str] = set()
        retained: set[str] = set()
        if risk_on and len(ranked) >= 10:
            entry_count = max(1, int(math.floor(len(ranked) * ENTRY_FRACTION)))
            retention_count = max(
                entry_count,
                int(math.floor(len(ranked) * RETENTION_FRACTION)),
            )
            entry_names = set(ranked.index[:entry_count])
            retention_names = set(ranked.index[:retention_count])
            retained = incumbents & retention_names
            entrants = entry_names - retained
            selected = retained | entry_names
            inverse_vol = 1.0 / annualized_vol.loc[date, list(selected)]
            row = _capped_proportional_weights(
                inverse_vol.reindex(stock_close.columns),
                cap=MAX_NAME_WEIGHT,
            )
            exposure_scale = min(
                1.0,
                TARGET_VOL / float(nifty_vol.loc[date]),
            ) if float(nifty_vol.loc[date]) > 0 else 0.0
            row *= exposure_scale
            incumbents = set(row[row > 0].index)
        else:
            incumbents = set()
            exposure_scale = 0.0
        weights.loc[date] = row
        decision_rows.append(
            {
                "date": date,
                "risk_on": risk_on,
                "eligible_count": int(len(ranked)),
                "selected_count": int((row > 0).sum()),
                "retained_count": int(len(retained)),
                "entrant_count": int(len(entrants)),
                "gross_exposure": float(row.abs().sum()),
                "nifty_return_12m": float(nifty_return_12m.loc[date])
                if pd.notna(nifty_return_12m.loc[date])
                else None,
                "nifty_vol_63d": float(nifty_vol.loc[date])
                if pd.notna(nifty_vol.loc[date])
                else None,
                "exposure_scale": float(exposure_scale),
            }
        )
    return weights.ffill().fillna(0.0), pd.DataFrame(decision_rows)


def _load_cached_close() -> tuple[pd.DataFrame, pd.Series, dict]:
    instruments = current_fno_underlyings(as_of=AS_OF)
    stock_series: dict[str, pd.Series] = {}
    nifty: pd.Series | None = None
    metadata: dict[str, dict] = {}
    for instrument in instruments:
        path = _cache_path(instrument)
        if not path.exists():
            raise RuntimeError(f"required cached history missing: {path}")
        frame = pd.read_parquet(path)
        frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
        close = pd.to_numeric(frame["close"], errors="coerce")
        close = close[~close.index.duplicated(keep="last")].sort_index()
        close = close.loc[(close.index >= START) & (close.index <= END)]
        metadata[instrument.symbol] = {
            "security_id": instrument.security_id,
            "kind": instrument.kind,
            "sessions": int(close.notna().sum()),
        }
        if instrument.kind == "stock":
            stock_series[instrument.symbol] = close
        elif instrument.symbol == "NIFTY":
            nifty = close
    if nifty is None or len(stock_series) != 210:
        raise RuntimeError(
            f"expected 210 stocks and NIFTY; got {len(stock_series)} and "
            f"NIFTY={nifty is not None}"
        )
    calendar = pd.DatetimeIndex(
        sorted(set(nifty.index).union(*(set(series.index) for series in stock_series.values())))
    )
    stock_close = pd.DataFrame(
        {symbol: series.reindex(calendar) for symbol, series in stock_series.items()},
        index=calendar,
    )
    return stock_close, nifty.reindex(calendar), metadata


def run() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    stock_close, nifty_close, metadata = _load_cached_close()
    weights, decisions = build_paper_momentum_weights(stock_close, nifty_close)
    benchmark_weights = active_equal_weights(
        stock_close.notna() & stock_close.shift(1).notna()
    )
    cases: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cost_case, cost in {
        "base": ONE_WAY_COST,
        "stress15": ONE_WAY_COST * STRESS_MULTIPLIER,
    }.items():
        cases[cost_case] = (
            portfolio_returns(stock_close, weights, one_way_cost=cost),
            portfolio_returns(stock_close, benchmark_weights, one_way_cost=cost),
        )

    metric_rows: list[dict] = []
    for cost_case, (strategy, benchmark) in cases.items():
        for split, mask in _split_masks(strategy.index).items():
            absolute = performance_metrics(
                strategy.loc[mask, "net_return"],
                strategy.loc[mask, "turnover"],
                strategy.loc[mask, "gross_exposure"],
            )
            relative = benchmark_relative_metrics(
                strategy.loc[mask, "net_return"],
                benchmark.loc[mask, "net_return"],
            )
            metric_rows.append(
                {
                    "strategy": STRATEGY_ID,
                    "benchmark": "stocks_equal_weight",
                    "split": split,
                    "cost_case": cost_case,
                    **absolute,
                    **relative,
                }
            )
    metrics = pd.DataFrame(metric_rows)
    stress = metrics[
        (metrics["cost_case"] == "stress15")
        & (metrics["split"].isin(["validation", "test_2026", "validation_plus_test"]))
    ].set_index("split")
    validation = stress.loc["validation"]
    test = stress.loc["test_2026"]
    combined = stress.loc["validation_plus_test"]
    checks = {
        "validation_excess_positive": bool(validation["annual_excess_mean"] > 0),
        "test_2026_excess_positive": bool(test["annual_excess_mean"] > 0),
        "combined_excess_hac_t_at_least_2": bool(
            combined["excess_hac_t_stat"] >= 2.0
        ),
        "combined_excess_bootstrap_lcb_positive": bool(
            combined["excess_weekly_block_lcb95_annual_mean"] > 0
        ),
        "positive_excess_halfyears_at_least_70pct": bool(
            combined["positive_excess_halfyear_fraction"] >= 0.70
        ),
        "combined_profit_factor_at_least_1_10": bool(
            combined["profit_factor_daily"] >= 1.10
        ),
        "max_drawdown_no_worse_than_30pct": bool(
            combined["max_drawdown"] >= -0.30
        ),
    }
    manifest = {
        "strategy_id": STRATEGY_ID,
        "generated_at": pd.Timestamp.now().isoformat(),
        "data_start": START.date().isoformat(),
        "data_end": END.date().isoformat(),
        "as_of_survivor_universe": AS_OF.date().isoformat(),
        "stocks": len(metadata) - 2,
        "parameters_frozen_before_results": {
            "momentum_lookback_sessions": MOMENTUM_LOOKBACK,
            "skip_recent_sessions": SKIP_RECENT,
            "rebalance_sessions": REBALANCE_EVERY,
            "entry_fraction": ENTRY_FRACTION,
            "retention_fraction": RETENTION_FRACTION,
            "volatility_lookback_sessions": VOL_LOOKBACK,
            "max_name_weight": MAX_NAME_WEIGHT,
            "target_nifty_volatility": TARGET_VOL,
            "max_leverage": 1.0,
            "base_one_way_cost": ONE_WAY_COST,
            "stress_one_way_cost": ONE_WAY_COST * STRESS_MULTIPLIER,
        },
        "promotion_checks": checks,
        "passes_historical_screen": all(checks.values()),
        "verdict": "NOMINATE_ONLY" if all(checks.values()) else "REJECT",
        "limitations": [
            "current 2026 F&O membership is projected backward, causing survivorship bias",
            "daily close-to-close underlying returns are not futures or option returns",
            "the 2026 period is not a pristine unseen lockbox after this run",
            "no parameter search was performed",
        ],
    }
    daily = pd.DataFrame(
        {
            "strategy_net_return": cases["base"][0]["net_return"],
            "strategy_stress_net_return": cases["stress15"][0]["net_return"],
            "benchmark_net_return": cases["base"][1]["net_return"],
            "benchmark_stress_net_return": cases["stress15"][1]["net_return"],
            "turnover": cases["base"][0]["turnover"],
            "gross_exposure": cases["base"][0]["gross_exposure"],
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    daily.to_parquet(OUT / "daily_returns.parquet")
    decisions.to_csv(OUT / "rebalance_decisions.csv", index=False)
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return metrics, decisions, manifest


def main() -> None:
    metrics, decisions, manifest = run()
    display = metrics[
        (metrics["cost_case"] == "stress15")
        & (metrics["split"].isin(["validation", "test_2026", "validation_plus_test"]))
    ]
    print(
        display[
            [
                "split",
                "sessions",
                "cagr",
                "sharpe_zero_rf",
                "max_drawdown",
                "annual_excess_mean",
                "information_ratio",
                "excess_hac_t_stat",
                "excess_weekly_block_lcb95_annual_mean",
                "positive_excess_halfyear_fraction",
                "average_gross_exposure",
                "annual_turnover",
            ]
        ].to_string(index=False)
    )
    print(f"\nrebalances={len(decisions)} verdict={manifest['verdict']}")
    print(json.dumps(manifest["promotion_checks"], indent=2, sort_keys=True))
    print(f"artifacts -> {OUT}")


if __name__ == "__main__":
    main()
