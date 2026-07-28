"""Historical strategy screen for current NSE F&O stocks and liquid indices.

This is deliberately an underlying-price study, not an options-P&L backtest.
It derives the current F&O universe from Dhan's instrument master, caches only
historical daily candles, and compares fixed, causal challenger rules:

* equal-weight current-universe benchmark;
* long-only 50/200-day trend;
* 55-day breakout with a 20-day exit;
* six-month-minus-one-week cross-sectional momentum, rebalanced every 20 bars;
* five-day cross-sectional mean reversion above the 200-day trend, rebalanced
  every five bars;
* the same fixed time-series rules on NIFTY and BANKNIFTY.

Signals observed at close t first earn close-to-close return t+1. Turnover is
charged at 15 bps per one-way notional (30 bps for a full round trip), then
stressed at 1.5x. The current 2026 F&O membership creates survivorship bias, so
this screen can nominate a challenger for stricter testing but cannot promote
it to paper/live trading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kronos_dhan.config import load_config
from kronos_dhan.dhan_client import DhanClient

MASTER = ROOT / "data_cache" / "api-scrip-master.csv"
CACHE = ROOT / "data_cache" / "fno_universe_daily"
OUT = ROOT / "data_cache" / "fno_strategy_study"
AS_OF = pd.Timestamp("2026-07-28")
START = pd.Timestamp("2021-07-01")
END = pd.Timestamp("2026-07-27")
ONE_WAY_COST = 0.0015
STRESS_MULTIPLIER = 1.5
TRADING_DAYS = 252


@dataclass(frozen=True)
class Instrument:
    symbol: str
    security_id: str
    segment: str
    instrument: str
    kind: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def current_fno_underlyings(
    master_path: Path = MASTER,
    *,
    as_of: pd.Timestamp = AS_OF,
) -> list[Instrument]:
    """Derive current stock/index underlyings without splitting hyphenated names."""
    columns = [
        "SEM_EXM_EXCH_ID",
        "SEM_SMST_SECURITY_ID",
        "SEM_INSTRUMENT_NAME",
        "SEM_TRADING_SYMBOL",
        "SEM_EXPIRY_DATE",
        "SEM_SERIES",
    ]
    frame = pd.read_csv(master_path, usecols=columns, low_memory=False)
    nse = frame[frame["SEM_EXM_EXCH_ID"].astype(str).eq("NSE")].copy()
    futures = nse[nse["SEM_INSTRUMENT_NAME"].astype(str).eq("FUTSTK")].copy()
    futures["expiry"] = pd.to_datetime(futures["SEM_EXPIRY_DATE"], errors="coerce")
    futures = futures[
        futures["expiry"].between(as_of, as_of + pd.Timedelta(days=100))
    ]
    futures["underlying"] = futures["SEM_TRADING_SYMBOL"].astype(str).str.replace(
        r"-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}-FUT$",
        "",
        regex=True,
    )

    equities = nse[
        nse["SEM_INSTRUMENT_NAME"].astype(str).eq("EQUITY")
        & nse["SEM_SERIES"].astype(str).eq("EQ")
    ].copy()
    equities["symbol"] = equities["SEM_TRADING_SYMBOL"].astype(str).str.upper()
    equity_by_symbol = (
        equities.sort_values("SEM_SMST_SECURITY_ID")
        .drop_duplicates("symbol")
        .set_index("symbol")
    )
    stock_symbols = sorted(futures["underlying"].dropna().astype(str).unique())
    missing = sorted(set(stock_symbols) - set(equity_by_symbol.index))
    if missing:
        raise RuntimeError(f"F&O underlyings missing EQ securities: {missing}")

    instruments = [
        Instrument(
            symbol=symbol,
            security_id=str(int(equity_by_symbol.loc[symbol, "SEM_SMST_SECURITY_ID"])),
            segment="NSE_EQ",
            instrument="EQUITY",
            kind="stock",
        )
        for symbol in stock_symbols
    ]
    indices = nse[
        nse["SEM_INSTRUMENT_NAME"].astype(str).eq("INDEX")
        & nse["SEM_TRADING_SYMBOL"].astype(str).isin(["NIFTY", "BANKNIFTY"])
    ]
    for symbol in ("NIFTY", "BANKNIFTY"):
        rows = indices[indices["SEM_TRADING_SYMBOL"].astype(str).eq(symbol)]
        if len(rows) != 1:
            raise RuntimeError(f"expected one index row for {symbol}, found {len(rows)}")
        instruments.append(
            Instrument(
                symbol=symbol,
                security_id=str(int(rows.iloc[0]["SEM_SMST_SECURITY_ID"])),
                segment="IDX_I",
                instrument="INDEX",
                kind="index",
            )
        )
    return instruments


def _cache_path(instrument: Instrument) -> Path:
    return CACHE / f"{instrument.segment}_{instrument.security_id}.parquet"


def fetch_or_load(
    client: DhanClient,
    instrument: Instrument,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: bool = False,
) -> pd.DataFrame:
    path = _cache_path(instrument)
    if path.exists() and not refresh:
        frame = pd.read_parquet(path)
    else:
        days = int((pd.Timestamp.now().normalize() - start.normalize()).days + 10)
        frame = client.daily_history(
            instrument.security_id,
            days,
            instrument.segment,
            instrument.instrument,
        )
        if frame.empty:
            raise RuntimeError("historical endpoint returned no daily candles")
        CACHE.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.loc[(frame.index >= start) & (frame.index <= end)]
    required = ["open", "high", "low", "close", "volume"]
    if any(column not in frame for column in required):
        raise RuntimeError("daily history is missing OHLCV fields")
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame[
        (frame["open"] > 0)
        & (frame["high"] > 0)
        & (frame["low"] > 0)
        & (frame["close"] > 0)
    ]
    if not frame.index.is_monotonic_increasing:
        raise RuntimeError("daily history is not increasing")
    return frame


def active_equal_weights(mask: pd.DataFrame) -> pd.DataFrame:
    numeric = mask.fillna(False).astype(float)
    totals = numeric.sum(axis=1).replace(0.0, np.nan)
    return numeric.div(totals, axis=0).fillna(0.0)


def rebalance_rank_weights(
    scores: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    every: int,
    fraction: float,
    largest: bool,
) -> pd.DataFrame:
    weights = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    first = max(1, int(every) - 1)
    for position in range(first, len(scores), int(every)):
        date = scores.index[position]
        values = scores.loc[date].where(eligible.loc[date]).dropna()
        if len(values) < 10:
            weights.loc[date] = 0.0
            continue
        count = max(1, int(math.floor(len(values) * float(fraction))))
        selected = values.nlargest(count) if largest else values.nsmallest(count)
        row = pd.Series(0.0, index=scores.columns)
        row.loc[selected.index] = 1.0 / len(selected)
        weights.loc[date] = row
    return weights.ffill().fillna(0.0)


def breakout_state(close: pd.DataFrame, entry_days: int = 55, exit_days: int = 20) -> pd.DataFrame:
    entry = close.gt(close.shift(1).rolling(entry_days, min_periods=entry_days).max())
    exit_ = close.lt(close.shift(1).rolling(exit_days, min_periods=exit_days).min())
    state = pd.DataFrame(False, index=close.index, columns=close.columns)
    current = pd.Series(False, index=close.columns)
    for date in close.index:
        current = (current | entry.loc[date].fillna(False)) & ~exit_.loc[date].fillna(False)
        current = current & close.loc[date].notna()
        state.loc[date] = current
    return state


def portfolio_returns(
    close: pd.DataFrame,
    signal_weights: pd.DataFrame,
    *,
    one_way_cost: float,
) -> pd.DataFrame:
    """Causal close-to-close portfolio return with turnover charged once."""
    returns = close.pct_change(fill_method=None)
    held = signal_weights.shift(1).reindex_like(close).fillna(0.0)
    held = held.where(returns.notna(), 0.0)
    gross = (held * returns.fillna(0.0)).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1)
    if len(turnover):
        turnover.iloc[0] = held.iloc[0].abs().sum()
    net = gross - turnover * float(one_way_cost)
    return pd.DataFrame(
        {
            "gross_return": gross,
            "turnover": turnover,
            "gross_exposure": held.abs().sum(axis=1),
            "net_return": net,
        }
    )


def hac_t_stat(values: pd.Series, lags: int = 20) -> float:
    x = pd.Series(values).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return float("nan")
    centered = x - x.mean()
    variance = float(centered @ centered / n)
    for lag in range(1, min(int(lags), n - 1) + 1):
        covariance = float(centered[lag:] @ centered[:-lag] / n)
        variance += 2.0 * (1.0 - lag / (lags + 1.0)) * covariance
    if variance <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(variance / n))


def weekly_block_lcb(
    returns: pd.Series,
    *,
    samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 20260728,
) -> float:
    series = pd.Series(returns).dropna()
    blocks = [
        group.to_numpy(dtype=float)
        for _, group in series.groupby(series.index.to_period("W-FRI"))
        if len(group)
    ]
    if len(blocks) < 8:
        return float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(int(samples), dtype=float)
    for index in range(int(samples)):
        chosen = rng.integers(0, len(blocks), len(blocks))
        sample = np.concatenate([blocks[position] for position in chosen])
        estimates[index] = float(sample.mean() * TRADING_DAYS)
    return float(np.quantile(estimates, 1.0 - confidence))


def _fold_return_fraction(returns: pd.Series) -> tuple[int, float]:
    series = pd.Series(returns).dropna()
    labels = series.index.year.astype(str) + "-H" + (
        (series.index.month > 6).astype(int) + 1
    ).astype(str)
    fold_returns = series.groupby(labels).apply(lambda x: (1.0 + x).prod() - 1.0)
    return int(len(fold_returns)), float((fold_returns > 0).mean())


def performance_metrics(
    returns: pd.Series,
    turnover: pd.Series,
    exposure: pd.Series | None = None,
) -> dict:
    series = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()
    aligned_turnover = pd.Series(turnover).reindex(series.index).fillna(0.0)
    aligned_exposure = (
        pd.Series(exposure).reindex(series.index).fillna(0.0)
        if exposure is not None
        else pd.Series(1.0, index=series.index)
    )
    if len(series) < 20:
        return {
            "sessions": len(series),
            "total_return": None,
            "cagr": None,
            "annual_vol": None,
            "sharpe_zero_rf": None,
            "max_drawdown": None,
            "profit_factor_daily": None,
            "hac_t_stat": None,
            "weekly_block_lcb95_annual_mean": None,
            "positive_halfyear_fraction": None,
            "halfyear_folds": 0,
            "annual_turnover": None,
            "average_gross_exposure": None,
        }
    wealth = (1.0 + series).cumprod()
    years = len(series) / TRADING_DAYS
    cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(series.std(ddof=1) * math.sqrt(TRADING_DAYS))
    drawdown = wealth / wealth.cummax() - 1.0
    gains = float(series[series > 0].sum())
    losses = float(-series[series < 0].sum())
    folds, positive_fraction = _fold_return_fraction(series)
    return {
        "sessions": int(len(series)),
        "total_return": float(wealth.iloc[-1] - 1.0),
        "cagr": cagr,
        "annual_vol": vol,
        "sharpe_zero_rf": float(series.mean() / series.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if series.std(ddof=1) > 0
        else None,
        "max_drawdown": float(drawdown.min()),
        "profit_factor_daily": gains / losses if losses > 0 else None,
        "hac_t_stat": hac_t_stat(series),
        "weekly_block_lcb95_annual_mean": weekly_block_lcb(series),
        "positive_halfyear_fraction": positive_fraction,
        "halfyear_folds": folds,
        "annual_turnover": float(aligned_turnover.mean() * TRADING_DAYS),
        "average_gross_exposure": float(aligned_exposure.mean()),
    }


def benchmark_relative_metrics(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> dict:
    paired = pd.concat(
        [
            pd.Series(strategy_returns).rename("strategy"),
            pd.Series(benchmark_returns).rename("benchmark"),
        ],
        axis=1,
    ).dropna()
    if len(paired) < 20:
        return {
            "annual_excess_mean": None,
            "information_ratio": None,
            "excess_hac_t_stat": None,
            "excess_weekly_block_lcb95_annual_mean": None,
            "relative_total_return": None,
            "positive_excess_halfyear_fraction": None,
            "excess_halfyear_folds": 0,
        }
    excess = paired["strategy"] - paired["benchmark"]
    tracking_error = float(excess.std(ddof=1) * math.sqrt(TRADING_DAYS))
    strategy_wealth = (1.0 + paired["strategy"]).cumprod()
    benchmark_wealth = (1.0 + paired["benchmark"]).cumprod()
    labels = paired.index.year.astype(str) + "-H" + (
        (paired.index.month > 6).astype(int) + 1
    ).astype(str)
    relative_folds = paired.groupby(labels).apply(
        lambda block: (
            (1.0 + block["strategy"]).prod()
            / (1.0 + block["benchmark"]).prod()
            - 1.0
        )
    )
    return {
        "annual_excess_mean": float(excess.mean() * TRADING_DAYS),
        "information_ratio": (
            float(excess.mean() * TRADING_DAYS / tracking_error)
            if tracking_error > 0
            else None
        ),
        "excess_hac_t_stat": hac_t_stat(excess),
        "excess_weekly_block_lcb95_annual_mean": weekly_block_lcb(excess),
        "relative_total_return": float(
            strategy_wealth.iloc[-1] / benchmark_wealth.iloc[-1] - 1.0
        ),
        "positive_excess_halfyear_fraction": float((relative_folds > 0).mean()),
        "excess_halfyear_folds": int(len(relative_folds)),
    }


def asset_statistics(instrument: Instrument, frame: pd.DataFrame) -> dict:
    close = frame["close"].dropna()
    returns = close.pct_change(fill_method=None).dropna()
    if len(returns) < 20:
        return {
            **asdict(instrument),
            "first_date": str(close.index.min().date()) if len(close) else None,
            "last_date": str(close.index.max().date()) if len(close) else None,
            "sessions": len(close),
        }
    metrics = performance_metrics(returns, pd.Series(0.0, index=returns.index))
    return {
        **asdict(instrument),
        "first_date": str(close.index.min().date()),
        "last_date": str(close.index.max().date()),
        **metrics,
        "up_day_fraction": float((returns > 0).mean()),
        "skew_daily": float(returns.skew()),
        "excess_kurtosis_daily": float(returns.kurt()),
        "autocorrelation_1d": float(returns.autocorr(1)),
        "worst_day": float(returns.min()),
        "best_day": float(returns.max()),
        "var_95_daily": float(returns.quantile(0.05)),
        "cvar_95_daily": float(returns[returns <= returns.quantile(0.05)].mean()),
    }


def stock_weight_signals(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    enough = close.notna() & close.shift(1).notna()
    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    trend = close.gt(sma200) & sma50.gt(sma200) & enough
    breakouts = breakout_state(close)
    momentum_score = close.shift(5).div(close.shift(126)).sub(1.0)
    momentum_eligible = enough & close.gt(sma200)
    reversal_score = close.div(close.shift(5)).sub(1.0)
    reversal_eligible = enough & close.gt(sma200)
    return {
        "stocks_equal_weight": active_equal_weights(enough),
        "stocks_trend_50_200": active_equal_weights(trend),
        "stocks_breakout_55_20": active_equal_weights(breakouts),
        "stocks_xs_momentum_6m_skip1w": rebalance_rank_weights(
            momentum_score,
            momentum_eligible,
            every=20,
            fraction=0.20,
            largest=True,
        ),
        "stocks_mean_reversion_5d_above200": rebalance_rank_weights(
            reversal_score,
            reversal_eligible,
            every=5,
            fraction=0.10,
            largest=False,
        ),
    }


def index_weight_signals(close: pd.DataFrame, symbol: str) -> dict[str, pd.DataFrame]:
    one = close[[symbol]]
    enough = one.notna() & one.shift(1).notna()
    sma50 = one.rolling(50, min_periods=50).mean()
    sma200 = one.rolling(200, min_periods=200).mean()
    trend = one.gt(sma200) & sma50.gt(sma200)
    momentum = one.div(one.shift(126)).sub(1.0).gt(0)
    breakouts = breakout_state(one)
    # Fixed five-session oversold rule; a five-bar rolling max holds the entry.
    oversold_entry = one.div(one.shift(5)).sub(1.0).lt(-0.03) & one.gt(sma200)
    oversold_hold = oversold_entry.rolling(5, min_periods=1).max().astype(bool)
    return {
        f"{symbol}_buy_hold": active_equal_weights(enough),
        f"{symbol}_trend_50_200": active_equal_weights(trend),
        f"{symbol}_momentum_6m": active_equal_weights(momentum),
        f"{symbol}_breakout_55_20": active_equal_weights(breakouts),
        f"{symbol}_mean_reversion_5d": active_equal_weights(oversold_hold),
    }


def _split_masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    return {
        "full": np.ones(len(index), dtype=bool),
        "development": index <= pd.Timestamp("2023-12-31"),
        "validation": (index >= pd.Timestamp("2024-01-01"))
        & (index <= pd.Timestamp("2025-12-31")),
        "test_2026": index >= pd.Timestamp("2026-01-01"),
        "validation_plus_test": index >= pd.Timestamp("2024-01-01"),
    }


def run_study(
    frames: dict[str, pd.DataFrame],
    instruments: list[Instrument],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    stocks = [item.symbol for item in instruments if item.kind == "stock" and item.symbol in frames]
    indices = [item.symbol for item in instruments if item.kind == "index" and item.symbol in frames]
    calendar = pd.DatetimeIndex(
        sorted(set().union(*(set(frame.index) for frame in frames.values())))
    )
    close = pd.DataFrame(
        {symbol: frame["close"].reindex(calendar) for symbol, frame in frames.items()},
        index=calendar,
    )
    stock_close = close[stocks]
    strategies = stock_weight_signals(stock_close)
    strategy_closes: dict[str, pd.DataFrame] = {
        name: stock_close for name in strategies
    }
    for symbol in indices:
        for name, weights in index_weight_signals(close, symbol).items():
            strategies[name] = weights
            strategy_closes[name] = close[[symbol]]

    daily_columns: dict[tuple[str, str], pd.Series] = {}
    metric_rows: list[dict] = []
    screening: dict[str, dict] = {}
    calculated: dict[str, dict[str, pd.DataFrame]] = {}
    for name, weights in strategies.items():
        prices = strategy_closes[name]
        base = portfolio_returns(prices, weights, one_way_cost=ONE_WAY_COST)
        stress = portfolio_returns(
            prices,
            weights,
            one_way_cost=ONE_WAY_COST * STRESS_MULTIPLIER,
        )
        calculated[name] = {"base": base, "stress15": stress}
        daily_columns[(name, "gross_return")] = base["gross_return"]
        daily_columns[(name, "net_return")] = base["net_return"]
        daily_columns[(name, "stress15_net_return")] = stress["net_return"]
        daily_columns[(name, "turnover")] = base["turnover"]
        daily_columns[(name, "gross_exposure")] = base["gross_exposure"]

    benchmark_absolute: dict[str, dict[str, dict[str, dict]]] = {}
    for benchmark in ("stocks_equal_weight", "NIFTY_buy_hold", "BANKNIFTY_buy_hold"):
        benchmark_absolute[benchmark] = {}
        for split, mask in _split_masks(calculated[benchmark]["base"].index).items():
            benchmark_absolute[benchmark][split] = {}
            for cost_case, result in calculated[benchmark].items():
                benchmark_absolute[benchmark][split][cost_case] = performance_metrics(
                    result.loc[mask, "net_return"],
                    result.loc[mask, "turnover"],
                    result.loc[mask, "gross_exposure"],
                )

    for name, cases in calculated.items():
        if name.startswith("NIFTY_"):
            benchmark = "NIFTY_buy_hold"
        elif name.startswith("BANKNIFTY_"):
            benchmark = "BANKNIFTY_buy_hold"
        else:
            benchmark = "stocks_equal_weight"
        is_reference = name == benchmark
        base = cases["base"]
        masks = _split_masks(base.index)
        split_metrics: dict[str, dict] = {}
        for split, mask in masks.items():
            split_metrics[split] = {}
            for cost_case, result in cases.items():
                absolute = performance_metrics(
                    result.loc[mask, "net_return"],
                    result.loc[mask, "turnover"],
                    result.loc[mask, "gross_exposure"],
                )
                benchmark_result = calculated[benchmark][cost_case]
                relative = benchmark_relative_metrics(
                    result.loc[mask, "net_return"],
                    benchmark_result.loc[mask, "net_return"],
                )
                combined_metrics = {**absolute, **relative}
                split_metrics[split][cost_case] = combined_metrics
                metric_rows.append(
                    {
                        "strategy": name,
                        "benchmark": benchmark,
                        "is_reference": is_reference,
                        "split": split,
                        "cost_case": cost_case,
                        **combined_metrics,
                    }
                )
        validation = split_metrics["validation"]["stress15"]
        test = split_metrics["test_2026"]["stress15"]
        combined = split_metrics["validation_plus_test"]["stress15"]
        alpha_checks = {
            "not_a_reference_benchmark": not is_reference,
            "validation_annual_excess_positive": (
                validation.get("annual_excess_mean") or -1.0
            )
            > 0,
            "test_2026_annual_excess_positive": (
                test.get("annual_excess_mean") or -1.0
            )
            > 0,
            "combined_excess_hac_t_at_least_2": (
                combined.get("excess_hac_t_stat") or -999.0
            )
            >= 2.0,
            "combined_profit_factor_at_least_1_10": (
                combined.get("profit_factor_daily") or 0.0
            )
            >= 1.10,
            "combined_excess_weekly_lcb_above_zero": (
                combined.get("excess_weekly_block_lcb95_annual_mean") or -999.0
            )
            > 0,
            "positive_excess_halfyears_at_least_70pct": (
                combined.get("positive_excess_halfyear_fraction") or 0.0
            )
            >= 0.70,
            "max_drawdown_no_worse_than_30pct": (
                combined.get("max_drawdown") or -1.0
            )
            >= -0.30,
        }
        benchmark_combined = benchmark_absolute[benchmark]["validation_plus_test"][
            "stress15"
        ]
        defensive_checks = {
            "not_a_reference_benchmark": not is_reference,
            "combined_cagr_positive": (combined.get("cagr") or -1.0) > 0,
            "combined_absolute_weekly_lcb_above_zero": (
                combined.get("weekly_block_lcb95_annual_mean") or -999.0
            )
            > 0,
            "positive_halfyears_at_least_70pct": (
                combined.get("positive_halfyear_fraction") or 0.0
            )
            >= 0.70,
            "sharpe_improves_by_at_least_0_25": (
                (combined.get("sharpe_zero_rf") or -999.0)
                >= (benchmark_combined.get("sharpe_zero_rf") or 999.0) + 0.25
            ),
            "max_drawdown_improves_by_at_least_5_points": (
                (combined.get("max_drawdown") or -1.0)
                >= (benchmark_combined.get("max_drawdown") or 0.0) + 0.05
            ),
        }
        alpha_pass = all(alpha_checks.values())
        defensive_pass = all(defensive_checks.values())
        screening[name] = {
            "benchmark": benchmark,
            "alpha_checks": alpha_checks,
            "defensive_checks": defensive_checks,
            "passes_alpha_screen": alpha_pass,
            "passes_defensive_screen": defensive_pass,
            "passes_historical_screen": alpha_pass or defensive_pass,
            "note": (
                "alpha is measured against the matching buy-and-hold benchmark; "
                "a defensive pass requires materially better Sharpe and drawdown; "
                "any pass nominates further event-level/CPCV testing only; "
                "current-universe survivorship prevents promotion"
            ),
        }

    daily = pd.DataFrame(daily_columns)
    daily.columns = pd.MultiIndex.from_tuples(daily.columns)
    assets = pd.DataFrame(
        [asset_statistics(item, frames[item.symbol]) for item in instruments if item.symbol in frames]
    )
    metrics = pd.DataFrame(metric_rows)
    return assets, metrics, daily, screening


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START.date().isoformat())
    parser.add_argument("--end", default=END.date().isoformat())
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    if end <= start:
        raise SystemExit("--end must be after --start")

    instruments = current_fno_underlyings(as_of=AS_OF)
    stocks = [item for item in instruments if item.kind == "stock"]
    indices = [item for item in instruments if item.kind == "index"]
    if args.limit is not None:
        stocks = stocks[: max(0, int(args.limit))]
        instruments = stocks + indices
    print(
        f"current F&O universe: {len(stocks)} stocks + "
        f"{len(indices)} indices | {start.date()}..{end.date()}",
        flush=True,
    )

    cfg = load_config()
    client = DhanClient(cfg["dhan_client_id"], cfg["dhan_access_token"])
    frames: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}
    for number, instrument in enumerate(instruments, 1):
        try:
            frame = fetch_or_load(
                client,
                instrument,
                start=start,
                end=end,
                refresh=bool(args.refresh),
            )
            if len(frame) < 126:
                raise RuntimeError(f"only {len(frame)} usable sessions")
            frames[instrument.symbol] = frame
            print(
                f"{number:>3}/{len(instruments)} {instrument.symbol:<14} "
                f"{len(frame):>4} sessions",
                flush=True,
            )
        except Exception as exc:
            failures[instrument.symbol] = str(exc)
            print(
                f"{number:>3}/{len(instruments)} {instrument.symbol:<14} FAILED {exc}",
                flush=True,
            )
    if not any(item.kind == "stock" and item.symbol in frames for item in instruments):
        raise SystemExit("no stock histories available")
    if not all(symbol in frames for symbol in ("NIFTY", "BANKNIFTY")):
        raise SystemExit("NIFTY and BANKNIFTY histories are required")

    assets, metrics, daily, screening = run_study(frames, instruments)
    OUT.mkdir(parents=True, exist_ok=True)
    assets.to_csv(OUT / "asset_statistics.csv", index=False)
    metrics.to_csv(OUT / "strategy_metrics.csv", index=False)
    daily.to_parquet(OUT / "daily_strategy_returns.parquet")
    manifest = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "as_of_universe": AS_OF.date().isoformat(),
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "instrument_master_sha256": _sha256(MASTER),
        "requested_stocks": len(stocks),
        "requested_indices": [item.symbol for item in indices],
        "successful_stocks": sum(
            item.kind == "stock" and item.symbol in frames for item in instruments
        ),
        "successful_indices": [
            item.symbol for item in instruments if item.kind == "index" and item.symbol in frames
        ],
        "failures": failures,
        "one_way_cost": ONE_WAY_COST,
        "stress_multiplier": STRESS_MULTIPLIER,
        "strategies": sorted(screening),
        "screening": screening,
        "limitations": [
            "2026 F&O membership is applied to the past, creating survivorship bias",
            "daily underlying returns are not futures or options returns",
            "close-to-close fills omit opening gaps, impact, short borrow, and taxes beyond the cost proxy",
            "the 2026 test period has been observed during development and is not a pristine lockbox",
            "a screen pass only nominates a challenger for CPCV/event-level and forward validation",
        ],
        "verdict": (
            "NO_PROMOTED_STRATEGY"
            if not any(value["passes_historical_screen"] for value in screening.values())
            else "CHALLENGER_SCREEN_ONLY"
        ),
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    display = metrics[
        (metrics["split"] == "validation_plus_test")
        & (metrics["cost_case"] == "stress15")
    ].copy()
    display = display.sort_values("sharpe_zero_rf", ascending=False)
    print("\n=== 2024-2026 STRESSED SCREEN ===")
    print(
        display[
            [
                "strategy",
                "benchmark",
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
    passed = [
        name for name, value in screening.items() if value["passes_historical_screen"]
    ]
    print(f"\nscreen passes: {passed or 'none'}")
    print(f"manifest -> {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
