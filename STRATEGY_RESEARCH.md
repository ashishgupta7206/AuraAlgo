# Strategy promotion status

Generated from cached Dhan daily history through 2026-07-27. Live and shadow loops
are stopped. `strategy.mode: research` makes equity `scan`, `trade`, and `auto`
fail closed without constructing a market-data client.

## Decision

No strategy is promoted. Breakout is rejected, and the alternatives remain research
challengers only.

The broad screen used the current 2026-07-28 Dhan F&O membership: 210 NSE stocks,
NIFTY, and BANKNIFTY. The histories cover 2021-07-01 through 2026-07-27, with shorter
histories for newer listings. Signals formed at close `t` earn return `t+1`.
Performance below is the combined 2024-01-01 through 2026-07-27 validation/test
period after a 15 bps one-way cost proxy stressed to 1.5x.

| Strategy | CAGR | Max DD | Excess annual mean vs benchmark | Excess HAC t | Weekly bootstrap excess LCB | Result |
|---|---:|---:|---:|---:|---:|---|
| Current-universe equal weight | 18.05% | -19.54% | reference | n/a | 0.00% | benchmark, not alpha |
| Cross-sectional 6m momentum, skip 1w | 19.77% | -29.10% | +2.99% | 0.36 | -9.81% | reject |
| 55/20 stock breakout | 13.89% | -22.95% | -3.63% | -0.90 | -11.97% | reject |
| 50/200 stock trend | 11.95% | -23.44% | -5.30% | -1.80 | -10.31% | reject |
| 5d stock mean reversion above SMA200 | -9.57% | -39.59% | -25.57% | -3.69 | -37.33% | reject |
| NIFTY buy-and-hold | 4.00% | -15.77% | reference | n/a | 0.00% | benchmark |
| NIFTY 55/20 breakout | -3.78% | -13.60% | -8.39% | -1.18 | -20.35% | reject |
| NIFTY 5d mean reversion | 4.44% | -1.95% | -0.44% | -0.06 | -13.14% | reject; only 5.65% exposure |
| BANKNIFTY buy-and-hold | 6.84% | -18.32% | reference | n/a | 0.00% | benchmark |
| BANKNIFTY 55/20 breakout | -4.08% | -17.99% | -11.61% | -1.45 | -24.86% | reject |

Cross-sectional momentum was positive during validation (2024-2025), but failed in
the 2026 test: CAGR -2.53% and annual excess mean -5.95%. It is therefore not a
replacement merely because it ranked first among the challengers.

## Underlying universe statistics

Across the 210 current F&O stocks over their available 2021-2026 histories:

- Median stock CAGR: 16.35%.
- Median annual volatility: 33.19%.
- Median maximum drawdown: -45.01%.
- 85.71% had a positive total return.
- NIFTY total return: 53.04%, CAGR 8.91%, maximum drawdown -17.23%.
- BANKNIFTY total return: 64.59%, CAGR 10.51%, maximum drawdown -20.91%.

These stock statistics have material survivorship bias because today's F&O membership
is projected backward. They describe the current universe's past; they are not an
investable historical-universe backtest.

Every individual stock row is in
`data_cache/fno_strategy_study/asset_statistics.csv`. Every split and strategy is in
`data_cache/fno_strategy_study/strategy_metrics.csv`; daily auditable returns and
turnover are in `daily_strategy_returns.parquet`.

## Promotion and stop terms

A candidate is not promoted for being the least bad. At minimum it must have:

- 100 out-of-sample trades across at least five test folds.
- Positive results in at least 70% of test folds.
- Mean net expectancy of at least +0.05R per trade, profit factor at least 1.10,
  HAC t-stat at least 2.0, and a weekly block-bootstrap 95% lower bound above zero.
- Maximum drawdown no worse than 12R and survival under 1.5x assumed costs.
- At least +0.05R improvement over the incumbent/benchmark.
- A separate forward shadow of at least 100 trades and 26 calendar weeks.

After promotion to paper, a 30-trade rolling mean below -0.15R, an 8R rolling
drawdown, or any stale-data/reconciliation break halts the strategy. These values are
locked in `config.yaml`.

The broad daily screen uses the matching underlying benchmark and also permits a
*defensive* nomination only if Sharpe improves by at least 0.25 and drawdown improves
by at least five percentage points, with a positive bootstrap lower bound and at
least 70% positive half-years. No candidate passed either screen.

## Options are a separate claim

The broad 212-instrument study uses underlying daily prices, not option contracts.
NIFTY options were separately tested with actual historical option candles:

- 2026 screen: 136 sessions, 48 candidate parameter rules, no eligible winner.
- Nested 2024-2026 walk-forward: 634 sessions, 10 folds, every fold returned
  `NO_ELIGIBLE_RULE`.

Therefore an option overlay cannot convert the rejected underlying signals into a
demonstrated profitable options strategy. BANKNIFTY and all single-stock expired
options have not been claimed as tested. See `OPTIONS_RESEARCH.md` for the option
method, costs, failure analysis, and artifacts.

## Reproduce

```powershell
.venv\Scripts\python.exe experiments\fno_universe_strategy_study.py
.venv\Scripts\python.exe tests\test_fno_universe_strategy_study.py
.venv\Scripts\python.exe tests\test_strategy_research_gate.py
python main.py scan
```
