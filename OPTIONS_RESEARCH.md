# Kronos + Dhan options research verdict

Research date: 2026-07-28  
Underlying: NIFTY  
Current authorization: live Dhan market data and local paper journaling only  
Current verdict: **REJECT FOR REAL-MONEY TRADING**

## Executive result

No options rule tested here has demonstrated a defensible positive expectancy
after costs. The options code therefore has **no order route** and remains a
read-only shadow engine.

Two corrected historical screens reached the same conclusion:

| Test | Sample | Result |
|---|---:|---|
| 2026 chronological screen | 136 complete sessions, 48 candidates | no eligible train/validation rule |
| 2024–2026 nested expanding walk-forward | 634 complete sessions, 10 non-overlapping test folds | zero folds selected a rule |

The nested result is especially decisive: every fold failed the eligibility
gate before its test block was opened. Aggregate out-of-sample trades are
therefore zero by design, not because losing test trades were removed.

This is an important negative result. Leverage or option convexity cannot turn a
weak forecast into positive expectancy; they amplify estimation error and
trading costs too.

## What was tested

The historical research uses Dhan's rolling expired-option candles for NIFTY,
`ATM +/- 10`, at 15-minute resolution. It tests 48 fixed rules spanning:

- directional bull/bear debit spreads;
- directional credit spreads;
- long straddles;
- iron condors;
- several signal thresholds and spread widths.

The corrected information set is:

1. derive the signal from bars completed through the 10:00-labelled candle;
2. enter at the next reproducible 10:15 candle open;
3. retain the exact option security/strike pair selected at entry;
4. exit those same fixed strikes at the 15:15 candle open;
5. never discard an entered trade because its exit candle is absent;
6. impute a defined-risk maximum loss plus an exit reserve when an exit cannot
   be reconstructed.

Candidate selection uses training and validation data only. The 2026 lockbox is
opened only if a single candidate passes the 1.5-times-cost gate. The nested
test repeats this procedure over expanding training data and non-overlapping
future blocks.

The cost model includes:

- Rs. 20 brokerage per executed F&O order;
- NSE option transaction charge of 0.03553%;
- SEBI charge, IPFT, GST, STT on option sales, and stamp duty on buys;
- 0.5% slippage per side in the base estimate;
- 1.5x and 2.0x cost stress;
- an additional adverse tick on every fill;
- calendar-week block bootstrap rather than an IID trade bootstrap.

Historical candles do not contain the bid/ask book, queue position, partial
fills, or market impact. These omissions make the simulation more optimistic
than live execution, even after the explicit stress tests.

## Why an earlier apparent winner was invalidated

An earlier run retained 49 of 95 signalled trades and reported a small positive
result. It had two material information-quality defects:

- it could substitute a different relative-moneyness series for the fixed
  strike selected at entry;
- it omitted entered trades whose reconstructed exit was missing.

The retained sample had 42 continuation days out of 49, while the omitted
sample had only 9 out of 46. That is severe outcome-dependent censoring.
The old artifacts were moved, rather than deleted, to:

`data_cache/options_research_invalidated/biased_run_20260728_073313/`

They receive no evidence credit. The canonical corrected manifest is:

`data_cache/options_research/manifest.json`

## Kronos evidence and better uses

The Kronos paper's strongest relevant claim is cross-sectional daily ranking,
not guaranteed directional profit on one index and not option selection. A
separate point-in-time study therefore ranked 31 NSE equities on 193 weekly
decision dates, producing 5,965 forecast/outcome pairs.

Because the 10–60 day forward returns overlap, ordinary IID t-statistics are
inappropriate. `experiments/daily_rank_ic_hac.py` applies Bartlett/Newey-West
standard errors with the overlap implied by weekly decisions:

| Hold | Mean RankIC | RankIC HAC t | Top-5 excess | Excess HAC t | Net/year after 0.30% round trip |
|---:|---:|---:|---:|---:|---:|
| 5d | 0.0215 | 1.367 | 0.160% | 1.240 | -6.99% |
| 10d | 0.0175 | 1.038 | 0.336% | 1.967 | +0.90% |
| 20d | 0.0242 | 1.154 | 0.408% | 1.559 | +1.35% |
| 40d | 0.0198 | 0.593 | 0.343% | 0.738 | +0.27% |
| 60d | 0.0185 | 0.521 | 0.266% | 0.462 | -0.14% |

The annualized figures are simple, non-compounded estimates before market
impact, taxes beyond the assumed round trip, capacity, and portfolio overlap.
They are not tradeable evidence. The result does suggest more appropriate
future research directions for Kronos:

- cross-sectional ranking as one ensemble feature, not a standalone trigger;
- volatility forecasting benchmarked against Log-HAR and an equal-weight
  Kronos/Log-HAR ensemble;
- scenario distributions used for stress and sizing, not a single sampled
  price path;
- regime and risk overlays with slower turnover and explicit no-trade bands.

The implementation now retains Kronos forecast paths where requested, exposes
distribution summaries, aligns a daily forecast to the planned option exit,
and keeps forecast-reference and live-spot freshness gates. None of those
features is allowed to bypass the empirical promotion gates.

## Live-data shadow controls

`experiments/options_shadow_session.py` runs one decision window and persists
evidence without placing an order. The safety boundary includes:

- a static test that forbids option modules from importing the equity trader,
  calling order methods, or containing Dhan order routes;
- a process-level single-runner lock;
- a reviewed NSE F&O session calendar that fails closed for unknown years;
- strict NSE_FNO instrument-master matching and ambiguous-ID rejection;
- actual lot, tick, instrument, underlying, expiry, and delta validation;
- option-chain and full-depth quote latency limits;
- one shared Dhan quote-category limiter across LTP and full-depth routes;
- last-trade age, spread, volume, OI, forecast-reference, and chain-spot gates;
- atomic, idempotent SQLite attempts, plans, and marks;
- at most one unresolved paper plan;
- executable entry/exit books rather than last-price marks;
- nonfinal-to-final mark upgrades with no final-mark downgrade;
- conservative maximum-loss resolution for missed exits;
- malformed or corrupt records isolated so one row cannot block later audits.

The reviewed implementation is shadow-engine revision `2026-07-28.9`. All 20
offline repository test files pass; the separate real-Kronos model smoke test
has also passed. Coverage includes fixed-strike backtests, calendar/session
gates, quote-freshness checks, journal race/corruption tests, the research-only
strategy gate, benchmark-relative F&O studies, and static no-order-route
isolation.

The running configuration is `mode: shadow`, one lot, no more than Rs. 10,000
defined risk, one unresolved plan, and a frozen 10:15–10:30 IST decision
window. A live-data attempt is useful operational evidence; it is not a claim
of forecast profitability.

At 09:15:21 IST on 2026-07-28, a read-only Dhan probe returned NIFTY LTP
23,976.85, 18 listed expiries, and 238 strikes for the nearest option chain
(chain spot 23,977.85). This verifies credentials and the live LTP,
expiry-list, and option-chain data path only. The frozen 10:15 decision is
reported separately in the shadow journal.

At 09:16:54 IST, a second read-only probe rejected 0DTE, selected the 2026-08-04
expiry, parsed 450 option contracts against Dhan's instrument master, and
resolved a transient 24,000/24,250 call-spread probe to security IDs
65,693/65,806 with the current 65-unit lot. The full-quote endpoint returned
09:16:53 books of 171.50/171.90 and 67.25/67.45. This object was not journaled
as a strategy decision and had no order path.

The first frozen-window attempts at 10:15:27, 10:17:08, and 10:18:45 exposed
an operational bug rather than a market signal: the client throttled LTP and
full-depth calls separately even though Dhan applies one quote-category limit
of one request per second. Dhan rejected the depth calls with HTTP 429/code
805. Each failure was retained as `NO_DATA`; no plan or order was created.
Revision `2026-07-28.9` shares one conservative limiter across both routes,
including failed requests, and has an offline regression for the exact
sequence.

At 10:19:58 the corrected no-order runner began a fresh attempt. It received
the executable books at 10:20:40–10:20:42 and stored shadow decision `#1`:

- NIFTY spot 23,997.40; expiry 2026-08-04; planned mark/exit 2026-08-03;
- Kronos daily score -0.443, 100% directional consensus, reference close
  23,995.95, and terminal forecast 23,737.30;
- paper structure: buy the 24,100 put (security 65,698) at ask 194.50 and sell
  the 23,850 put (security 65,687) at bid 85.35;
- one 65-unit lot, debit 109.15 points, estimated maximum loss Rs. 7,414.08
  including costs, and estimated maximum profit Rs. 8,835.92.

This is an entry observation for an explicitly unvalidated forward hypothesis,
not a recommendation or profitable outcome. It remains unresolved until its
frozen exit policy can be marked. No Dhan order endpoint was called.

## Promotion gates

No order adapter should be designed or enabled until all of the following hold
for one frozen strategy/config/model revision:

1. at least 100 resolved forward-shadow plans and at least 26 calendar weeks;
2. positive mean net R at realized costs, 1.5x costs, 2.0x costs, and 1.5x
   costs plus one adverse tick per fill;
3. weekly block-bootstrap 95% lower bound for mean net R above zero;
4. t-statistic of at least 2.0 without treating overlapping observations as
   independent;
5. at least 70% of forward time folds positive at 1.5x costs;
6. no missing-exit maximum-loss imputations, unresolved reconciliation breaks,
   stale quote acceptance, or instrument/lot mismatch;
7. operational approval from Dhan and compliance with the applicable SEBI/NSE
   retail-algo controls.

Passing these is still only permission for a tightly limited pilot with
manual arming and independent broker-position reconciliation. It is not a
profit guarantee.

## Final intraday mover/Kronos screen (2026-07-28)

The later point-in-time study supersedes the earlier current-universe
diagnostic for promotion decisions. It reconstructed 285 historical NSE F&O
symbols, evaluated 79,389 genuine mover/setup events with matched controls,
and found no underlying setup family that passed its locked design gate.

The final NIFTY Kronos-small screen completed 634/634 forecast sessions and
tested only long calls, long puts, and long straddles from 10:15 to 11:15.
Across ten nested walk-forward folds, six selected a rule and only four were
positive at 1.5x modeled costs. The 89 OOS trades had base net P&L of
Rs. 12,794.34, but daily HAC t=0.737 and a week-clustered 95% lower bound of
-0.0473R. It therefore fails promotion and does not authorize a higher-path
rerun, meta-model, forward shadow strategy, or live trading.

The canonical exact report is
`docs/OPTION_MOVER_EXACT_RESULTS_20260728.md`.

## Research basis

The following papers most directly influenced the implementation and rejection
criteria:

- [Kronos: A Foundation Model for the Language of Financial Markets](https://arxiv.org/abs/2508.02739):
  motivates point-in-time cross-sectional RankIC and distributional use.
- [Forecasting Realized Volatility with Time Series Foundation Models](https://arxiv.org/abs/2607.05291):
  motivates an econometric Log-HAR benchmark and calibration checks; foundation
  models do not uniformly beat that benchmark.
- [Machine Learning-Based Bitcoin Trading Under Transaction Costs](https://arxiv.org/abs/2606.00060):
  motivates cost-aware no-trade thresholds and walk-forward evaluation.
- [Sequential Structure in Intraday Futures Data](https://arxiv.org/abs/2605.17724):
  reinforces that plausible sequence models can remain statistically
  indistinguishable from noise out of sample.
- [Dynamic Trading with Predictable Returns and Transaction Costs](https://www.nber.org/papers/w15205):
  motivates trading toward a cost-aware target and avoiding marginal turnover.
- [The Impact of Volatility Targeting](https://www.man.com/insights/the-impact-of-volatility-targeting):
  motivates volatility-aware risk scaling, while recognizing that a risk
  overlay does not create alpha.
- [Understanding the Volatility Risk Premium](https://www.aqr.com/Insights/Research/White-Papers/Understanding-the-Volatility-Risk-Premium)
  and [Being Right Is Not Enough](https://www.aqr.com/Insights/Research/Working-Paper/Being-Right-is-Not-Enough-Buying-Options-to-Bet-on-Higher-Realized-Volatility):
  motivate testing both long- and short-volatility structures and charging the
  option premium/carry, not merely scoring directional accuracy.
- [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551):
  motivates strict multiple-testing skepticism, locked data, and independent
  forward evidence.

Local copies used in this review:

| File | SHA-256 |
|---|---|
| `papers/2508.02739v1.pdf` | `5D39F93CFAEEFF869D24CF2039F0E044B7557CD54F448F34B07471D6686CDA57` |
| `papers/2607.05291v1.pdf` | `1E017652C7F11EB9F5FC4F91F96BC26746425BB59937DE333E4BC3AEE2E47C1A` |
| `papers/2606.00060v1.pdf` | `8532906C970304F700848F594111B5779A7A08BE42D14A2203F7F43B9B3DC43C` |
| `papers/2605.17724v1.pdf` | `94719C0FD05A29668F0519C6A49942BDF54D039CDE505BF75F8F8BAD1307FE55` |
| `papers/external/garleanu_pedersen_dynamic_trading.pdf` | `30584D6DBF7C8443573ECF9FA93F199A681FF59AA607E4C48E7F61C8FEDEDC3D` |
| `papers/external/man_impact_volatility_targeting.pdf` | `16052C1DD027F5ACE609D0C940A2867A615BEEF0F3C10C3C7BC19CA74AA390D0` |

Broker/exchange assumptions were checked against Dhan's
[expired-options history](https://dhanhq.co/docs/v2/expired-options-data/),
[option-chain](https://dhanhq.co/docs/v2/option-chain/),
[full market quote](https://dhanhq.co/docs/v2/market-quote/), and
[pricing](https://dhan.co/pricing/) documentation, plus NSE circulars
[FAOP61415](https://nsearchives.nseindia.com/content/circulars/FAOP61415.pdf),
[FAOP64625](https://nsearchives.nseindia.com/content/circulars/FAOP64625.pdf),
[FAOP70616](https://nsearchives.nseindia.com/content/circulars/FAOP70616.pdf)
for NIFTY lot-size transitions, and
[FAOP72352](https://nsearchives.nseindia.com/content/circulars/FAOP72352.pdf)
for the standard-hours Sunday F&O session on 2026-02-01.

## Reproduction

```powershell
.venv\Scripts\python.exe experiments\options_walkforward.py --start 2026-01-06 --end 2026-07-27
.venv\Scripts\python.exe experiments\options_nested_walkforward.py --start 2024-01-01 --end 2026-07-27
.venv\Scripts\python.exe experiments\daily_rank_ic_hac.py
.venv\Scripts\python.exe main.py options-report
```

The first two commands use cached Dhan responses when present. Refreshing them
uses read-only historical-data endpoints and may be subject to Dhan rate limits.
