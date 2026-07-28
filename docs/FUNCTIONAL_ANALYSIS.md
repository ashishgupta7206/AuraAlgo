# Functional Analysis — Kronos × Dhan Trading Research Platform

Document date: 2026-07-28
Scope: what the system does, for whom, under what rules — expressed in trading
and business terms. No code. The companion document
[TECHNICAL_ANALYSIS.md](TECHNICAL_ANALYSIS.md) covers how it is built.

---

## 1. Purpose and problem statement

### 1.1 What the system is for

The platform exists to answer one question with evidence rather than opinion:

> Does any candidate trading rule, built on the Kronos financial foundation
> model and NSE market data, produce a profit that survives realistic costs,
> statistical scrutiny, and out-of-sample testing — and is therefore fit to run
> with real money?

It is a **research and validation instrument first, and a trading system
second**. The order-placement capability exists but is deliberately inert. Every
strategy the platform has tested has been rejected, and the platform is
currently in that rejected state by design rather than by accident.

### 1.2 What problem it solves

Retail systematic trading fails in a predictable way: a rule looks profitable in
a backtest, is deployed, and loses money because the backtest quietly contained
look-ahead information, survivorship bias, unrealistic fills, understated costs,
or was simply one lucky draw out of many rules tried. This platform is
constructed so that each of those failure modes is structurally prevented rather
than merely avoided by discipline:

| Failure mode | Functional countermeasure |
|---|---|
| Look-ahead bias | Signals read only completed candles; entries occur at the next reproducible bar open |
| Survivorship bias | The F&O universe is reconstructed as it stood on each historical day |
| Instrument switching | Option trades fix an actual strike at entry and must exit that same strike |
| Outcome-dependent exclusions | Trades with a missing exit are charged a maximum loss, never deleted |
| Understated costs | Full statutory cost model, plus 1.5×, 2×, and adverse-tick stress runs |
| Selection on noise | Nested walk-forward: test data is not read unless training *and* validation both passed |
| Single lucky period | Calendar-week block bootstrap and HAC significance testing |
| Moving the goalposts | Promotion thresholds are written in configuration before results are seen |

### 1.3 Explicit non-goals

- It is not a signal-subscription or advisory product.
- It does not attempt high-frequency or latency-sensitive trading.
- It does not sell options to open under any configuration.
- It does not optimise a rule until it passes; a failed gate ends the line of
  inquiry rather than starting a re-tuning cycle.

---

## 2. Users and stakeholders

| Actor | Interaction | Primary need |
|---|---|---|
| **Researcher / owner** (sole current user) | Runs CLI commands, reads reports, decides promotion | Trustworthy verdicts, not encouraging ones |
| **Dhan broker API** | Supplies candles, option chains, quotes, instrument master; would receive orders | Rate-limit compliance, valid instrument identifiers |
| **NSE (indirect)** | Source of official daily F&O bhavcopy, holiday circulars, lot-size circulars | Correct point-in-time reconstruction |
| **Kronos model (Hugging Face)** | Supplies forecasts | Reproducible, version-pinned inference |
| **Regulator (SEBI)** | Not an integration, but a binding constraint | Registered strategy ID and static IP before unattended retail API algos may run |

Note the absence of a second human role. There is no separate reviewer or
approver actor. Promotion is a single-person decision constrained by
machine-checked gates — which is precisely why the gates are configuration-driven
and fail closed.

---

## 3. Functional capability map

The system provides nine capability groups. Their live/research status differs
sharply and that distinction is the single most important thing to understand
about the platform.

| # | Capability | Status today |
|---|---|---|
| F1 | Market data acquisition and normalisation | **Operational** |
| F2 | Kronos forecasting across timeframes | **Operational** |
| F3 | Equity signal generation (breakout / Kronos-primary) | **Disabled** — `strategy.mode: research` |
| F4 | Machine-learning trade filter (meta-labelling) | **Operational but gating nothing** |
| F5 | Order execution and journalling | **Paper only; live blocked by two independent gates** |
| F6 | Autonomous daily self-improvement loop | **Skipped in research mode** |
| F7 | Historical strategy research (equity, index, options) | **Operational — this is where the work happens** |
| F8 | Options shadow engine (live data, no orders) | **Operational; deliberately has no order route** |
| F9 | Promotion adjudication and reporting | **Operational — current verdict: REJECT** |

---

## 4. Capability detail

### F1 — Market data acquisition

**What it does.** Retrieves NSE equity, index, and option price history from
Dhan, and official F&O membership from NSE bhavcopy archives.

Business rules:

- Seven timeframes are supported (5m, 15m, 30m, 1h, 2h, 3h, 1d). Dhan natively
  serves 1/5/15/25/60-minute bars, so 30m is derived from 15m and 2h/3h from 1h,
  each anchored to the 09:15 IST session open so bars align with real sessions.
- **Partial (still-forming) candles are always discarded.** A rule may never see
  a bar that has not closed.
- Historical F&O membership is rebuilt day by day from official bhavcopy files,
  not inferred from today's list. Renamed and retired symbols (HDFC, IDFC, PEL)
  are handled without splicing a successor company's price history onto the
  predecessor's.
- Lot sizes and strike intervals are taken point-in-time. Where a bhavcopy does
  not report the lot directly, it is inferred from open-interest structure and
  cross-checked against turnover; the inference method used is recorded.
- The trading calendar is a reviewed artefact tied to specific NSE circulars. It
  **fails closed for any calendar year that has not been reviewed** rather than
  guessing holidays.

Measured coverage: 877 complete trading sessions from 2023-01-01 to 2026-07-27,
285 historical symbols, 173,728 symbol-day records, zero missing lot sizes or
strike intervals.

### F2 — Kronos forecasting

**What it does.** Produces a probabilistic forecast of the next *n* candles for
a symbol and timeframe, and converts it into decision inputs: expected move,
terminal move, predicted realised volatility, and predicted range.

Business rules:

- Kronos consumes OHLC **plus volume and traded value** — volume is part of the
  prediction, not merely a downstream filter.
- Forecasts are stochastic. Multiple sampled paths are averaged, and the random
  seed is fixed so a research run is reproducible.
- Model repository commit, weight snapshot, tokenizer snapshot, framework
  version, and seed are all recorded with results. A research finding that
  cannot be traced to an exact model state is not accepted.
- Path quantiles are exposed for diagnostics but are **explicitly not treated as
  calibrated probabilities** and never drive position size.

Measured calibration (611 sessions with complete comparison inputs): directional
accuracy 52.86%, return correlation 0.0139, return error 0.2409% versus 0.1795%
for simply predicting no move, volatility error 0.0835% versus 0.0750% for the
standard HAR baseline. **The model is currently worse than trivial baselines on
magnitude**, which is the finding that governs everything downstream.

### F3 — Equity signal generation

Two mutually exclusive engines exist, selected by `strategy.mode`.

**Breakout engine.** A BUY requires all three:
1. Kronos forecasts an up-move above a per-timeframe threshold on at least
   `min_agree` of 7 timeframes (default: all 7);
2. the last closed 15-minute candle closes above a clustered pivot resistance
   level by a buffer, with volume at least 1.5× its 20-bar average;
3. the Kronos forecast for that timeframe does not dip back below the broken
   level.

**Kronos-primary engine.** No breakout is required. Each timeframe's forecast is
divided by that timeframe's volatility over the same horizon, producing a
comparable "forecast Sharpe". These are weight-averaged across timeframes
(higher timeframes weighted more), and a trade requires both a minimum composite
score and a minimum directional consensus. Support/resistance becomes context
for target tightening rather than a trigger; the stop is ATR-based. Only the
top-*k* scored names in a scan may trade — the design follows the Kronos paper's
own finding that these forecasts monetise as *cross-sectional ranking* signals,
not single-name timing.

Shared business rules across both engines:

- **Cost floor.** The forecast move must exceed a multiple (default 2×) of the
  modelled round-trip cost, otherwise the signal is discarded before anything
  else is evaluated.
- **Reward-to-risk floor.** If the nearest resistance clips the target below the
  minimum reward:risk, the trade is skipped rather than taken at worse odds.
- **Position sizing** derives quantity from a fixed rupee allocation per trade,
  optionally scaled by the ML filter's confidence.

**Current status: neither engine may run.** `strategy.mode` is `research`, and
the scan, trade, and auto commands return immediately with a notice. The
breakout engine is retained only as a documented rejected challenger.

### F4 — Machine-learning trade filter

**What it does.** This is a *meta-labelling* filter. It never predicts market
direction. It predicts the probability that a signal the strategy has already
generated will make money net of costs, and then accepts, rejects, or sizes that
signal.

Business rules — the "honesty guards" — are the functionally important part:

- The filter refuses to activate below a minimum number of training events.
- It refuses to activate if its out-of-sample discrimination is no better than
  chance, or if its out-of-sample gated returns are unprofitable after costs.
- It refuses to activate on a stale data schema version.
- When enabled but unavailable, broken, or erroring, it **rejects the signal**
  rather than passing it through. Failure is not permission.
- Feature drift (population stability index ≥ 0.25 against training) triggers an
  automatic halt.
- Position sizing scales between 0.5× and 1.0× with the model's edge above its
  own threshold — a bounded, fractional-Kelly-flavoured rule, never a leveraged one.

The reporting side answers two specific questions: *which instruments does this
work on* (per-symbol out-of-sample table) and *under what conditions* (volatility
regime, time-of-day, feature importance), with low-sample cells flagged so a
three-trade "100% win rate" cell cannot be mistaken for a finding.

### F5 — Execution and journalling

Business rules:

- **Two independent gates guard live trading.** `mode: live` in configuration
  *and* `DHAN_LIVE_CONFIRM=YES` in the environment. Either one absent means
  paper mode. Changing one does not bypass the other, and neither bypasses the
  strategy-mode gate in F3.
- A `KILL_SWITCH` file in the project root halts all order placement
  immediately, mid-loop, without a restart. Creating it is the fastest possible
  intervention; the system can also create it itself.
- Live orders are protected orders carrying target and stop-loss legs. **A
  rejected protected order is never replaced with an unprotected one** — the
  system fails closed rather than silently changing the trade's risk profile.
- Broker acknowledgement is explicitly *not* treated as a fill. The system
  records "accepted, fill not verified".
- If the broker accepts an order but the local journal write fails, the system
  reports a critical reconciliation warning and **does not retry**, because a
  retry without reconciliation could duplicate a live position.
- Live orders are additionally validated against the reviewed NSE session
  calendar and session hours at the moment of submission.
- Per-day duplicate-symbol suppression and a maximum-open-positions cap apply.

### F6 — Autonomous daily loop

Intended to run after market close: score completed trades against actual market
data, apply the circuit breaker, mine new events incrementally, retrain when
enough new data has accumulated or the model has aged out, and re-check drift.

**Circuit breaker rule:** if rolling expectancy over the last *N* resolved trades
falls below a floor, the system writes the kill switch itself. This is
self-halting behaviour, not an alert.

Currently the loop exits immediately in research mode.

### F7 — Historical strategy research

This is the platform's centre of gravity and the source of every result the
project has produced. Four research programmes have run to completion.

**(a) F&O mover / underlying setup study.** Accumulates the top-five gainers and
bottom-five losers across the point-in-time F&O universe at 09:45 and hourly
checkpoints, then tests structural setups on those names: higher-low and
lower-high continuation, opening-range retest, opening drive, VWAP continuation,
VWAP reclaim/reject, and exhaustion reversal.

The methodologically decisive element is the **control design**. Every setup
event is matched against:
- a *time placebo* — a trade at the same moment and symbol with no trigger
  present, isolating whether the trigger adds anything beyond being in the
  market at that time; and
- a *direction placebo* — the same trigger traded the opposite way, isolating
  whether the claimed direction matters.

Result: 238,169 observations, 79,389 genuine setup events, 79,391 time placebos,
79,389 direction placebos, all 285 symbols completed. All 14 original
setup/direction pairs failed. The best-looking rule (higher-low calls, +0.0708%
over 60 minutes, HAC t = 2.10) **underperformed its time placebo by 0.1192%** —
it was selecting slightly worse entries within a generally rising hour. A second
preregistered family of 20 combinations also failed, and a machine-learning
challenger fitted on 2023 features looked strong on 2024 (+0.2300%, HAC t = 3.49)
but had a week-clustered lower confidence bound of −0.1750%, so later years were
never opened for it.

**(b) Index direction study.** Eight fixed opening, gap, first-hour, EMA-pullback
and EMA-trend hypotheses on NIFTY and BANKNIFTY. None achieved a positive
week-clustered lower bound in the 2023–24 design sample, so index directional
option buying was rejected *before option premiums were ever consulted* — a
deliberate ordering that prevents premium data from rescuing a directionally
worthless signal.

**(c) Pure long-premium option study.** Twelve candidates — eight outright ATM
call/put momentum rules and four volatility-filtered long straddles — over 634
complete option sessions and ten non-overlapping test folds. **Zero folds** found
a rule profitable in both training and validation at 1.5× costs, so no test-fold
P&L was ever opened. This is a clean rejection, not an ambiguous zero-trade
result.

**(d) Kronos option screen.** The locked compute screen: 512 context bars,
60-minute horizon, two seeded paths, fixed-strike one-hour exits, HAR and
prior-realised-volatility baselines, liquidity minima, nested walk-forward, and
cost stress. It completed all 634 sessions with zero malformed records, and
produced 89 out-of-sample trades worth Rs. 12,794 at base costs — decaying to
Rs. 6,613 at 1.5× and Rs. 432 at 2×.

It was rejected anyway. It selected a rule in only 6 of 10 folds, was positive in
4, had a daily HAC t-statistic of 0.737, and a weekly bootstrap 95% lower bound
of −0.0473R. The consequence is enforced: because the screen failed, a
higher-path rerun, meta-model training, portfolio promotion, and forward-shadow
operation are all **not authorised**.

### F8 — Options shadow engine

A live-data, zero-order engine for NIFTY defined-risk debit spreads. It exists to
measure what history cannot show — real spreads, real latency, real
executability — without risking capital.

Business rules:

- Operates inside one frozen daily decision window; a decision outside it is not
  recorded as a decision.
- Selects an expiry away from same-day expiry, within a configured
  days-to-expiry band.
- Validates real option security identifiers, lot sizes, and tick sizes against
  the instrument master before proceeding.
- Refreshes both legs through the full-depth quote endpoint and **rejects stale
  data** on multiple independent clocks: chain latency, quote latency,
  end-to-end age, last-trade age, chain-versus-spot divergence, and
  forecast-versus-reference-price divergence.
- Enforces maximum quote spread, minimum volume and open interest, and a minimum
  reward-to-risk.
- Permits at most one unresolved plan at a time.
- Records **every attempt**, including rejected and errored ones, with the exact
  configuration, model, cost-model, calendar and engine revision hashes. An
  attempt that produced no plan is data, not a gap.
- If a planned exit is missed, the outcome is recorded as a conservative
  maximum loss.
- **There is intentionally no code path to an option order endpoint.** This is
  verified by regression tests, not by convention.

### F9 — Promotion adjudication

The system's final function is to say no. Promotion of any rule to paper or live
operation requires *all* of:

1. at least 100 genuine out-of-sample option trades;
2. positive mean net return at base, 1.5×, 2×, and 1.5×-plus-adverse-tick costs;
3. a positive calendar-week bootstrap 95% lower bound;
4. at least 70% positive non-overlapping test folds;
5. no missing-exit imputations and no instrument or lot mismatches;
6. at least 100 resolved no-order forward-shadow plans spanning at least 26
   calendar weeks.

Equity strategies carry a parallel gate set including minimum trade count,
minimum expectancy, minimum HAC t-statistic of 2.0, minimum profit factor,
maximum drawdown, and a required improvement over the incumbent — so a
challenger cannot win merely by being the least bad option available.

There are also **stop terms**: once a strategy reaches paper operation, breaching
the rolling expectancy floor or drawdown limit requires halting, not retuning.

---

## 5. Primary workflows

### W1 — Research a candidate rule (the main workflow)

1. Build or refresh the point-in-time universe and history.
2. Define the candidate rule and its promotion thresholds **before** looking at
   results.
3. Run the causal event scan with matched time and direction controls.
4. Evaluate on the design sample only (2023–24). If it fails here, stop — later
   years are never opened.
5. If it passes, run nested walk-forward with cost stress.
6. Compute HAC significance and weekly block-bootstrap bounds.
7. Compare every result to the locked gates.
8. Record the verdict, the exact model and data provenance, and artefact hashes.

The critical property: **step 4 can terminate the workflow permanently**, and
several programmes have terminated there. Unused later years are a feature.

### W2 — Forward shadow accumulation

Runs one decision per session, marks open plans at executable quotes, and
resolves them conservatively. Requires 100 resolved plans over 26 weeks before
it can support any promotion. Currently at zero, and not authorised to begin,
because no historical rule has qualified.

### W3 — Daily autonomous cycle (dormant)

Evaluate → circuit-breaker check → incremental event mining → conditional
retrain → drift check. Skipped while in research mode.

### W4 — Live trading (blocked)

Would require, in order: a promoted strategy, `strategy.mode` change, `mode:
live`, `DHAN_LIVE_CONFIRM=YES`, a passing ML artefact, absence of the kill
switch, a valid reviewed NSE session, completed broker reconciliation, and SEBI
algo registration with a static IP. **None of the first-listed conditions is
met.**

---

## 6. Business rules summary

Rules that hold everywhere in the system, regardless of module:

| ID | Rule |
|---|---|
| BR-1 | Only completed candles may inform a decision |
| BR-2 | Entry occurs at the next reproducible bar open, never at the signal bar |
| BR-3 | An option position fixes an actual strike at entry and exits that same strike |
| BR-4 | A trade whose exit is unavailable is charged maximum loss, never dropped |
| BR-5 | Options may only be bought to open; selling to open is prohibited |
| BR-6 | Test data is not read unless training and validation both passed |
| BR-7 | Promotion thresholds are set before results are seen and are not renegotiated |
| BR-8 | Any safety component that is enabled but unavailable rejects the trade |
| BR-9 | A calendar year not reviewed against official circulars fails closed |
| BR-10 | Broker acknowledgement is not a fill |
| BR-11 | A failed protected order is never replaced with an unprotected one |
| BR-12 | A failed gate ends the enquiry; it does not start a re-tuning cycle |

---

## 7. Current functional state

**Everything that can produce evidence works. Everything that can lose money is
switched off.**

- Data, forecasting, research, shadow, and reporting capabilities are
  operational and have completed full-scale runs.
- Equity scanning and trading are inert at the strategy-mode gate.
- Option orders have no code path at all.
- Live equity orders are blocked by two independent configuration gates plus a
  calendar gate plus the kill switch.
- The full regression suite reports **133 tests, all passing** (verified
  2026-07-28).

The honest summary of outcomes: four research programmes, tens of thousands of
genuine events, and **zero promoted strategies**. The single positive point
estimate produced anywhere (Rs. 12,794 across 89 Kronos trades) failed five of
six gates and is statistically indistinguishable from noise.

---

## 8. Functional gaps and open items

These are stated as blockers, not as tasks to work around.

1. **No qualifying rule exists.** No candidate has 100+ out-of-sample trades with
   positive stressed returns.
2. **No positive weekly lower bound** has been achieved by any rule.
3. **No rule reaches 70% positive folds.**
4. **Spread and queue position are unmeasurable from history.** Dhan historical
   candles contain no bid/ask or queue data; this can only be established in
   forward shadow operation, which is not yet authorised.
5. **Sub-minute behaviour is unvalidated.** 1-minute and 15-minute OHLC cannot
   establish 30-second execution behaviour.
6. **Forward shadow record is empty** against a requirement of 100 resolved plans
   over 26 weeks.
7. **Broker reconciliation is not implemented.** Order, trade, and position
   reconciliation against partial fills does not exist, and live mode should not
   be enabled before it does.
8. **SEBI algo registration is outstanding** — a registered strategy ID and
   static IP are required before unattended retail API algo operation.
9. **Single-operator risk.** No second-person review exists in the promotion
   path; the gates are the only check.

---

## 9. Functional assessment

**Strengths.** The methodology is materially stronger than typical retail
systematic trading and stronger than a good deal of published practitioner work.
The placebo control design, the refusal to open later years after a design-sample
failure, the treatment of missing exits as maximum losses, the fail-closed
posture of every safety component, and the recording of rejected attempts as
first-class data are all choices that make it *harder* to produce a positive
result. That is the correct direction of bias for this problem.

**The main risk is not technical.** It is the accumulated pressure of four
negative programmes against a well-built platform. The temptation such a
situation creates is to loosen a gate, extend a horizon, or add a parameter until
something passes. The configuration-locked thresholds and the documented stop
terms exist precisely to resist that, and they have held so far.

**On the underlying finding.** Kronos's measured behaviour — slightly better than
chance on direction, worse than a constant on magnitude, worse than HAR on
volatility — is consistent across the calibration study and every downstream
P&L test. Four independent programmes failing is not four unlucky draws; it is a
coherent signal that this model, at this scale, on this universe, at these
horizons, does not carry a tradeable edge after retail costs. The platform's most
valuable output to date is that conclusion, established rigorously enough to be
trusted.
