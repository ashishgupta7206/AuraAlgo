# Technical Analysis — Kronos × Dhan Trading Research Platform

Document date: 2026-07-28
Scope: architecture, module design, algorithms, data engineering, and code-quality
assessment. Companion to [FUNCTIONAL_ANALYSIS.md](FUNCTIONAL_ANALYSIS.md), which
covers what the system does in trading terms.

---

## 1. System overview

| Property | Value |
|---|---|
| Language / runtime | Python 3, `from __future__ import annotations` throughout |
| Application code | ~11,200 lines across 38 modules in `kronos_dhan/` |
| Research scripts | ~6,340 lines across 24 scripts in `experiments/` |
| Tests | ~5,690 lines, **133 tests, all passing** (verified 2026-07-28) |
| Entry point | `main.py` — argparse CLI, 14 subcommands |
| Core dependencies | pandas, numpy, PyTorch 2.13.0+cpu, scikit-learn, LightGBM (optional), requests, PyYAML, pyarrow |
| Vendored | `vendor/Kronos` (pinned commit `67b630e6…`) |
| Persistence | Parquet (data/events), SQLite (shadow journal), JSON (trade journals), joblib (ML artefacts) |
| External services | Dhan HQ v2 REST, NSE bhavcopy archives, Hugging Face model hub |
| Platform | Windows-first, with POSIX file-locking fallbacks |

### 1.1 Architectural shape

The codebase is a **layered monolith with a research sidecar**. There is no
service boundary, no message bus, and no database server — appropriate for a
single-operator research platform where reproducibility matters far more than
scalability.

```
                      ┌──────────────────────────────┐
                      │        main.py (CLI)         │
                      └──────────────┬───────────────┘
             ┌───────────────────────┼───────────────────────┐
             ▼                       ▼                       ▼
    ┌────────────────┐      ┌────────────────┐      ┌────────────────┐
    │ EQUITY PATH    │      │ OPTIONS PATH   │      │ RESEARCH PATH  │
    │ signals        │      │ option_shadow  │      │ experiments/   │
    │ breakout       │      │ option_market  │      │ option_backtest│
    │ levels         │      │ option_mover   │      │ underlying_    │
    │ kronos_strategy│      │ option_kronos  │      │   study        │
    │ ml_gate        │      │ option_history │      │ backtest       │
    │ trader         │      │ option_costs   │      │ ml/*           │
    └───────┬────────┘      └───────┬────────┘      └───────┬────────┘
            └───────────────────────┼───────────────────────┘
                                    ▼
              ┌──────────────────────────────────────────┐
              │ SHARED FOUNDATION                        │
              │ dhan_client · data · instruments · config│
              │ kronos_model · costs · nse_calendar      │
              │ fno_history · mover_universe             │
              └──────────────────────────────────────────┘
```

The three vertical paths are genuinely independent. The options path shares no
signal logic with the equity path, which is why the equity strategy gate does not
accidentally govern the options research and vice versa — each has its own
explicit gate.

---

## 2. Module inventory

### 2.1 Foundation layer

| Module | Lines | Responsibility |
|---|---:|---|
| `config.py` | 30 | YAML load, `.env` merge, path roots |
| `dhan_client.py` | 464 | All broker REST I/O; chunking, throttling, retries |
| `data.py` | 172 | Timeframe fetch, resampling, session logic, partial-bar removal |
| `instruments.py` | 55 | Scrip-master download, symbol → security-ID resolution, 24h cache |
| `kronos_model.py` | 390 | Model load, forecasting, path distributions, batch inference |
| `costs.py` / `option_costs.py` | 54 / 58 | Equity and option statutory cost models |
| `nse_calendar.py` | 137 | Reviewed holiday/session calendar, fails closed on unreviewed years |
| `fno_history.py` | 502 | Point-in-time F&O universe from NSE bhavcopy |
| `mover_universe.py` | 145 | Checkpoint ranking, membership-by-session, watchlist accumulation |

### 2.2 Equity strategy layer

| Module | Lines | Responsibility |
|---|---:|---|
| `signals.py` | 366 | Two evaluation engines: breakout confluence and Kronos-primary |
| `levels.py` | 91 | Fractal pivots, cluster merging, nearest-level lookup |
| `breakout.py` | 64 | Breakout detection with volume confirmation |
| `kronos_strategy.py` | 106 | Volatility-normalised composite scoring, ATR trade plan |
| `ml_gate.py` | 151 | Live model gate with fail-closed honesty guards |
| `trader.py` | 262 | Execution, journalling, locking, kill switch, live gates |
| `evaluator.py` | 118 | Trade scoring, rolling expectancy, auto-halt |
| `backtest.py` | 417 | Event mining with triple-barrier labelling |
| `options.py` | 148 | Option-chain-implied features for equity signals |

### 2.3 Options layer

| Module | Lines | Responsibility |
|---|---:|---|
| `option_shadow.py` | 2,478 | Live decision engine, SQLite journal, validation chain, marking |
| `option_backtest.py` | 1,177 | Historical structure execution, statistics, walk-forward |
| `option_mover.py` | 769 | Setup detection, adaptive targets, long-option simulation |
| `option_market.py` | 709 | Instrument master, chain parsing, spread construction, repricing |
| `underlying_study.py` | 405 | Causal event generation, placebo construction, outcomes |
| `option_history.py` | 273 | Rolling-option panel with fixed-strike reconstruction |
| `option_kronos.py` | 168 | Kronos scenario features for option decisions |
| `adaptive_option_history.py` | 87 | Minimises API calls while preserving fixed strikes |

### 2.4 Machine-learning layer

| Module | Lines | Responsibility |
|---|---:|---|
| `ml/features.py` | 250 | ~40 features across 9 families |
| `ml/meta_model.py` | 229 | Purged walk-forward CV, calibration, threshold optimisation |
| `ml/option_meta_model.py` | 380 | Nested option probability model with uniqueness weighting |
| `ml/labeling.py` | 87 | Triple-barrier outcome labelling |
| `ml/regimes.py` | 86 | Gaussian-mixture volatility regimes |
| `ml/drift.py` | 63 | Population stability index monitoring |
| `ml/train.py` / `ml/reports.py` / `ml/artifacts.py` | 126 / 118 / 61 | Orchestration, reporting, versioned persistence |

---

## 3. Data engineering

### 3.1 Broker client design

`dhan_client.py` handles the awkward realities of the Dhan v2 API:

- **Chunking.** Intraday history is limited to roughly 90 days per call; the
  client transparently splits a requested range into 75-day chunks and
  reassembles.
- **Throttling.** Separate inter-request gaps for candle endpoints (0.35s) and
  quote endpoints (1.05s), reflecting different published rate limits.
- **Retry with backoff.** Rolling-option fetches retry up to five times with
  exponential backoff capped at 15 seconds.
- **Boundary defensiveness.** Dhan documents `toDate` as exclusive, but observed
  responses have sometimes included it. The client deliberately overlaps chunk
  boundaries and deduplicates afterwards, so neither server interpretation can
  create a missing day. This is a good example of the codebase's general posture:
  handle the ambiguity rather than assume a reading.

**Resolved API defect.** Dhan's generic v2 Annexure has historically listed a
zero-based expiry enum, but the `/charts/rollingoption` endpoint is one-based:
`1 = near`, `2 = next`, and `3 = far`.  Dhan support documents that endpoint
mapping, and a read-only probe confirmed that the server rejects `0` as a
missing `expiryCode`.  The historical planner, request stitching, client
validation, and regression tests therefore use the endpoint-specific one-based
mapping.  Historical smoke audits also bind the requested code to the
point-in-time NSE expiry selected for the event, so an API response cannot
silently validate the wrong contract month.

### 3.2 Timeframe construction

Native Dhan intervals are 1/5/15/25/60 minutes. The system derives 30m from 15m
and 2h/3h from 60m, resampling with an explicit 09:15 IST anchor so synthetic
bars align with real session boundaries rather than with midnight.

`drop_partial_last_bar` is applied on every fetch. This is the single most
important line of defence against look-ahead bias in the intraday path, and it
is centralised rather than repeated per call site.

### 3.3 Point-in-time universe reconstruction

`fno_history.py` handles two NSE bhavcopy schemas — the legacy format and the
UDiFF format effective 2024-07-08 — normalising both to a common frame.

The lot-size derivation is the most interesting piece of data engineering in the
codebase. Where a bhavcopy reports the board lot directly it is used. Where it
does not, the module:

1. computes an implied lot from turnover ÷ (contracts × close);
2. computes the greatest common divisor of all open-interest and OI-change values
   for that symbol;
3. accepts the GCD only if it agrees with the turnover-implied value within
   ±25%;
4. otherwise falls back to a rounded turnover inference;
5. **records which method was used** in a `lot_source` column.

That last step matters: the provenance of a derived value travels with the value.

### 3.4 Fixed-strike option reconstruction

This is the technical heart of the options research, and the place where most
retail option backtests are silently wrong.

Dhan serves option history as a **relative-moneyness series** — "ATM", "ATM+1",
"ATM−2" — which re-points to a different actual contract as spot moves. Treating
that series as a position produces a backtest that continuously switches
instruments in the direction of the move, which manufactures profit.

`RollingOptionPanel` solves this by separating two operations:

- `relative_bar(type, offset, ts)` — reads the relative bucket, used **only at
  entry** to select a contract;
- `fixed_strike_bar(type, strike, ts)` — searches *all* relative buckets at that
  timestamp for the specific actual strike, used at exit.

Two subtleties are handled explicitly. Adjacent buckets can duplicate a strike
during an ATM transition; the panel cross-checks that duplicate candles agree
within one tick (0.051) and **rejects the observation entirely if they disagree
materially**, rather than picking one arbitrarily. Where they agree, the most
liquid observation wins.

`adaptive_option_history.py` then works backwards from a chosen strike to
determine the minimum set of relative buckets that must be downloaded to follow
that contract across a two-session window — an API-cost optimisation that does
not compromise the fixed-strike guarantee, and which flags when a contract has
drifted outside the available window.

### 3.5 The missing-exit problem

When a large move pushes a contract beyond the rolling ATM window, the exit bar
is unavailable. Dropping those days would censor exactly the largest moves —
a subtle and severe bias.

`execute_historical_structure` instead:

- classifies the trade `MISSING_EXIT_MAX_LOSS` rather than discarding it;
- charges the full defined-risk maximum loss;
- reserves fees and slippage using European premium upper bounds (spot for a
  call, strike for a put) so the cost charge is conservative rather than absent.

It also distinguishes this from a legitimate **entry** failure: an unavailable
entry bar was observable *before* trading, so returning no trade there is a real
no-fill, not an outcome-dependent exclusion. The comments in the code state this
reasoning explicitly, which is worth noting — the non-obvious methodological
choices are documented where they are made.

The maximum-loss computation itself is derived from actual leg payoffs evaluated
at all strike breakpoints plus bounds, not inferred from whether the net premium
happened to be a debit or credit — correct even under asynchronous leg pricing.
A structure with net short call exposure raises rather than silently pricing
unbounded risk.

---

## 4. Modelling and algorithms

### 4.1 Kronos inference

`KronosForecaster` wraps the vendored model. Per forecast it returns expected
move (mean of predicted closes), terminal move (last predicted close), predicted
realised volatility (root-sum-square of predicted log returns), and predicted
range.

Reproducibility is treated as a first-class requirement: fixed seed, pinned
repository commit, pinned weight and tokenizer snapshots, recorded framework
version, and SHA-256 hashes of the output artefacts.

`forecast_distribution` retains independent sampled paths rather than the model's
internal average, exposing empirical quantiles — with a docstring stating plainly
that these are **not probabilities until coverage is calibrated out of sample**
and must never drive position size. That is the right guard rail, stated in the
right place.

The `y_timestamps` validation (correct length, unique, monotonic, strictly after
the context) prevents a caller from accidentally requesting a forecast whose
target timestamps overlap the context — a quiet look-ahead vector.

*Note: the `y_timestamps` validation block at `kronos_model.py:133-156` is
duplicated verbatim — the identical condition and raise appear twice in
succession. Harmless, but dead code worth removing.*

### 4.2 Composite scoring

The Kronos-primary engine's core formula:

```
norm_tf   = exp_move_pct / (ATR%_per_bar × √pred_len)
composite = Σ(weight_tf × norm_tf) / Σ(weight_tf)
consensus = fraction of timeframes agreeing on direction
```

Dividing by volatility over the forecast's own horizon makes a 5-minute forecast
and a daily forecast dimensionally comparable — effectively a forecast Sharpe
ratio. Weights rise with timeframe (5m = 0.5 up to 1d = 2.0). The design follows
the Kronos paper's own evidence that these forecasts monetise as cross-sectional
ranking signals rather than single-name timing, which is why the engine also
restricts trading to the top-*k* ranked names per scan.

### 4.3 Setup detection

`option_mover.detect_setup` implements a priority-ordered cascade over completed
5-minute bars: higher-low / lower-high structure, opening-range retest, opening
drive, VWAP continuation, VWAP reclaim/reject, and exhaustion reversal. All
thresholds are ATR-scaled rather than absolute, so the same rule behaves
consistently across instruments of different volatility.

Causality is enforced structurally: pivots use a wing of 2, meaning a pivot is
only eligible once two further bars have completed after it. There is no way for
the detector to "see" a pivot that would not yet have been confirmed in real time.

`detect_setups_session` provides a single-pass equivalent of repeatedly calling
the per-bar detector, and there is a regression test asserting that the fast path
matches the causal prefix-by-prefix path exactly — the correct way to optimise a
causal detector without weakening it.

### 4.4 Placebo construction

`underlying_study.py` generates three parallel event streams:

- **genuine events** — the setup fired;
- **time placebos** — same symbol, same eligibility window, no trigger, matched
  in time;
- **direction placebos** — same trigger, mirrored direction, with structural
  distance preserved.

Regression tests assert that direction placebos mirror structural distance and
that time placebos never precede watchlist eligibility. The near-exact counts in
the results (79,389 / 79,391 / 79,389) reflect genuinely matched construction
rather than approximate sampling.

### 4.5 Statistical machinery

`option_backtest.py` implements the inference layer directly:

- `hac_t_stat(values, lags=12)` — Newey-West corrected t-statistic on daily
  aggregated returns, accounting for heteroskedasticity and autocorrelation;
- `block_bootstrap_mean_lower_bound(...)` — calendar-week block resampling,
  preserving within-week dependence, returning a 95% lower bound;
- `stress_trades(trades, multiplier)` — cost re-application at 1.5× and 2×;
- `adverse_tick_stress(...)` — one additional adverse tick per leg, with correct
  per-structure leg counting;
- `performance_metrics(...)` — expectancy in R, profit factor, drawdown, counts;
- `chronological_splits` / `evaluate_grid` / `walk_forward_evaluate` — the nested
  expanding walk-forward driver.

The nested design is the key structural property: `walk_forward_evaluate` only
reads a test fold's P&L if a candidate first passed both the training and the
validation window of that fold. When no candidate qualifies, test P&L is never
computed at all — which is why the twelve-candidate long-premium result is a
genuine rejection rather than an ambiguous zero.

### 4.6 Machine-learning pipeline

**Meta-labelling, not direction prediction.** The model predicts P(this
already-generated signal is profitable net of costs).

- **Labelling**: triple-barrier (target, stop, time limit) with costs applied,
  and intraday backtests additionally terminating at session end.
- **Cross-validation**: purged walk-forward with a configurable embargo,
  preventing label overlap from leaking across the train/test boundary.
- **Regimes**: a Gaussian mixture over daily volatility features, producing
  calm/normal/volatile labels used as features and report dimensions.
- **Calibration**: predicted probabilities are calibrated, and the accept
  threshold is optimised against net-R expectancy subject to a minimum accept
  fraction — so the threshold cannot collapse to accepting three trades.
- **Uniqueness weighting** (option model): overlapping concurrent events are
  down-weighted so simultaneous correlated trades do not count as independent
  observations.
- **Drift**: PSI over the five worst features against the training reference,
  with an automatic kill-switch write at ≥ 0.25.

The gate's honesty guards (`ml_gate.py:74-101`) are checked at load time, not at
prediction time, and any failure sets `ready = False` with a printed reason. With
`fail_closed: true`, an unavailable gate returns `accept=False` with size 0.0.
The failure mode is refusal, not silent bypass.

---

## 5. Safety architecture

Safety is implemented in depth, with independent mechanisms at different layers.

| Layer | Mechanism | Effect |
|---|---|---|
| Strategy | `strategy.mode: research` | Scan/trade/auto return immediately |
| Configuration | `mode: paper` | No live orders |
| Environment | `DHAN_LIVE_CONFIRM` ≠ YES | Forces paper even if `mode: live` |
| Filesystem | `KILL_SWITCH` file | Halts orders mid-loop, no restart |
| Calendar | Reviewed session check at submit time | Blocks orders outside verified sessions |
| ML | Fail-closed gate | Rejects on missing/stale/underperforming artefact |
| Evaluator | Rolling-expectancy circuit breaker | System writes its own kill switch |
| Drift | PSI ≥ 0.25 | Automatic halt |
| Journal | Lock + atomic replace | Prevents corrupt or interleaved writes |
| Broker | No fallback on rejected protected order | Never converts to a naked position |
| Options | **No order route exists** | Structural, not configurational |

Two details deserve specific credit:

**Journal integrity.** `trader.py` uses a sidecar lock file with `msvcrt.locking`
on Windows and `fcntl.flock` on POSIX, plus write-to-temp → `fsync` →
`os.replace` for atomic replacement. A crash mid-write cannot leave a truncated
journal.

**The no-retry rule.** If the broker accepts an order but the journal write
fails, the code prints a critical warning and returns `False` **without
retrying** — because a retry without reconciliation could duplicate a live
position. Choosing a visible inconsistency over a possible double order is the
correct trade-off, and it is commented as such.

---

## 6. Persistence

| Store | Format | Contents |
|---|---|---|
| `data_cache/` | Parquet | Candles, rolling option panels, mined events, F&O history |
| `data_cache/nse_fno_bhavcopy/` | Raw archives | Downloaded bhavcopy files |
| Shadow journal | SQLite | Decisions, attempts, marks, plans, config hashes |
| `paper_trades.json` / `orders_log.json` | JSON array | Trade journals |
| `ml_artifacts/<timestamp>/` | joblib + markdown | Models, regimes, drift reference, reports; `LATEST` pointer |
| `logs/live_signals.jsonl` | JSONL | Feature vectors for drift monitoring |

Two design choices stand out. The **shadow journal records attempts separately
from decisions** — an attempt that produced no plan (stale quotes, outside
window, capacity reached) is retained as evidence, so the denominator of shadow
operation is honest. And **artefacts are timestamped directories with a `LATEST`
pointer**, giving cheap rollback and a real audit trail rather than an
overwritten model file.

Event files carry a `BACKTEST_SCHEMA_VERSION` (currently 2), and the ML gate
refuses to load an artefact trained on a schema older than its configured
minimum — preventing the classic failure of a model silently consuming
differently-shaped features after a refactor.

---

## 7. Testing

133 tests, ~5,690 lines. The distribution is informative:

| Area | Tests | Notes |
|---|---|---|
| `test_option_shadow.py` | 1,562 lines | Largest by far — validation chain, journal, marking |
| `test_option_market.py` | 422 lines | Chain parsing, spread construction, metadata |
| `test_option_backtest.py` | 381 lines | Execution, statistics, walk-forward |
| Safety-specific | — | `test_option_no_order_route.py`, `test_ml_gate_safety.py`, `test_trader_journal_safety.py`, `test_trader_session_gate.py`, `test_strategy_research_gate.py` |
| Causality-specific | — | `test_backtest_information_set.py`, `test_underlying_study.py`, `test_adaptive_option_history.py` |

The notable property is that **the negative guarantees are tested as
assertions**. "There is no option order route", "the ML gate fails closed", "the
research gate blocks scanning", "the backtest information set is causal" are
enforced by tests rather than by convention. A future refactor that reintroduced
an order path would fail CI. This is the correct way to make a safety property
durable.

Test weight correlates well with risk: the 2,478-line shadow engine has the
1,562-line test file; the foundation modules are thinner on both sides.

---

## 8. Code quality assessment

### 8.1 Strengths

**Comments explain reasoning, not mechanics.** The codebase consistently
documents *why* a non-obvious choice was made — why a missing exit is charged max
loss, why a boundary is overlapped, why a retry is not sent, why quantiles are
not probabilities. This is the hardest kind of documentation to write and the
most valuable to preserve.

**Fail-closed is the default everywhere.** Unreviewed calendar year, unavailable
ML artefact, unreadable journal, rejected protected order, unknown strategy mode —
every one of these refuses rather than proceeds.

**Validation is centralised.** `option_market.py` and `option_shadow.py` use
shared threshold validators (`_finite_threshold`, `_integer_threshold`,
`_spread_threshold`, `_integer_config`, `_finite_config`) with explicit bounds,
so a malformed configuration value fails at parse time with a named error rather
than propagating as a NaN.

**Provenance is pervasive.** Config hashes, engine revisions, calendar revisions,
cost-model snapshots, model commits, artefact SHA-256 hashes. A result can be
traced to the exact state that produced it.

**Type annotations and frozen dataclasses** are used consistently for domain
objects (`OptionContract`, `SetupEvent`, `HistoricalOptionBar`,
`OptionTradeResult`), giving immutability where value semantics matter.

### 8.2 Weaknesses and technical debt

**`option_shadow.py` is 2,478 lines and should be decomposed.** It currently
holds the journal (SQLite schema, six record/query methods), the validation
chain, the Kronos signal, quote refresh, the scan orchestrator, and the marking
engine. `run_shadow_scan` alone spans roughly 550 lines with deeply nested
closures (`finish`, `persist_decision`). Natural seams exist —
`shadow/journal.py`, `shadow/validation.py`, `shadow/marking.py`,
`shadow/scan.py` — and the existing test file is thorough enough to make the
split safe.

**Duplicated validation block** in `kronos_model.py:133-156`: the `y_timestamps`
check is written twice consecutively. Dead code; remove one copy.

**`experiments/` overlaps significantly with `kronos_dhan/`.** Twenty-four
scripts totalling 6,340 lines, several of which (`fno_universe_strategy_study.py`
at 803 lines, `evaluate_index_option_setups.py` at 480) contain logic that has
matured past the throwaway-script stage. Some are imported by `main.py`
(`experiments.option_mover_backtest`, `experiments.train_option_mover`), which
makes `experiments/` a de facto part of the application rather than a sidecar.
Promoted logic should move into `kronos_dhan/`.

**Root-directory clutter.** Twenty-plus `.log` files (`options_nested_v4.out.log`,
`options_shadow_session_v6.out.log`, `rank_ic_31sym_1.4y.log`, …) are versioned
by filename suffix in the project root. These should live under `logs/` or be
gitignored; the `_v2`/`_v3`/`_v4` naming is manual version control.

**Documentation is now sprawling and partly stale.** `README.md`,
`LEARNINGS.md`, `ML_DESIGN.md`, `ROADMAP.md`, `STRATEGY_RESEARCH.md`,
`OPTIONS_RESEARCH.md`, plus five files in `docs/`. `FUNCTIONAL_GUIDE.md` and
`TECHNICAL_GUIDE.md` predate the entire options programme (last touched
2026-07-28 07:31/07:34, before the 18:30 results). They now describe a system
whose centre of gravity has moved.

**Everything is uncommitted.** The working tree carries one commit
(`f4d5ad2 Baseline before options strategy work`) and roughly 60 modified or
untracked files representing the whole options research programme — including
~4,500 lines of new application code and ~4,000 lines of new tests. This is the
single largest operational risk in the repository right now: a substantial,
methodologically careful body of work exists only in the working tree.

**No CI configuration.** With 133 tests including safety-critical negative
assertions, there is nothing enforcing that they run on change.

**Sequential API fetching.** Panel construction loops serially over
(option_type × offset × chunk). With throttling this is correct but slow; the
existing Parquet cache mitigates re-runs. Not worth changing unless research
iteration speed becomes a bottleneck.

**Windows-coupled.** Backslash paths in docs, `msvcrt` locking, `.venv\Scripts`
invocations. The POSIX fallbacks exist in `trader.py`, but the platform has not
been exercised elsewhere.

### 8.3 What is deliberately *not* a weakness

Several properties that would be flags in a production trading system are
correct here:

- **No live order path for options** — structural safety, not an omission.
- **No reconciliation implementation** — correctly identified as a live-trading
  prerequisite and correctly used as a blocker rather than deferred silently.
- **Slow CPU inference** — reproducibility was chosen over speed; the seed and
  path count are pinned deliberately.
- **Rejected strategies retained in code** (`breakout` mode) — kept as documented
  challengers with their rejection recorded, which is better research hygiene
  than deleting them.

---

## 9. Prioritised recommendations

**P0 — do now**

1. **Commit the work.** Roughly 60 files of careful research code exist only in
   the working tree. Branch and commit in logical units (foundation → options
   infrastructure → research scripts → tests → docs).
2. **Add CI** running `pytest` on push, so the negative safety assertions cannot
   silently regress.

**P1 — near term**

3. Decompose `option_shadow.py` along the four existing seams; the test coverage
   makes this low-risk.
4. Move root `.log` files into `logs/` and gitignore them.
5. Remove the duplicated validation block in `kronos_model.py`.
6. Refresh or supersede `FUNCTIONAL_GUIDE.md` and `TECHNICAL_GUIDE.md`, which
   predate the options programme.

**P2 — when convenient**

7. Promote matured `experiments/` modules into `kronos_dhan/`, especially the two
   imported by `main.py`.
8. Add a coverage gate around the safety-critical modules specifically.
9. Consider a small `research/` package for the statistical primitives (HAC,
   block bootstrap, walk-forward), which are currently embedded in
   `option_backtest.py` but are generic and reusable.

---

## 10. Technical verdict

**Engineering quality is well above what the domain typically produces.** The
fixed-strike reconstruction, the missing-exit maximum-loss policy, the nested
walk-forward that refuses to open test data, the placebo construction with
matching tests, the fail-closed posture at every layer, and the treatment of
negative guarantees as testable assertions together represent a system built by
someone who understands that the expensive failure in this domain is a false
positive, not a bug.

The principal technical debts are organisational rather than architectural:
one oversized module, an uncommitted working tree, missing CI, and documentation
that has drifted behind the code. None of these compromise correctness; all are
straightforwardly addressable.

The most important technical observation is this: the platform's rigour is what
produced its negative results. A less careful implementation of the same ideas —
relative-moneyness series treated as positions, missing exits dropped, single
walk-forward, uncorrected t-statistics, no placebo controls — would very likely
have reported a profitable strategy from the same data. That it did not is the
system working exactly as designed.
