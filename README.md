# Kronos × Dhan — Multi-Timeframe Breakout Trader (NSE)

> **New here? Start with the learning docs:**
> **[docs/FUNCTIONAL_GUIDE.md](docs/FUNCTIONAL_GUIDE.md)** — what the system does, in trading terms (no code, no maths).
> **[docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md)** — how it works, from zero AI/ML background; every term defined.
> Then [LEARNINGS.md](LEARNINGS.md) for what the real-data tests have actually shown.

Uses the [Kronos](https://github.com/shiyu-coder/Kronos) financial foundation model to
predict the next candles on **7 timeframes** (5m, 15m, 30m, 1h, 2h, 3h, 1d) for NSE
stocks via [DhanHQ v2 APIs](https://dhanhq.co/docs/v2/), and generates a BUY signal
only when:

1. **All timeframes match** — Kronos forecasts an up-move ≥ `min_edge_pct` on at least
   `min_agree` timeframes (default: all 7), and
2. **Resistance breakout** — the last closed candle of the trigger timeframe (15m)
   closes above a clustered pivot resistance level **with volume ≥ 1.5× average**, and
3. Kronos' trigger-TF forecast stays above the broken level (no fake-breakout dip).

The repository now starts in **research-only mode**. Equity scan, trade, and auto
commands are inert until a strategy passes the locked promotion terms. `mode: paper`
is still a second independent safety gate; changing it does not bypass the strategy
gate.

## How it works

```
Dhan v2 REST ──► candles: 5m/15m/60m/daily (native) + 30m/2h/3h (resampled, 09:15-anchored)
      │
      ├─► Kronos (NeoQuasar/Kronos-small) ──► next-candle forecasts per timeframe ──► bullish votes
      │
      ├─► Fractal pivots ──► clustered S/R levels (touch count = strength, merged from 15m/1h/1d)
      │
      └─► Breakout check on 15m: close > resistance + buffer, volume ≥ 1.5× avg20
                                  │
              all votes ✓ + breakout ✓ + Kronos confirm ✓
                                  │
                        TradeSignal (entry / SL below level / 2R target)
                                  │
                    paper_trades.json   or   Dhan Super Order (live)
```

- Dhan only serves 1/5/15/25/60-min intraday candles (90 days per call, chunked
  automatically), so 30m is resampled from 15m and 2h/3h from 60m, anchored to the
  09:15 IST open.
- Kronos gets OHLC + **volume** + amount (≈ close × volume) as input — volume is part
  of the prediction, and volume expansion independently confirms the breakout.
- Only fully **closed** candles are used (partial bars are dropped).

## Setup

```powershell
cd kronos-dhan-trader
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
git clone https://github.com/shiyu-coder/Kronos vendor/Kronos
copy .env.example .env    # then fill in your Dhan credentials
```

Get credentials at **dhan.co → My Profile → DhanHQ Trading APIs → Generate Access
Token** (tokens expire — regenerate when API calls return 401).

Kronos weights (~100 MB for Kronos-small) auto-download from Hugging Face on first run.
CPU works; CUDA GPU is faster. First scan is slow (model load + 7 timeframes × N symbols).

## Usage

```powershell
python main.py forecast RELIANCE 1h    # sanity-check: Kronos forecast for one TF
python main.py levels RELIANCE         # sanity-check: detected S/R levels
python main.py scan                    # one full scan of config.yaml symbols
python main.py trade                   # loop every poll_minutes during market hours
```

## Going live (disabled until a strategy is promoted)

Do not enable live execution merely by changing credentials or configuration.
Promotion requires the historical, cost-stress, and forward-shadow terms under
`strategy.selection` in `config.yaml`; broker reconciliation must also be complete.

If those requirements are eventually met, both `mode: live` in `config.yaml` and
`DHAN_LIVE_CONFIRM=YES` in `.env` are required. Live equity entries use LIMIT
Super Orders with target + SL legs. A rejected protected order now fails closed: the
system does **not** replace it with a naked order. Broker acknowledgement is not the
same as a fill; keep live mode disabled until order/trade/position reconciliation is
implemented and tested against partial fills.

## Tuning (config.yaml)

| Key | Meaning |
|---|---|
| `signals.min_agree` | how many of the 7 TFs must be bullish (7 = strict "all match") |
| `timeframes.*.min_edge_pct` | minimum forecast up-move per TF to count as bullish |
| `breakout.trigger_timeframe` | TF whose candle must break out (default 15m) |
| `breakout.volume_multiplier` | volume surge required vs 20-bar average |
| `levels.cluster_tol_pct` | how close pivots must be to merge into one level |
| `risk.capital_per_trade` | INR per trade → quantity |
| `kronos.sample_count` | forecast paths averaged (higher = steadier, slower) |

## Strategy modes: how Kronos is used

`strategy.mode` in config.yaml selects the engine:

| mode | trigger | research basis |
|---|---|---|
| `research` (default) | no scan or order route | fail-closed state while challengers are tested |
| `breakout` | S/R breakout + volume, Kronos confirms on all 7 TFs | rejected challenger; retained only for explicit research |
| `kronos` | **Kronos-primary**: vol-normalized multi-TF composite score + cross-sectional **top-k ranking**; ATR stop; no breakout needed | the Kronos paper itself monetizes forecasts as *ranking* signals (RankIC), not single-name timing — which tested as no-edge at retail scale (arXiv:2605.17724) |

Per timeframe the composite uses `exp_move / (ATR% × √pred_len)` — the forecast in
volatility units — weighted toward higher TFs, plus a direction-consensus check.
In `kronos` mode only the `top_k` best-scored watchlist names trade per scan.
Research mode requires an explicit candidate for backtests:

```powershell
python main.py backtest --mode breakout --days 365
python main.py backtest --mode kronos --days 120   # runs Kronos per decision - slower on CPU
python main.py train ; python main.py report
```

## Experiments

`experiments/` holds standalone research scripts that measure whether a signal
has any edge *before* strategy logic is layered on:

```powershell
.venv\Scripts\python -u experiments\daily_rank_ic.py   # Kronos daily RankIC across a 30-name universe
.venv\Scripts\python -u experiments\fno_universe_strategy_study.py
.venv\Scripts\python -u experiments\options_walkforward.py
.venv\Scripts\python -u experiments\options_nested_walkforward.py
.venv\Scripts\python -u experiments\evaluate_kronos_index_calibration.py --paths 2
.venv\Scripts\python -u experiments\options_kronos_long_premium.py --paths 2
```

The exact mover study uses official daily NSE F&O membership: 285 historical
symbols over 877 complete sessions, plus NIFTY and BANKNIFTY, without applying
today's membership to old dates. It uses causal returns and matched controls,
fixed-strike option reconstruction, point-in-time lot sizes, cost stress, HAC
statistics, weekly block bootstrap, and nested walk-forward selection. See
[STRATEGY_RESEARCH.md](STRATEGY_RESEARCH.md) and [OPTIONS_RESEARCH.md](OPTIONS_RESEARCH.md).

## Machine learning layer (backtest → learn → gate)

Design + research basis (2,680 recent papers surveyed): see [ML_DESIGN.md](ML_DESIGN.md).

```powershell
python main.py backtest --days 365   # mine historical breakout events (triple-barrier, net of NSE costs)
python main.py train                 # regimes + purged walk-forward GBM + calibration + report
python main.py report                # WHERE the strategy works: per-stock / per-regime / per-hour tables
python main.py scan                  # scans are now ML-gated automatically
```

- **Meta-labeling**: the model never predicts direction — it predicts P(this breakout
  signal makes money net of costs) and gates/sizes trades accordingly.
- **Honesty guards**: when ML is enabled, missing, stale-schema, negatively
  predictive, or net-unprofitable artifacts reject signals rather than bypassing the
  gate. Reports flag low-n cells and show per-year/fold stability.
- The report answers your two questions directly: *which stocks it works on*
  (per-symbol OOS table) and *what data it works with* (regime/time-of-day/feature
  importance tables).
- Retrain periodically (weekly/monthly): rerun `backtest` + `train` — or let
  `auto` do it (below).
- **Kill switch**: create a file named `KILL_SWITCH` in the project root to instantly
  halt all order placement; delete it to resume.

## Autonomous operation (self-improving daily loop)

```powershell
python main.py auto     # evaluate past trades -> mine new events -> retrain if due -> drift check
python main.py health   # scorecard + PSI drift check + circuit breaker, any time
```

- `auto` after each market close makes the model **grow with every day of data**.
- Every recorded trade is auto-scored against actual market data (triple-barrier);
  if rolling EV over the last `risk.auto_halt_trades` trades falls below
  `risk.auto_halt_ev`, the system writes KILL_SWITCH **itself**.
- Feature drift (PSI >= 0.25 vs training distribution) also auto-halts (`ml.on_drift`).
- Schedule (fully unattended — see ROADMAP.md for the SEBI algo-ID requirement):
  Task Scheduler -> `trade` at 09:10 and `auto` at 16:00 on weekdays.

## Options-implied probabilities (optional)

Set `options.enabled: true` for F&O symbols: the Dhan option chain (IV + greeks)
adds `opt_*` features — implied move, risk-neutral P(target reached) = N(d2),
put-call ratio, IV skew — and `options.min_p_target` can hard-reject breakouts
whose target the options market prices as unreachable. Non-F&O symbols degrade
gracefully (NaN features). See [ROADMAP.md](ROADMAP.md) for trading options
directly (bull call spreads on signals).

## Defined-risk options shadow engine

`options-scan` uses live Dhan data and Kronos on the NIFTY underlying during one
frozen daily decision window. It selects an expiry away from 0DTE, validates
actual option security IDs/lot/tick metadata, refreshes both legs through Dhan's
full-depth quote endpoint, rejects stale trades, and records a debit-spread
*paper plan* in SQLite:

```powershell
python main.py options-scan
python main.py options-mark
python main.py options-report
python experiments/options_shadow_session.py
```

There is intentionally no option-order route. The journal stores every scheduled
attempt, the exact config/model/cost revision, a maximum of one unresolved plan,
periodic executable bid/ask marks, and a conservative maximum-loss outcome if a
planned exit is missed.

Historical tests reconstruct fixed strikes across Dhan's `ATM +/- 10` rolling
series, use causal morning features, enter and exit at reproducible next-bar
opens, retain missing outcomes as maximum losses, and apply fee, cost-multiple,
adverse-tick, and calendar-week block-bootstrap stress. The corrected 2026
screen found **no eligible strategy** among directional debit/credit spreads,
straddles, and iron condors. The daily expiry-horizon Kronos shadow hypothesis
is a different rule and receives no validation credit from that historical
screen; it must earn its own locked forward sample. See
[OPTIONS_RESEARCH.md](OPTIONS_RESEARCH.md) for the corrected evidence, nested
walk-forward result, downloaded research, and promotion gates.

## Intraday F&O mover option-buyer research

The separate `option_mover` engine accumulates the top/bottom five point-in-time
F&O stock movers at 09:45 and hourly checkpoints, detects completed-candle
higher-low/lower-high, opening-retest, VWAP, and exhaustion setups, and
historically follows one fixed one-step-ITM long call or put. It never sells an
option to open and has no order route.

```powershell
python main.py option-mover-backtest --days 30
python main.py option-mover-backtest --days 30 --use-kronos
python main.py option-mover-train
```

The full underlying screen contains 79,389 genuine setup events plus matched
time and direction controls across all 285 historical symbols. No setup family
passed its locked development gate, so it was not allowed to trigger a massive
stock-option download or train a target-specific probability model. A separate
634-session NIFTY test of 12 pure option-buying rules also selected no rule in
any walk-forward fold. The final 634-session Kronos screen produced 89 OOS
long-option trades, but failed stability (4/10 positive stressed folds),
significance (daily HAC t=0.737), and weekly lower-bound (-0.0473R) gates.
Its locked verdict is `REJECT`. See
[the live-readiness report](docs/OPTION_MOVER_LIVE_READINESS.md) and
[the paper-to-rule matrix](papers/setups/SETUP_MATRIX.md).

## Warnings

- **This is research/educational software, not financial advice.** Kronos is a
  probabilistic research model; past performance ≠ future results. Paper trade first,
  size small, expect losing trades.
- Requiring all 7 timeframes to agree makes signals **rare** — that is intentional.
  Loosen `min_agree` if you want more (lower-conviction) signals.
- The options shadow path uses a reviewed 2026 NSE F&O calendar, including the
  February 1 special session, and fails closed for calendar years not yet
  reviewed. Refresh the calendar from official NSE circulars before each year.
- A full scan of 5 symbols × 7 timeframes takes a few minutes on CPU; keep
  `poll_minutes` ≥ 5.
