# Kronos × Dhan — Multi-Timeframe Breakout Trader (NSE)

Uses the [Kronos](https://github.com/shiyu-coder/Kronos) financial foundation model to
predict the next candles on **7 timeframes** (5m, 15m, 30m, 1h, 2h, 3h, 1d) for NSE
stocks via [DhanHQ v2 APIs](https://dhanhq.co/docs/v2/), and generates a BUY signal
only when:

1. **All timeframes match** — Kronos forecasts an up-move ≥ `min_edge_pct` on at least
   `min_agree` timeframes (default: all 7), and
2. **Resistance breakout** — the last closed candle of the trigger timeframe (15m)
   closes above a clustered pivot resistance level **with volume ≥ 1.5× average**, and
3. Kronos' trigger-TF forecast stays above the broken level (no fake-breakout dip).

Trades are **paper by default**. Live mode places a Dhan Super Order
(entry + target + stop-loss in one order).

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

## Going live (only after paper testing)

1. In `config.yaml`: `mode: live`
2. In `.env`: `DHAN_LIVE_CONFIRM=YES`

Both are required; otherwise everything stays on paper. Live entries are LIMIT Super
Orders with target + SL legs. If the Super Order API rejects, a plain LIMIT order is
tried and you must set the SL manually (the log warns you).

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
| `breakout` (default) | S/R breakout + volume, Kronos confirms on all 7 TFs | structure+cost filters around a weak-IC forecaster |
| `kronos` | **Kronos-primary**: vol-normalized multi-TF composite score + cross-sectional **top-k ranking**; ATR stop; no breakout needed | the Kronos paper itself monetizes forecasts as *ranking* signals (RankIC), not single-name timing — which tested as no-edge at retail scale (arXiv:2605.17724) |

Per timeframe the composite uses `exp_move / (ATR% × √pred_len)` — the forecast in
volatility units — weighted toward higher TFs, plus a direction-consensus check.
In `kronos` mode only the `top_k` best-scored watchlist names trade per scan.
Backtest each mode on your data and keep the one with the better report:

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
```

Results and findings are recorded in [LEARNINGS.md](LEARNINGS.md).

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
- **Honesty guards**: gate auto-disables under `ml.min_train_events`; report flags
  low-n cells, prints binomial p-values, per-year stability, fold-importance stability.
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

## Warnings

- **This is research/educational software, not financial advice.** Kronos is a
  probabilistic research model; past performance ≠ future results. Paper trade first,
  size small, expect losing trades.
- Requiring all 7 timeframes to agree makes signals **rare** — that is intentional.
  Loosen `min_agree` if you want more (lower-conviction) signals.
- NSE holidays aren't modeled in future timestamps (harmless for forecasting).
- A full scan of 5 symbols × 7 timeframes takes a few minutes on CPU; keep
  `poll_minutes` ≥ 5.
