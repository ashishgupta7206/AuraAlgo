# ML System Design — Kronos × Dhan Breakout Trader

Goal: learn from historical data **when the strategy works** — which stocks, which
market conditions, which signal characteristics — and use that to gate/size live
trades. Grounded in a systematic survey of **2,680 arXiv q-fin papers from the last
24 months** (all abstracts triaged and scored: [papers/index.json](papers/index.json),
topic digest: [papers/DIGEST.md](papers/DIGEST.md), 57 top-ranked PDFs archived in
`papers/`, the most relevant ~20 read at methodology depth).

---

## 1. The 20 candidate ML approaches, evaluated

| # | Approach | Verdict | Reason |
|---|----------|---------|--------|
| 1 | **Meta-labeling**: classifier predicts P(win) of each strategy signal (López de Prado) | ✅ **KEEP (core)** | Industry standard for exactly our question — "when does my strategy work". Decouples direction (Kronos+breakout) from bet/no-bet. |
| 2 | **Triple-barrier labeling** (TP/SL/time barriers define win/loss) | ✅ **KEEP (core)** | Labels match how the trade is actually managed (SL below level, 2R target). |
| 3 | **Gradient-boosted trees** (LightGBM / sklearn HistGB) as meta-model | ✅ **KEEP (core)** | GBMs consistently beat deep nets on tabular financial features (multiple 2025-26 comparisons; arXiv:2605.17724 shows even LSTM ≈ coin-flip OOS at retail data scale). Handles NaN natively. |
| 4 | **Purged walk-forward CV with embargo** | ✅ **KEEP (core)** | Only honest validation for overlapping-label event data; plain k-fold leaks. (arXiv:2512.12924 protocol.) |
| 5 | **Regime detection — GMM** on vol/trend/volume features | ✅ **KEEP** | Answers "what kind of data it works with"; sklearn-native, stable. Regime = feature + report dimension. |
| 6 | Regime detection — HMM | ❌ Reject | Extra dep (hmmlearn), fit instability; transition dynamics add little for a trade filter. GMM covers it. |
| 7 | LSTM/GRU price prediction | ❌ Reject | Redundant with Kronos; empirically ≈ base rate OOS on single-instrument intraday data (arXiv:2605.17724). |
| 8 | Fine-tune Kronos on NSE data | ⏸ Defer | Highest ceiling, but needs GPU + weeks of validation. Repo's `finetune/` exists; revisit after the meta-layer proves the pipeline. |
| 9 | Deep RL (PPO/DQN) for trade decisions | ❌ Reject | Sample-inefficient, notorious backtest overfitting; unverifiable at our event count. |
| 10 | GAN/diffusion synthetic data augmentation | ❌ Reject | Adds model risk; unproven benefit for signal filtering. |
| 11 | News/social sentiment features | ❌ Reject (now) | No reliable free NSE feed via Dhan; scope creep. |
| 12 | Genetic/evolutionary strategy-parameter search | ❌ Reject | Classic overfitting machine (data-snooping; cf. arXiv:2607.20093 multiplicity findings). |
| 13 | Bayesian hyperparameter optimization (Optuna) | ⏸ Defer | GBM defaults fine at our scale; hook stays open via `ml.backend` config. |
| 14 | SVM / logistic on indicators | ❌ Reject | Dominated by GBMs on tabular data; logistic survives only as calibration map. |
| 15 | Random forest | 🔀 Merged | Available as fallback backend, not primary. |
| 16 | k-NN historical analog matching | ❌ Reject | Weak in high-dim noisy features; no calibrated probabilities. |
| 17 | **Per-symbol analytics** (which stocks it works on) | ✅ KEEP (reports) | Direct answer via per-symbol OOS win-rate/EV tables + symbol as model feature. |
| 18 | Online learning (river) for concept drift | ❌ Reject | Complexity; scheduled `train` re-runs are the pragmatic answer. |
| 19 | Stacked ensembles | ❌ Reject (now) | Marginal gain vs leak risk at our sample size. |
| 20 | **Isotonic probability calibration + EV-optimal threshold net of costs** | ✅ **KEEP (core)** | Raw GBM scores aren't probabilities; calibrating to the *decision loss under frictions* cuts realized loss >30% (arXiv:2601.07852). Threshold chosen by maximizing net-of-cost EV, not accuracy. |

Bonus adopted: **fractional-Kelly-style sizing** from calibrated edge (capped; arXiv:2508.16598 supports fractional over full Kelly) and **fold-stability diagnostics** (feature-importance instability across folds = noise-fitting red flag, arXiv:2605.17724).

## 2. Final architecture (approaches 1+2+3+4+20, with 5+17 as context)

```
                        ┌─────────────────────────────────────────────┐
                        │ BACKTEST ENGINE (backtest.py)               │
 Dhan history ─────────►│ replay trigger-TF bars → breakout events    │
 (all TFs, cached)      │ (same level/breakout code as live)          │
                        │ triple-barrier outcome per event, NET of    │
                        │ NSE costs (brokerage/STT/slippage model)    │
                        └──────────────┬──────────────────────────────┘
                                       │ events dataset (parquet)
                                       ▼
      ┌────────────────────────────────────────────────────────────┐
      │ ML PIPELINE (ml/)                                          │
      │ features.py  ~40 leak-safe features @ event time           │
      │ regimes.py   GMM(3) on daily vol/trend/volume + VVG-style  │
      │              gap/opening features (arXiv:2605.11423)       │
      │ meta_model.py GBM + purged walk-forward CV + isotonic      │
      │              calibration + EV-optimal threshold            │
      │ reports.py   per-stock / per-regime / per-TOD tables,      │
      │              feature importance + fold stability, honesty  │
      │              guards (min-n, binomial p-value)              │
      │ artifacts.py versioned save/load (ml_artifacts/<ts>/)      │
      └──────────────┬─────────────────────────────────────────────┘
                     │ latest artifact
                     ▼
      LIVE (signals.py): votes ✓ + breakout ✓ + Kronos ✓
                     → MLGate: p_win = calibrated_model(features)
                     → trade only if p_win ≥ threshold; size by edge
```

### Design rules (from the literature, non-negotiable)
1. **Never predict direction with the meta-model** — only P(success | signal). Direction stays with Kronos + breakout structure.
2. **Information-set discipline**: every feature computed strictly from bars ≤ event bar; barrier outcomes strictly after. CV purges training events whose barrier window overlaps the test window, plus embargo.
3. **Costs inside the labels**: net R = gross R − round-trip costs (₹20+₹20 Dhan intraday brokerage, STT 0.025% sell, ~0.0032% exchange+SEBI, 0.003% stamp, 18% GST on brokerage+txn, plus slippage bps). A "win" that dies to costs is a loss (arXiv:2607.20093).
4. **Calibrate, then threshold on EV** — maximize mean net R of accepted trades on out-of-fold predictions, with a minimum-acceptance floor to avoid tiny-sample corner solutions.
5. **Honesty guards**: report n per cell, binomial p-value of gated-vs-base win rate, fold-stability score; refuse to enable the live gate if trained on < `min_train_events`.

### Extensibility seams
- `FEATURES` registry dict in features.py — add a feature = add one function.
- `MetaModel` backend enum (`lightgbm`/`histgb`) — swap models in one place.
- Artifacts are versioned directories; `latest` pointer file; schema in metadata.json.
- Kronos forecasts can be injected as features (`ml.use_kronos_in_backtest`) — the
  bridge to approach #8 (fine-tuning) later.

## 3. Key papers used (all in `papers/`)

- Kronos foundation model — arXiv:2508.02739 (zero-shot K-line forecasting, RankIC +93% vs TSFMs)
- LSTM vs GBM intraday, honest null result — arXiv:2605.17724
- Retail signal failure net of costs — arXiv:2607.20093
- Rigorous walk-forward validation framework — arXiv:2512.12924
- Volatility-Volume-Gap regime classifier — arXiv:2605.11423
- Utility-weighted calibration under frictions — arXiv:2601.07852
- Kelly/VIX hybrid position sizing — arXiv:2508.16598
- Plus 147 more indexed with abstracts in papers/index.json

## 4. Addendum — changes forced by the full 2,680-paper sweep

| Finding | Source | Change made |
|---|---|---|
| On **Indian equities (NIFTY)**, classical learners stay stable while LLM predictors degrade; ex-post calibration essential | arXiv:2511.08608 | Confirms GBM + isotonic calibration; no LLM signal component |
| 14 OHLCV intraday signal families ALL fail cost+t-stat+sample gates on 5m futures | arXiv:2605.04004 | Report enforces per-**year** stability table + min-30-trades + p-value gates before trusting any cell |
| Stock-specific **drift regimes** (fraction of up-days in trailing window) unlock conditional predictability | arXiv:2511.12490 | New features: `d_pct_up_63`, `d_pct_up_20` |
| Cost-aware execution filter (forecast magnitude must exceed cost threshold) restores profitability | arXiv:2606.00060 | Live gate: trigger-TF Kronos expected move must exceed `cost_floor_mult ×` round-trip cost % |
| Survivorship bias overstates Indian small-cap backtests by ~4.9 pp/yr | arXiv:2603.19380 | Documented caveat: stick to liquid large caps; per-symbol stats are conditional on the current watchlist |
| Defense-in-depth: circuit breakers / kill switch, parameter plateaus over optima | arXiv:2603.09219 | `KILL_SWITCH` file halts live trading instantly; daily trade cap; EV threshold has min-acceptance floor |
| Edge concentrates in specific (often low-vol) regimes; turnover control critical | arXiv:2606.09478 | Regime-conditional report tables; cooldown bars; per-day trade cap |
| Triple-barrier labeling improves risk-adjusted results on noisy data | arXiv:2411.12753 | Already core — kept |
| Foundation models ≠ uniform win over simple benchmarks | arXiv:2607.05291 | Kronos treated as a ranking feature/vote, never a sole oracle |

Web sources: [meta-labeling overview](https://hudsonthames.org/does-meta-labeling-add-to-signal-efficacy-triple-barrier-method/),
[triple-barrier method](https://www.newsletter.quantreo.com/p/the-triple-barrier-labeling-of-marco),
[purged CV](https://en.wikipedia.org/wiki/Purged_cross-validation),
[GBM vs LSTM comparisons](https://stefan-jansen.github.io/machine-learning-for-trading/12_gradient_boosting_machines/),
[GMM regime detection](https://medium.com/lseg-developer-community/market-regime-detection-using-statistical-and-ml-based-approaches-b4c27e7efc8b),
[calibration before Kelly](https://www.atlaspeakresearch.com/report/07bf72).
