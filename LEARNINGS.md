# Learnings — Kronos × Dhan Trading System

Everything this project has established so far, in one place. Companion docs:
[ML_DESIGN.md](ML_DESIGN.md) (architecture + 20-way analysis),
[ROADMAP.md](ROADMAP.md) (ranked backlog), [README.md](README.md) (how to run),
`papers/` (12,365-paper index, DIGEST.md, 90 PDFs).

## 1. From the literature (12,365 papers triaged, ~25 read deeply)

1. **Meta-labeling, not direction prediction.** ML should predict "will my
   signal's trade make money", never raw direction — direction prediction from
   OHLCV at retail data scale is repeatedly shown to be ≈ coin-flip OOS.
2. **Costs decide everything.** Most published "edges" die at realistic Indian
   frictions (~0.07–0.1% round trip + slippage). Labels and thresholds must be
   net-of-cost from the start.
3. **GBMs beat deep nets on tabular finance features** — including on NIFTY
   data specifically. LLMs as signal generators underperform classical
   learners. Kronos-class foundation models are *ranking* signals (small ICs
   that monetize through breadth), not single-name oracles.
4. **Validation is the product**: purged walk-forward + embargo, per-year
   stability, fold-importance stability, binomial p-values, min-n guards.
   A system that can't prove its edge must refuse to trade it.
5. **Regime-dependence is the norm** — edges concentrate in specific months/
   vol states; report performance conditionally, never as one number.
6. **Defense-in-depth for autonomy**: kill-switch file, rolling-EV circuit
   breaker, PSI drift alarm, scheduled retraining. Complexity without new
   information *increases* fragility (deep-RL/HFT post-mortems).
7. India-specific: survivorship bias overstates small-cap backtests ~4.9 pp/yr;
   SEBI (Feb-2025 framework) requires broker-registered strategy IDs + static
   IP for unattended retail API algos.

## 2. From the first real-data runs (July 2026, 5 mega-caps, 1 year, 15m trigger)

1. **Run 1 (514 events): a fake edge.** ML gate lifted win rate 47.8%→60.3%
   (p=0.001) but EV stayed negative — the model had learned to detect our own
   broken trade geometry (targets clipped to nearby resistance while risk
   stayed 1R → average win only ~0.5R). Lesson: *a significant lift can be an
   artifact; always decompose EV into win rate × payoff.*
2. **Geometry fix** (`risk.min_reward_risk: 1.2`): wins now pay +1.43R vs
   losses −1.14R. Payoff structure is healthy.
3. **Run 2 (256 clean events): no edge.** Win rate 31.6% vs ~44.5% breakeven;
   AUC 0.47 (nothing to learn); all three pre-registered regime cuts
   (uptrend / drift regime / ATR expansion) negative in every cell. Plain
   breakout+volume on RELIANCE/TCS/HDFCBANK/INFY/SBIN nets ≈ −0.33R/trade.
   This *matches* the falsification literature. The honesty guards correctly
   refused to bless it.
4. **Interesting anomalies** (hypotheses, not conclusions): breakouts did
   *worse* in already-uptrending stocks (exhaustion effect); edge was strongly
   month-dependent (Jul-2026: 52% win, +0.28R; May-2026: 17%, −0.75R);
   INFY was the only near-breakeven symbol.
5. Mega-caps are the most efficient stocks in India — the hardest place to
   find retail edge. Widening to liquid mid-cap F&O names is a structural
   improvement regardless of strategy.

## 3a. FINAL VERDICT on zero-shot Kronos (2026-07-28, definitive run)

31 names × **193 weekly decisions × 5 years (2022-06 → 2026-04)**, horizons
5/10/20/40/60 days, Newey-West corrected for overlapping windows:

| hold | RankIC | t (NW) | long-top5 excess | t (NW) | net/yr after costs |
|---|---|---|---|---|---|
| 5d | +0.0215 | +1.42 | +0.160% | +1.29 | −7.0% |
| 10d | +0.0175 | +1.02 | +0.336% | +1.97 | +0.9% |
| 20d | +0.0242 | +1.12 | +0.408% | +1.51 | **+1.4%** |
| 40d | +0.0198 | +0.58 | +0.343% | +0.73 | +0.3% |
| 60d | +0.0185 | +0.51 | +0.266% | +0.46 | −0.1% |

**The replication test that decided it:**

| Sample | 20d IC | t (NW) |
|---|---|---|
| 1.4 years (68 decisions) | +0.0479 | **+2.22** |
| 5 years (193 decisions) | +0.0242 | **+1.12** |

The apparently-significant finding **halved and lost significance** on 3× the
data. Classic regression-to-the-mean of a lucky subsample. Note also that the
"monotonic IC increase with horizon" seen in the small sample **disappeared** —
the true IC is flat at ~+0.02 across all horizons.

**Conclusion: zero-shot Kronos on NSE large-caps has a real but tiny ranking
signal (~IC 0.02) that is neither statistically significant nor economically
tradeable.** Best-case net +1.4%/yr is below a fixed deposit, before market
impact, and measured against an equal-weight universe that isn't itself a
tradeable benchmark. **This closes the zero-shot Kronos question.**

Methodological lesson worth more than the result: *always test whether a
finding replicates on more data before acting on it.* One extra hour of compute
prevented building a strategy on a coin flip.

## 3b. Kronos daily-ranking test (2026-07-28) — the informative failure

18-name universe, 71 weekly decisions, 5-day horizon, zero-shot Kronos-small:

| Metric | Result | Read |
|---|---|---|
| Mean RankIC | **+0.0194** (t = 0.65) | right sign, indistinguishable from 0 |
| IC > 0 | 52% of weeks | coin flip |
| Top5−Bottom5 | +0.19%/week (t = 0.90) | not significant |
| Long top-5 excess | +0.066%/week gross → **−0.234%/week net** | costs dominate |

**The key insight**: +0.019 is roughly the RankIC the Kronos paper itself
reports (~0.025). Kronos may be working exactly as advertised — the failure is
*economic*, not predictive. An IC that small cannot pay a 0.30% CNC round trip
at weekly rotation. This reframes everything: the question is no longer "does
Kronos predict?" but "**is there any holding period / cost structure where an
IC of ~0.02 pays?**" (longer holds amortize the same round-trip cost over more
return). That multi-horizon test (5/10/20-day holds, 30-name universe) is the
current experiment.

Corollary: at IC ≈ 0.02, published foundation-model results and retail
economics are separated by transaction costs, not model quality. Any strategy
built on Kronos must be low-turnover, or use a much larger universe where the
tiny edge diversifies.

## 3. The Kronos verdict (2026-07-27 night)

Kronos-primary backtest (180 days, 5 mega-caps, 15m decisions, 3-TF composite):
**159 events, 28.9% win, −0.44R — no edge.** kr_score↔outcome correlation
+0.05 ≈ zero. Payoffs healthy (wins +1.70R / losses −1.31R); the forecasts
simply can't pick intraday winners. Replicates arXiv:2605.17724's null.

**Both core hypotheses are now honestly falsified at 15-minute frequency on
mega-caps.** What remains genuinely untested, in order of promise:

1. **Daily-frequency Kronos ranking** — the Kronos paper's own evaluation
   regime is daily RankIC across many names, not intraday timing. A fair test:
   daily decisions, CNC multi-day holds (wider barriers → costs shrink vs
   risk), ~30-name universe, 2–3 years of data. Cheap to run.
2. **Wider/mid-cap universe** for any strategy — mega-caps are India's most
   efficient stocks; the falsification may not generalize down-cap.
3. **Kronos fine-tuning on NSE data** (GPU needed) — highest ceiling.
4. Options-implied features (built, tested, unevaluated on real events).

## 4. Operational learnings

- Dhan Data API (₹499/mo) covers everything used: 5y intraday candles, daily,
  option chain with IV+greeks. Token: 24h validity unless generated longer —
  regenerate via web.dhan.co → profile → DhanHQ Trading APIs.
- The Chrome extension **blocks credentials from reaching the assistant**;
  working pattern: in-page JS decodes clientId from the JWT and downloads a
  ready .env directly browser→disk (never through the model's context).
- **Dhan daily-endpoint bug (found 2026-07-28)**: `/charts/historical` returns
  `DH-905 Input_Exception` for a subset of perfectly valid NSE symbols
  (WIPRO 3787, TITAN 3506, BAJFINANCE 317, ULTRACEMCO, HCLTECH, ADANIPORTS…) —
  IDs verified against BOTH the compact and detailed scrip masters, and every
  payload variant (int/str id, expiryCode, oi, datetime ranges, short ranges,
  old ranges) is rejected. The **intraday endpoint serves the same symbols
  fine**, so `DhanClient.daily_history` now falls back to 60m→daily
  aggregation on DH-905. Without this, ~44% of a large-cap universe silently
  vanishes from any daily-frequency study.
- pandas 3.x needs explicit `pyarrow` install for parquet (CSV fallback works).
- Dhan native intervals are 1/5/15/25/60m only → 30m/2h/3h resampled locally,
  anchored 09:15 IST; 2h/3h grids include a short 15:15 stub bar by design.
- Kronos-small runs fine on CPU for live scans; historical Kronos backtests
  are compute-bound (hours) — run detached overnight.
