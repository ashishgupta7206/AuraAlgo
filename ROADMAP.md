# Roadmap — how this system improves from here

Companion to [ML_DESIGN.md](ML_DESIGN.md). Sources: the papers/ index (10k-scale
sweep across q-fin + ML categories, 5 years) and API/regulatory research (July 2026).

---

## 1. What was just added (v2 — autonomous layer)

| Capability | Module | Research basis |
|---|---|---|
| **Options-implied probabilities**: ATM IV, implied move, risk-neutral P(target reached) = N(d2), PCR, IV skew — as `opt_*` model features + optional hard gate | [options.py](kronos_dhan/options.py) | Option IV carries the most forward-looking volatility information (beats time-series models); delta/N(d2) ≈ market's own probability estimate |
| **Self-improving daily loop**: `auto` = evaluate trades → mine new events → retrain when due → drift check. The model grows with every day of data | `main.py auto` | Walk-forward retraining discipline (arXiv:2603.09219, 2512.12924) |
| **Concept-drift alarm**: PSI between training features and live signals; auto-halt at PSI ≥ 0.25 | [drift.py](kronos_dhan/ml/drift.py) | Validation-live divergence is the #1 killer of deployed systems (arXiv:2512.15732) |
| **Self-policing risk**: every past trade is auto-scored against what the market actually did; rolling EV below floor → KILL_SWITCH written automatically | [evaluator.py](kronos_dhan/evaluator.py) | Circuit-breaker/kill-switch defense-in-depth (arXiv:2603.09219) |

### Fully autonomous operation (no human in the loop)
```
Windows Task Scheduler:
  09:10  python main.py trade      (intraday scan/execute loop, ML-gated)
  16:00  python main.py auto       (learn from today, retrain if due, self-check)
```
```powershell
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /TN KronosTrade /ST 09:10 /TR "cmd /c cd /d %CD% && .venv\Scripts\python main.py trade"
schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI /TN KronosAuto  /ST 16:00 /TR "cmd /c cd /d %CD% && .venv\Scripts\python main.py auto"
```
Safety chain that replaces the human: honesty guards (won't gate on thin data) →
cost-aware edge floor → ML gate → drift alarm → rolling-EV circuit breaker →
KILL_SWITCH file. **Regulatory note (SEBI, Feb-2025 framework, fully in force
Apr-2026):** retail API algos need a broker-registered strategy ID and static IP;
Dhan handles registration — do this before live unattended trading.

## 2. API landscape (researched July 2026)

| Broker API | Cost | Candles | Options chain | Websocket | Verdict |
|---|---|---|---|---|---|
| **Dhan v2** (current) | **Free** | 5y intraday 1/5/15/25/60m + daily | **IV + full greeks** (1 req/3s) | 5 conns × 5000 instruments | **Keep as primary** — nothing free beats it |
| Zerodha Kite Connect | ₹2000/mo + ₹500 hist | 60d minute / long daily | chain via instruments (no greeks served) | Yes (binary, mature) | Only for ecosystem/reliability; pay for stability, not data |
| Upstox | Free (₹10/order promo) | Good | Chain + greeks | Yes | **Best free redundancy** if Dhan degrades |
| Fyers | Free | Deep minute history | Basic | Yes | Data-redundancy option |
| AngelOne SmartAPI | Free | OK | Basic | Yes | Fallback |
| TrueData / GlobalDataFeeds | ₹1-3k/mo | Tick-level | Full | Low-latency | Only if you later need tick data |

Recommendation implemented: **stay on Dhan**; the architecture keeps `DhanClient`
behind one interface so an `UpstoxClient` with the same 4 methods
(`intraday_history/daily_history/option_chain/place_order`) can be dropped in.
Also worth adding later: NSE bhavcopy (free EOD, includes delisted stocks) to kill
survivorship bias in symbol selection (arXiv:2603.19380).

## 3. Options as a tradeable asset class (next milestone)

Currently options *inform* equity breakout trades. To *trade* options:
1. **Bull call spreads on breakout signals** — defined risk (fits triple-barrier
   thinking), no SL leg needed, margin-friendly. Strike selection from the chain:
   buy ≈ATM, sell at the breakout target (the level structure gives the strikes).
2. **Probability framework carries over**: P(win) from the meta-model + P(ITM)
   from the chain give spread EV directly: `EV = p·max_profit − (1−p)·net_debit`.
3. Index options (NIFTY/BANKNIFTY weeklies) are the liquidity kings (70% of
   derivatives turnover) — but 0DTE-style trades need tick data and are where
   retail edges die fastest (arXiv:2512.15732). Stock options on breakout signals
   first; index options only after the equity edge is proven.
4. Needed plumbing (already half-built): scrip-master F&O resolution, lot sizes,
   spread order placement (two legs), Greeks-based risk (position vega/theta caps).

## 4. Improvement backlog (paper-ranked)

| Priority | Upgrade | Why / source |
|---|---|---|
| ★★★ | Run `backtest` on **2-3 years** of data per symbol and widen the watchlist to ~30 liquid F&O stocks — event count is the binding constraint on everything | every honest-null paper traces to n-too-small |
| ★★★ | **Combinatorial Purged CV** (CPCV) as a second validation pass — lower probability-of-backtest-overfitting than plain walk-forward | SSRN 4778909 |
| ★★ | **Kronos fine-tuning on NSE data** (`vendor/Kronos/finetune/`) once you have a GPU — the highest-ceiling upgrade in the stack | arXiv:2508.02739 |
| ★★ | Volatility-targeted sizing: scale capital by forecast vol so risk-per-trade is constant in ₹ terms | arXiv:2511.08571 |
| ★★ | Survivorship-free universe from NSE bhavcopy; re-run per-symbol tables | arXiv:2603.19380 |
| ★ | Order-flow imbalance features from the Dhan websocket 20-level depth — strongest short-horizon signal family on Indian index futures | arXiv:2507.22712 |
| ★ | TabPFN-style in-context learners as a second meta-model backend to ensemble with LightGBM | arXiv:2605.22892 |
| ★ | LLM as *ops analyst* (not signal generator — that fails, arXiv:2607.15414/2511.08608): daily natural-language health summary of report + drift + scorecard |
| ★ | **Nifty crash-tail overlay**: Bayesian GPD extreme-loss model conditioned on market state — scale exposure down when tail risk elevated | arXiv:2506.17549 |
| ✓ | Scheduled-retrain (not online) GBM pipeline under regime change — validated as the robust choice by the 12k sweep's top-ranked pipeline paper | arXiv:2301.00790 |
| ✗ | Deep RL execution, GAN data, LLM-signals, HFT — rejected; evidence says they burn accounts at this scale | arXiv:2512.15732 et al. |

## 5. The compounding loop (why this grows with data)

```
more trading days → more events mined (auto) → retrain (auto) → better calibration
      ↑                                                        ↓
live scorecard ← honest OOS report ← drift alarm ← tighter threshold/sizing
```
Every component that decides is retrained or re-validated automatically; every
component that could silently rot (features, EV, calibration) has a watchdog.
That is the "AI that improves daily" — not a bigger model, but a system whose
edge estimate is always as fresh as yesterday's close.
