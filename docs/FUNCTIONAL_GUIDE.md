# Functional Guide — What This System Does

**Audience:** you, as the trader/owner. No code, no maths. This explains what
the system does, why, what every trading term means, and how to read its output.

Companion: [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md) explains *how* it works
internally (AI/ML from zero).

---

# Part 1 — The idea in one page

You want to buy stocks on NSE that are about to go up, sell them for a profit,
and not lose money doing it. Two hard problems:

1. **Which stock, and when?** — the *signal* problem
2. **Is this particular signal actually worth taking?** — the *filter* problem

Most retail systems only solve #1 (an indicator says "buy") and skip #2. This
system does both:

```
        SIGNAL                          FILTER                    EXECUTION
  "RELIANCE looks             "Historically, signals          Buy 19 shares,
   like it's going     ───►    that look like THIS      ───►  stop-loss ₹1,265,
   up right now"               made money 63% of the          target ₹1,310
                               time, net of costs"
```

The signal comes from **Kronos** — an AI model trained on 12 billion candles
from 45 exchanges worldwide, which predicts what the next candles will look
like. The filter comes from a **second model that learns from your own trading
history** which signals are worth taking.

Everything is measured **net of costs** — brokerage, taxes, slippage — because
a strategy that's profitable before costs and unprofitable after is just a
donation to your broker.

---

# Part 2 — Trading vocabulary (every term used in this project)

### Price data

| Term | Meaning |
|---|---|
| **Candle** (or bar) | Price summary for a fixed period. A "15-minute candle" tells you where price opened, its highest point, lowest point, and where it closed during those 15 minutes. |
| **OHLCV** | The five numbers in each candle: **O**pen, **H**igh, **L**ow, **C**lose, **V**olume. |
| **Volume** | Number of shares traded during that candle. High volume = many people participating = the move is "real". Low volume = few participants = the move is fragile. |
| **Timeframe** | The length of each candle: 5-minute, 15-minute, 1-hour, 1-day, etc. The same stock looks different on each — a stock can be falling on the 5-minute chart while rising on the daily chart. |
| **Tick** | The smallest price increment. On NSE equity it's ₹0.05, so all our order prices are rounded to multiples of 0.05. |
| **LTP** | Last Traded Price — the most recent price a share changed hands at. |

### Levels and structure

| Term | Meaning |
|---|---|
| **Support** | A price level where buyers have repeatedly stepped in, stopping falls. Think of it as a floor. |
| **Resistance** | A price level where sellers have repeatedly stepped in, stopping rises. A ceiling. |
| **Pivot high** | A candle whose high is higher than the highs of the N candles on either side — a local peak. Our system uses N=5. |
| **Pivot low** | The mirror image — a local trough. |
| **Level clustering** | Several pivots near the same price (say ₹1,247, ₹1,249, ₹1,251) are really *one* level around ₹1,249. We merge pivots within 0.30% of each other into a single level. |
| **Touches** | How many pivots formed a level. A level touched 5 times is stronger evidence than one touched twice. |
| **Breakout** | Price closing decisively *above* a resistance level. The theory: the ceiling broke, so price can run higher. |

### Trades

| Term | Meaning |
|---|---|
| **Long** | Buying, expecting the price to rise. (This system only goes long — it never short-sells.) |
| **Entry** | The price at which you buy. |
| **Stop-loss (SL)** | A pre-set price where you sell at a loss to stop the bleeding. Non-negotiable — it defines your maximum loss per trade. |
| **Target** | The price at which you sell for a profit. |
| **Risk (1R)** | The rupees you lose if the stop-loss hits. Entry ₹1,280, SL ₹1,265 → risk = ₹15/share. **This is the unit everything is measured in.** |
| **R-multiple** | Profit or loss expressed in units of risk. Made ₹30/share on ₹15 risk = **+2R**. Lost the full stop = **−1R**. This makes a ₹200 stock and a ₹5,000 stock directly comparable. |
| **Reward:risk** | Target distance ÷ stop distance. Risking ₹15 to make ₹30 is 2:1. Our floor is 1.2:1 — anything less gets rejected. |
| **Intraday (MIS)** | Position must be closed the same day. Higher leverage, lower cost, forced exit at 3:20pm. |
| **Delivery (CNC)** | Shares actually enter your demat account; you can hold for days/months. Higher cost per trade, no forced exit. |
| **Position sizing** | How many shares to buy. Ours = capital-per-trade ÷ entry price, scaled by model confidence. |

### Costs — the silent killer

Every round trip (buy + sell) on NSE intraday costs roughly **0.07–0.10% of turnover**:

| Component | Rate |
|---|---|
| Brokerage (Dhan) | ₹20 or 0.03%, whichever is lower — *per order*, so twice per trade |
| STT (Securities Transaction Tax) | 0.025% on the **sell** side only |
| Exchange transaction charges | ~0.00297% |
| SEBI fees | 0.0001% |
| Stamp duty | 0.003% on the **buy** side only |
| GST | 18% on (brokerage + transaction charges) |
| **Slippage** | ~0.03% per side — the gap between the price you saw and the price you got |

For delivery (CNC) trades it's ~0.30% round trip (STT is 0.1% on both sides).

**Why this matters enormously:** if your average winning trade makes 0.5% and
costs are 0.1%, you just gave away 20% of your profit. If your edge is 0.07%
per trade and costs are 0.30%, you lose money *while being right*. This is
exactly what our tests found — see Part 6.

---

# Part 3 — What the system actually does, step by step

### Mode A: "Breakout" (the original strategy)

Every 5 minutes during market hours, for each stock in your watchlist:

**Step 1 — Fetch the data.** Download candles for 7 timeframes: 5min, 15min,
30min, 1hour, 2hour, 3hour, 1day. (Dhan only provides 5/15/60-min natively; the
system builds 30min, 2h and 3h itself by combining smaller candles, aligned to
the 9:15am market open.)

**Step 2 — Ask Kronos for a forecast on each timeframe.** The AI predicts the
next few candles. From each prediction we extract: "expected move = +0.4%".

**Step 3 — Count the votes.** A timeframe "votes bullish" if its predicted move
exceeds a minimum threshold. By default **all 7 timeframes must agree**. This is
deliberately strict — signals become rare, which is the point.

**Step 4 — Map the battlefield.** Find every pivot high/low over the last 300
candles across the 15min, 1hour and daily charts, cluster them into support and
resistance levels, and count touches.

**Step 5 — Look for a breakout.** On the 15-minute chart, did the last completed
candle close above a resistance level it was below 3 candles ago, *and* did it
do so on at least 1.5× normal volume? Volume confirmation separates real
breakouts from drift.

**Step 6 — Does Kronos agree the breakout holds?** The forecast must not dip
back below the broken level. This kills predicted fake-outs.

**Step 7 — Is the edge bigger than the costs?** The predicted move must exceed
2× the round-trip cost. If Kronos predicts +0.05% and trading costs 0.08%, the
trade is refused no matter how pretty the chart looks.

**Step 8 — Build the trade plan.** Entry = current price. Stop = 0.5% below the
broken level (if the level fails, the idea was wrong). Target = 2× risk above
entry, *clipped* if a resistance level sits in the way. Then the geometry check:
if the clipped target pays less than 1.2× the risk, **refuse the trade**.

**Step 9 — The ML filter.** The second model looks at ~44 measurements of the
current situation and outputs a probability: "signals like this have historically
made money 63% of the time, net of costs". If that's below the learned threshold,
the trade is rejected even though everything else passed.

**Step 10 — Size and execute.** Shares = capital ÷ price, scaled 0.5×–1.0× by how
far above the threshold the confidence sits. In paper mode it's logged; in live
mode it becomes a Dhan Super Order (entry + target + stop-loss as one order).

### Mode B: "Kronos" (pure AI, no breakout required)

Same forecasts, different decision rule. For each stock, convert each timeframe's
prediction into **volatility units** — a predicted +1% move means far more in a
calm stock than a wild one — then combine into a single score. Rank every stock
in the watchlist by that score and trade only the **top 2**. Stop-loss comes from
ATR (a volatility measure) instead of a level.

This is closer to how Kronos's creators actually use it: as a *ranking* tool
across many stocks, not a timing tool on one.

---

# Part 4 — The commands

| Command | What it does functionally |
|---|---|
| `main.py forecast RELIANCE 1h` | Shows you Kronos's actual predicted candles for one stock. Sanity check. |
| `main.py levels RELIANCE` | Prints detected support/resistance with touch counts. Compare against your own chart — if they match what you'd draw by hand, the detection works. |
| `main.py scan` | One full pass over the watchlist. Prints every step's reasoning and any signals. |
| `main.py trade` | The live loop — scans every 5 minutes during market hours and executes (paper or live). |
| `main.py backtest --days 365` | **The truth machine.** Replays a year of history, finds every signal the system *would* have taken, and records what actually happened next. |
| `main.py train` | Learns the filter model from those historical signals. |
| `main.py report` | Shows where the strategy works — by stock, by market condition, by time of day, by year. |
| `main.py health` | Scores your past trades against reality, checks whether live conditions have drifted from training conditions, and halts trading if things break down. |
| `main.py auto` | The daily self-improvement cycle: evaluate → mine new data → retrain if due → check health. |

---

# Part 5 — Reading the report (this is the important skill)

A report row looks like:

```
| symbol   | n  | base win | base EV | gated n | gated win | gated EV |
| INFY     | 80 | 48.8%    | -0.139R | 26      | 65.4%     | -0.002R  |
```

**How to read it:**
- **n = 80**: the strategy fired 80 times on INFY in the test period
- **base win 48.8%**: without the ML filter, 48.8% of those made money
- **base EV −0.139R**: on average each trade *lost* 0.139× your risk amount. If you risked ₹1,000 per trade, you lost ₹139 per trade on average
- **gated n = 26**: the ML filter approved only 26 of the 80
- **gated win 65.4%**: those 26 won 65% of the time — the filter genuinely helped
- **gated EV −0.002R**: but you *still* lost money on average (just barely)

**The single most important number is EV (expected value).** Win rate is
seductive and misleading — you can win 65% of the time and still go broke if
your losses are bigger than your wins. **Only EV tells you whether to trade.**

**Other things to check before believing anything:**

| Signal | Meaning |
|---|---|
| **p-value** | The probability this result is pure luck. Below 0.05 = probably real. Above = probably noise. Our first run showed p = 0.001 (real lift) but negative EV — so "real, and really unprofitable". |
| **(low n) flag** | Fewer than 30 trades in that cell. Ignore it entirely — 5 trades tells you nothing. |
| **Per-year stability** | If 2025 shows +0.2R and 2026 shows −0.3R, the "edge" isn't stable; it's an artifact of one period. |
| **Importance stability** | Whether the model relies on the same measurements each time it's retrained. Below 0.3 means it's fitting noise. |

---

# Part 6 — What we've actually found (real results, July 2026)

Three strategies tested on real Dhan data. All results **net of costs**:

| Test | Setup | Result | Verdict |
|---|---|---|---|
| Breakout, run 1 | 514 signals, 5 mega-caps, 1 year | Filter lifted win rate 47.8% → 60.3% (p=0.001), but EV stayed −0.25R | Edge was **fake** — the model had learned to detect our own broken trade geometry |
| Breakout, run 2 | 256 signals after fixing the geometry | 31.6% win, −0.33R, model AUC 0.47 | **No edge.** Nothing to learn. |
| Kronos intraday | 159 signals, 15-min decisions | 28.9% win, −0.44R, score↔outcome correlation +0.05 | **No edge** at intraday frequency |
| Kronos daily ranking | 31 stocks, weekly decisions, 1.4 years | RankIC +0.048 at 20-day holds, **t = 2.06 after correction** | **Weak but real ranking ability** — the first positive finding |
| … its profitability | same | Net profit flips sign depending on which week you rebalance | **Not yet money** |

**The single most valuable lesson:** in run 1 the system showed a statistically
significant improvement that was completely fake. The filter had learned to
recognise trades where our own target-setting logic was broken. It took
decomposing "why is win rate up but profit down?" to catch it. **A significant
result is not automatically a real result.**

**The second lesson:** Kronos's ranking ability (+0.048 correlation) is roughly
what its creators report. The model works about as advertised. It's just *too
small an edge to pay 0.30% in costs* at weekly turnover. The failure is
economic, not predictive — which is why longer holding periods are now being
tested.

---

# Part 7 — How the system protects you

| Protection | What it does |
|---|---|
| **Paper mode** (default) | Trades are logged to a file. Nothing reaches the market. Requires *two* separate switches to go live. |
| **Honesty guard** | If fewer than 150 historical examples exist, the ML filter refuses to run rather than pretend to know. |
| **Cost floor** | Rejects any trade whose predicted move doesn't clear 2× costs. |
| **Geometry floor** | Rejects any trade paying less than 1.2× its risk. |
| **Max positions** | Won't hold more than 3 at once; one trade per stock per day. |
| **Auto-halt** | Scores your real trades continuously; if the last 10 average worse than −0.30R, it writes a KILL_SWITCH file and stops trading **by itself**. |
| **Drift alarm** | If current market conditions no longer resemble what the model learned from, it halts and demands retraining. |
| **KILL_SWITCH** | Create a file named `KILL_SWITCH` in the project folder and all order placement stops instantly. Delete it to resume. |

---

# Part 8 — Honest limits

**What this system is:** a rigorous laboratory for testing whether a trading
idea has an edge, plus the machinery to trade it automatically if it does.

**What it is not:** a money printer. As of today, **no configuration tested has
shown a profitable edge net of costs.** The system's greatest value so far has
been telling you that clearly, in three days, for ₹499 — instead of you learning
it over six months of real losses.

**Before any live trading, all of these must be true:**
1. A backtest shows positive gated EV
2. With a p-value below 0.05
3. Stable across years, not driven by one lucky period
4. Confirmed by 2–4 weeks of paper trading matching backtest expectations
5. Dhan has registered your strategy ID (SEBI requirement for automated retail trading)

**Things that can still go wrong even then:** the market regime changes; the
edge was a statistical fluke that survived your checks; execution differs from
assumptions (slippage, partial fills); a bug in code you haven't stressed yet.
Start with position sizes where a total loss is annoying, not painful.

---

# Glossary (quick reference)

**ATR** — Average True Range. Typical candle size; a volatility measure. Used
for stop placement in Kronos mode.
**Backtest** — Replaying history to see what a strategy would have done.
**Base rate** — Performance without any filtering.
**Breakeven win rate** — Win rate needed to break even given your reward:risk.
At 1.2:1 after costs, roughly 45%.
**CNC** — Cash and Carry; delivery trades held overnight or longer.
**Drawdown** — Peak-to-trough decline in your account.
**EV (Expected Value)** — Average profit per trade. The number that matters.
**Gated** — Filtered by the ML model.
**MIS** — Margin Intraday Square-off; positions auto-close same day.
**Out-of-sample** — Tested on data the model never saw during learning. The only
results that count.
**Paper trading** — Simulated trading with real market data, no real money.
**p-value** — Probability the result happened by luck.
**R** — One unit of risk. See R-multiple above.
**RankIC** — How well predictions rank actual outcomes across many stocks.
**Regime** — The prevailing market character (calm / normal / volatile).
**Slippage** — Difference between expected and actual fill price.
**Super Order** — Dhan order type bundling entry, target and stop-loss together.
**Turnover** — How frequently you trade. High turnover multiplies costs.
