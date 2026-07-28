# Technical Guide — How It Works, From Zero

**Audience:** you, assuming **no prior AI/ML experience whatsoever**. Every term
is defined the first time it appears. Read top to bottom; each part builds on
the last.

Companion: [FUNCTIONAL_GUIDE.md](FUNCTIONAL_GUIDE.md) covers what the system
does in trading terms.

---

# PART 1 — Machine learning from absolute zero

## 1.1 What "a model" actually is

A **model** is a function: numbers go in, a number comes out.

```
        INPUT                    MODEL                 OUTPUT
   [vol_ratio = 2.3,
    rsi = 61,           ───►   f(inputs)     ───►    0.63
    atr_ratio = 1.4,                                (63% chance
    ... 41 more]                                    this trade wins)
```

That's it. The mystique around AI is really about *how the function's internal
numbers get chosen*, not about the function being magic.

**Traditional programming:** you write the rules.
```python
if volume > 1.5 * average and close > resistance:
    buy()
```
You decided "1.5". You decided volume matters. If you're wrong, the code is wrong.

**Machine learning:** you provide examples of inputs and correct outputs, and an
algorithm finds the rules.
```
Here are 514 past trades, each with 44 measurements and whether it won.
→ algorithm figures out which combinations of measurements predict winning.
```

The output isn't a rule you wrote — it's a set of numbers (the model's
**parameters**) discovered from data.

## 1.2 The core vocabulary

| Term | Definition | In this project |
|---|---|---|
| **Feature** | One input measurement. Also called a variable or predictor. | `vol_ratio` = this candle's volume ÷ 20-candle average |
| **Feature vector** | All features for one example, as a list of numbers. | The 44 measurements describing one signal |
| **Label** (or target) | The correct answer you want to predict. | `1` if the trade made money net of costs, `0` if not |
| **Example** (or sample, observation, row) | One feature vector + its label. | One historical breakout signal and its outcome |
| **Dataset** | All your examples. | `data_cache/events.parquet` — 256 rows × 44 features |
| **Training** (or fitting) | The process of adjusting a model's internal numbers so its outputs match the labels. | `main.py train` |
| **Inference** (or prediction) | Using the trained model on new data. | The live gate scoring today's signal |
| **Parameters** (or weights) | The internal numbers the model learned. | Kronos has ~25 million; our filter model has thousands |
| **Hyperparameters** | Settings *you* choose that control how learning happens (not learned from data). | `learning_rate: 0.03`, `num_leaves: 31` |

## 1.3 Supervised learning — the paradigm we use

**Supervised learning** = learning from labeled examples (you supervise it by
providing correct answers).

Two flavours:
- **Classification** — predict a category. *"Will this trade win: yes or no?"* ← **what we do**
- **Regression** — predict a number. *"How much will this stock move?"* ← what Kronos does

Two other paradigms, for context:
- **Unsupervised learning** — find structure with no labels. We use this for
  market regimes (Part 4.6): nobody labels days as "calm" or "volatile"; the
  algorithm discovers the groupings itself.
- **Reinforcement learning** — an agent learns by trial and error with rewards.
  We deliberately *don't* use this (see FUNCTIONAL Part 6 / ML_DESIGN.md — it
  overfits catastrophically at retail data scale).

## 1.4 The fundamental problem: overfitting

This is the single most important concept in the entire project.

**Memorising ≠ learning.** Give a model enough freedom and it will memorise your
training data perfectly — including the random noise — and then fail completely
on new data.

An analogy: a student who memorises the answers to last year's exam paper scores
100% on that paper and fails this year's exam. They learned the *answers*, not
the *subject*.

```
Training data performance:  95% accurate   ← memorised
New data performance:       48% accurate   ← useless (coin flip)
                            ^^^^^^^^^^^^
                         this is the only number that matters
```

**In finance this is lethal**, because financial data is mostly noise. Price
moves are ~95% randomness and ~5% signal (if you're lucky). A powerful model
happily memorises the 95%.

**Defences** (all implemented in this project):
1. **Hold-out testing** — never judge a model on data it trained on
2. **Cross-validation** — test on multiple hold-out periods (Part 4.4)
3. **Regularisation** — mathematically penalise complexity (`reg_lambda: 1.0`)
4. **Limited capacity** — small models can't memorise much (`num_leaves: 31`)
5. **Honesty guards** — refuse to trade if evidence is thin

---

# PART 2 — The two AI models in this system

## 2.1 Kronos — a "foundation model" for candles

### What a neural network is

A **neural network** is a model built from layers of simple units. Each unit
takes numbers, multiplies them by learned weights, adds them up, and applies a
simple non-linear function. Stack enough layers and the network can approximate
extremely complex relationships.

**Deep learning** just means "a neural network with many layers".

### What a transformer is

The **transformer** is a neural network architecture invented in 2017 that
powers ChatGPT, Claude, and now financial models like Kronos.

Its key mechanism is **attention**: when processing item #500 in a sequence, the
model can directly "look at" items #1, #47, #200 — whichever are relevant —
instead of only remembering a compressed summary of what came before. Older
architectures (RNN, LSTM) had to pass information along step by step, forgetting
long-range details.

For text: predicting the next word can attend to a name mentioned 200 words ago.
For candles: predicting the next candle can attend to a similar volatility spike
50 candles back.

### What "autoregressive" means

The model predicts the next item, then feeds that prediction back in to predict
the one after, and so on:

```
[candle 1..400] → predict candle 401
[candle 1..401] → predict candle 402      ← 401 was itself predicted
[candle 1..402] → predict candle 403
```

Same as how ChatGPT writes text one word at a time. Note the implication:
**errors compound**. The 6th predicted candle is far less reliable than the 1st.

### What a "token" and "tokenizer" are

Transformers work on discrete symbols, not continuous numbers. A **tokenizer**
converts raw input into a vocabulary of discrete **tokens**.

- Language models: text → word-pieces. `"trading"` → `["trad", "ing"]`
- **Kronos**: each candle's OHLCV → discrete tokens, via a learned compression
  scheme (the `NeoQuasar/Kronos-Tokenizer-base` you downloaded)

So Kronos literally treats market history as a *language* — candles are its
words, and it learned the grammar of markets by reading billions of them.

### What "pre-training" and "foundation model" mean

**Pre-training** = training once, at huge expense, on a massive general dataset.
Kronos was pre-trained on **12 billion candles from 45 exchanges**.

A **foundation model** is such a pre-trained model, intended to be reused for
many tasks rather than trained from scratch per task.

**Zero-shot** = using it on a new task with no additional training. When we point
Kronos at RELIANCE, it has never specifically studied RELIANCE — it applies
general patterns learned from world markets. That's zero-shot, and it's what
we've been testing.

**Fine-tuning** = continuing training on your specific data (NSE stocks) to
specialise it. Requires a GPU; on our roadmap, not done yet.

### How we actually call it

```python
predictor = KronosPredictor(model, tokenizer, max_context=512)
pred_df = predictor.predict(
    df=x_df,              # last 400 candles: open, high, low, close, volume, amount
    x_timestamp=...,      # their timestamps (model uses hour/weekday/month)
    y_timestamp=...,      # timestamps we want predictions for
    pred_len=4,           # how many candles ahead
    T=1.0,                # temperature
    top_p=0.9,            # nucleus sampling
    sample_count=3,       # generate 3 futures, average them
)
```

| Parameter | What it does |
|---|---|
| **max_context = 512** | Maximum candles the model can attend to. Its memory limit. |
| **T (temperature)** | Randomness. `T=0` → always the most likely next token (deterministic, repetitive). `T=1` → sample naturally. `T>1` → wilder. We use 1.0. |
| **top_p = 0.9** | *Nucleus sampling*: only consider the most likely options whose probabilities sum to 90%; ignore the improbable tail. Prevents bizarre outputs. |
| **sample_count = 3** | The model is *probabilistic* — run it 3 times, get 3 different futures. Averaging reduces noise. This is why we set it to 1 for backtests (3× faster) but 3 for live. |

**Critical consequence:** Kronos is not deterministic. Two identical calls give
slightly different answers. That's not a bug — markets are uncertain, and the
model represents that honestly.

### What we extract from the forecast

We don't trade the predicted candles directly. We compress them into one number:

```python
exp_move_pct = (predicted_closes.mean() / last_actual_close - 1) * 100
```

"Kronos expects this stock to be 0.91% higher on average over the next 4 hours."

## 2.2 LightGBM — the filter model

Completely different family of algorithm. No neural networks here.

### Decision trees

A **decision tree** is a flowchart of yes/no questions:

```
              is vol_ratio > 1.8?
               /              \
            yes                no
            /                    \
   is rsi < 70?              predict: 35% win
     /        \
   yes         no
   /             \
 65% win      42% win
```

Each split is chosen by the algorithm to best separate winners from losers.
Trees are interpretable but individually weak and prone to overfitting.

### Boosting

**Boosting** builds many small trees *sequentially*, where each new tree corrects
the errors of the previous ones:

```
Tree 1: rough guess              → still wrong on many examples
Tree 2: focuses on those errors  → fixes some
Tree 3: focuses on remaining     → fixes more
... 400 trees ...
Final prediction = sum of all trees' contributions
```

**Gradient boosting** is the mathematically principled version (each tree fits
the *gradient* of the loss function — the direction of steepest improvement).

**LightGBM** is Microsoft's fast implementation. Also available in this project:
`HistGradientBoostingClassifier` from scikit-learn (`backend: histgb`).

### Why GBM and not deep learning?

Because the research is unambiguous on this point (see ML_DESIGN.md and the
papers/ index): for **tabular data** — rows and columns of engineered features,
as opposed to images, text or raw sequences — gradient-boosted trees consistently
match or beat neural networks, especially with only hundreds or thousands of
examples. One paper we read (arXiv:2605.17724) tested an LSTM against gradient
boosting on intraday futures and found both were at coin-flip level, with the
LSTM no better.

We have 256 examples. A neural network would memorise them instantly.

### Our hyperparameters, explained

```python
LGBMClassifier(
    n_estimators=400,      # build 400 trees
    learning_rate=0.03,    # each tree contributes only 3% — slow, careful learning
    num_leaves=31,         # each tree has at most 31 leaves (capacity limit)
    min_child_samples=20,  # never make a split affecting fewer than 20 examples
    subsample=0.9,         # each tree sees a random 90% of rows (adds robustness)
    colsample_bytree=0.8,  # each tree sees a random 80% of features
    reg_lambda=1.0,        # penalty on large weights (regularisation)
)
```

Every one of these fights overfitting. `learning_rate` and `n_estimators` trade
off against each other: low rate + many trees = careful, generalisable learning.

---

# PART 3 — Why financial ML is uniquely hard

Standard ML tutorials assume your data is IID — **independent and identically
distributed** (each example unrelated to the others, all drawn from the same
underlying process). **Financial data violates both**, in five specific ways:

## 3.1 Look-ahead bias (data leakage)

**Leakage** = your model accidentally sees information from the future.

The classic error:
```python
df["sma20"] = df["close"].rolling(20).mean()     # fine
df["is_high"] = df["close"] > df["close"].max()  # BUG: .max() over the whole series,
                                                 # including the future
```

A leaked model shows fantastic backtest results and loses money live — the most
expensive bug in quantitative finance.

**Our defence, "information-set discipline"**: every feature is computed from a
DataFrame slice that *ends* at the decision candle:
```python
ctx = FeatureContext(
    df=df.iloc[: i + 1],                                    # up to and including now
    daily=df_1d[df_1d.index.normalize() < t.normalize()],   # strictly before today
)
```
Even our support/resistance levels respect this: a pivot needs 5 candles on
either side to be confirmed, so `_confirmed_pivots()` records it as *known* only
5 candles after it forms — never at the moment it formed.

## 3.2 Non-stationarity

The market changes. A pattern that worked in 2024 may not work in 2026 — not
because you overfit, but because the world genuinely changed (new participants,
new regulations, different volatility regime).

**Consequences:** models must be retrained (`main.py auto`), and you must *watch*
for the change (drift detection, Part 4.7).

## 3.3 Overlapping labels

If a trade opened Monday can stay open until Thursday, and another opened
Tuesday, their outcomes overlap in time and share market moves. They are **not
independent examples**.

This breaks standard cross-validation and inflates statistical significance.
Both problems are addressed in Part 4.4 and Part 5.7.

## 3.4 Low signal-to-noise

In image recognition a cat is unambiguously a cat — near-perfect accuracy is
possible. In markets, a genuinely excellent model might get 55% accuracy. An IC
(correlation between prediction and outcome) of **0.05 is considered good**.

This means: small effects, huge sample requirements, and constant risk of
mistaking noise for signal.

## 3.5 Costs and the multiple-testing trap

Two extra ways to fool yourself:
- **Costs**: a strategy profitable before costs is often unprofitable after.
  We embed costs *in the labels themselves* (Part 4.3).
- **Multiple testing**: test 20 strategies and one will look great by chance
  (p<0.05 means 1 in 20 by definition). This is **data snooping**. Every
  additional variant you try silently weakens your evidence.

---

# PART 4 — Our ML design, piece by piece

## 4.1 Meta-labeling — the central idea

The naive approach is to predict direction: "will the price go up?" The research
consensus (and our own tests) is that this fails on OHLCV data at retail scale.

**Meta-labeling** (from Marcos López de Prado) splits the problem:

```
PRIMARY MODEL  (Kronos + breakout rules)  →  decides DIRECTION and WHEN
SECONDARY MODEL (LightGBM)                →  decides WHETHER TO ACT and HOW BIG
```

The secondary model never predicts up or down. It answers a strictly easier,
better-posed question: *"given this signal exists, will acting on it make money?"*

Why easier: the primary model has already filtered to a specific situation. The
secondary model only needs to distinguish good instances of that situation from
bad ones — a much narrower problem than forecasting the market.

## 4.2 The triple-barrier method — creating labels

To train a filter you need labels: did each historical signal make money? But
"make money" depends on how the trade is managed. The **triple-barrier method**
labels each signal by simulating exactly how you'd actually manage it:

```
price
  │                    ┌──────────────── upper barrier (target) = +2R  → label 1
  │        ╱╲    ╱╲   │
  │  ╱╲  ╱   ╲  ╱  ╲ ╱
  │─┼──┼─────────────────────────────── entry
  │                    │
  │                    └──────────────── lower barrier (stop) = −1R    → label 0
  │
  └──────────────────────────────────────► time
     entry                          vertical barrier (max 75 candles)
                                    → exit at market, label by P&L
```

Whichever barrier is touched first determines the outcome. Implemented in
[ml/labeling.py](../kronos_dhan/ml/labeling.py).

**Two deliberate design choices:**
1. **Ambiguity resolves pessimistically.** If a single candle's range touches
   both the stop and the target, we don't know the order within that candle, so
   we assume the **loss**. Optimistic assumptions here are how backtests lie.
2. **Costs are inside the label.** `net_r = gross_r − cost_r`. A trade that hit
   its target but couldn't cover brokerage + STT + slippage is labeled a **loss**.
   The model therefore learns "profitable net of frictions", not "went up".

## 4.3 Feature engineering

**Feature engineering** = converting raw data into measurements a model can use.
It's usually where most of the value in tabular ML comes from.

Our ~44 features ([ml/features.py](../kronos_dhan/ml/features.py)), grouped:

| Group | Examples | Intuition |
|---|---|---|
| Returns | `ret_1`, `ret_3`, `ret_6`, `ret_12` | recent momentum at several lags |
| Momentum/trend | `rsi_14`, `dist_sma20_pct`, `sma20_slope_pct` | is it extended? trending? |
| Volatility | `natr_14`, `atr_ratio`, `bb_width_pct`, `range_compression` | calm or wild? expanding or contracting? |
| Volume | `vol_ratio`, `vol_z`, `vol_trend` | is participation unusual? |
| Candle shape | `body_frac`, `close_pos`, `bar_range_pct` | did it close strong or fade? |
| Level geometry | `level_touches`, `break_excess_pct`, `reward_risk` | how good is the setup structurally? |
| Session | `mins_since_open`, `tod_sin`, `tod_cos`, `gap_open_pct` | time-of-day effects |
| Higher timeframe | `htf_ret_5`, `htf_rsi_14` | does the bigger picture agree? |
| Daily context | `d_ret_20`, `d_natr_14`, `d_pct_up_63` | multi-week regime |
| Regime | `regime_id`, `regime_p_volatile` | market state (Part 4.6) |

Two techniques worth understanding:

**Cyclical encoding.** Time-of-day can't be a raw number: 15:15 and 09:15 are
adjacent in market terms but 6 hours apart numerically. So we encode the angle
on a circle:
```python
tod_sin = sin(2π × fraction_of_session)
tod_cos = cos(2π × fraction_of_session)
```
Now "end of day" and "start of day" sit close together, as they should.

**Normalisation by volatility.** A predicted +1% move means very different things
in a calm stock versus a volatile one. In Kronos mode we divide by expected
volatility to make stocks comparable:
```python
norm = exp_move_pct / (atr_pct × sqrt(pred_len))
```
This is effectively a *forecast Sharpe ratio* — return per unit of risk.

## 4.4 Purged walk-forward cross-validation

**Cross-validation (CV)** = splitting data into training and testing portions
multiple times, to estimate performance on unseen data more reliably.

**Standard k-fold CV shuffles randomly — and is catastrophically wrong for
time series**, because it trains on the future to predict the past.

**Walk-forward CV** respects time:
```
Fold 1: train [────────]  test [──]
Fold 2: train [──────────────]  test [──]
Fold 3: train [────────────────────]  test [──]
                                   ↑ always train on the past only
```

**Purging** removes training examples whose outcome window overlaps the test
period (remember Part 3.3 — a trade opened before the test block may still be
open during it, leaking information):
```python
train_mask = (times < t0 - embargo) & (end_times < t0)
#                                      ^^^^^^^^^^^^^^^ purge overlapping outcomes
```

**Embargo** adds a further gap (1 day here) because market conditions are
autocorrelated across adjacent days.

Implemented in `purged_walk_forward_splits()` in
[ml/meta_model.py](../kronos_dhan/ml/meta_model.py).

**Out-of-fold (OOF) predictions** are the predictions each fold makes on its own
test block. Stitched together, they give you an honest estimate for every
example — every prediction made by a model that never saw that example.

## 4.5 Probability calibration

A model's raw output is a score between 0 and 1. **It is not automatically a
probability.** A model might output 0.8 for trades that actually win 60% of the
time — well-ranked, but badly scaled.

This matters because we make **decisions** with the number: comparing to a
threshold, sizing positions. Bad scaling → bad decisions.

**Isotonic regression** fixes it: a non-parametric monotonic function mapping raw
scores to true frequencies, fitted on out-of-fold predictions.

```
raw 0.80 → calibrated 0.61   (of trades scored 0.80, 61% actually won)
```

"Monotonic" = order is preserved (higher raw score always maps to higher
probability); only the scale is corrected.

**Brier score** measures calibration quality: mean squared error between
predicted probability and actual 0/1 outcome. Lower is better; ours was 0.239.

## 4.6 Regime detection — unsupervised learning

Nobody labels market days as "calm" or "volatile", so we can't use supervised
learning. Instead we use **clustering**: an algorithm that finds natural groups.

**Gaussian Mixture Model (GMM)** assumes the data is a mixture of several
bell-curve-shaped (Gaussian) clusters and finds them via **expectation-
maximisation** — repeatedly (a) assigning points to clusters, (b) recomputing
cluster shapes, until stable.

We feed it 4 daily measurements (20-day volatility, 20-day return, volume ratio,
average high-low range), ask for 3 clusters, and sort them by volatility so the
IDs are stable across retrains: calm / normal / volatile.

Output is a **soft assignment** — probabilities, not hard labels: "72% calm, 25%
normal, 3% volatile". Those probabilities become model features.

## 4.7 Drift detection — PSI

A model trained on one market becomes invalid if conditions change materially
(Part 3.2). **Population Stability Index (PSI)** compares the distribution of a
feature during training against its distribution now:

```
PSI = Σ (p_train − p_live) × ln(p_train / p_live)
```
over histogram buckets. Standard interpretation:

| PSI | Meaning | Our action |
|---|---|---|
| < 0.10 | stable | continue |
| 0.10–0.25 | moderate shift | warn |
| ≥ 0.25 | significant drift | **auto-halt, demand retraining** |

Implemented in [ml/drift.py](../kronos_dhan/ml/drift.py), checked by
`main.py health`.

## 4.8 Threshold selection — optimising the decision, not the accuracy

Most tutorials pick a 0.5 threshold, or optimise accuracy. **Both are wrong for
trading.** We choose the threshold that maximises **expected net R** over
out-of-fold predictions:

```python
for t in np.arange(0.30, 0.71, 0.01):
    accepted = calibrated_prob >= t
    if accepted.sum() < min_n:   # floor prevents "accept 3 trades, look amazing"
        continue
    ev = net_r[accepted].mean()  # ← the objective is MONEY, not accuracy
```

This directly implements the research finding that models should be optimised
for the decision they inform, under real frictions — not for statistical fit.

---

# PART 5 — Every metric, explained

## 5.1 Accuracy, and why we ignore it
Fraction of correct predictions. **Misleading with imbalanced data**: if 70% of
trades lose, a model that says "never trade" is 70% accurate and useless.

## 5.2 AUC (Area Under the ROC Curve)
Measures **ranking ability**, independent of threshold. Interpretation: the
probability that a randomly chosen winner is scored higher than a randomly chosen
loser.

| AUC | Meaning |
|---|---|
| 0.50 | pure chance — no information |
| 0.55–0.60 | weak but potentially useful in finance |
| 0.60–0.70 | good for financial data |
| > 0.80 | be suspicious — likely leakage (our synthetic test hit 0.84 *by design*) |

Our real results: 0.61 (run 1 — but that edge was an artifact), 0.47 (run 2 —
worse than chance = nothing to learn).

## 5.3 Brier score
Mean squared error of probabilities. Measures calibration, not just ranking.
Lower = better.

## 5.4 Expected Value (EV) in R
Average net R per trade. **The number that decides whether to trade.**

```
EV = (win_rate × avg_win_R) − (loss_rate × avg_loss_R)
```
Worked example from our run 1:
```
0.603 × 0.5R − 0.397 × 1.0R = +0.30 − 0.40 = −0.10R  ← losing, despite 60% wins
```
This is precisely how a 60% win rate can bankrupt you, and why we added the
`min_reward_risk` floor.

## 5.5 p-value
The probability of seeing a result at least this good **if the strategy actually
had no edge**. Small p = unlikely to be luck.

- p = 0.001 → about 1 in 1000 chance of being luck
- p = 0.34 → about 1 in 3 — meaningless

**Two traps:** (1) statistical significance ≠ profitability (our run 1: p=0.001
*and* unprofitable); (2) test many variants and p-values become unreliable
(multiple testing, Part 3.5).

## 5.6 t-statistic
How many standard errors a mean sits from zero: `t = mean / (std / √n)`.
Roughly, |t| > 2 corresponds to p < 0.05. Used for our RankIC results.

## 5.7 Newey-West correction — and why it mattered here
Standard t-stats assume independent observations. Our 20-day returns sampled
every 5 days **overlap**, so consecutive observations are correlated, which
**inflates t**. Newey-West adjusts the standard error for that autocorrelation.

Real example from this project:
```
naive t = +2.24   ("significant!")
Newey-West t = +2.06   (still holds — the finding survived)
excess-return NW t = +1.70   (does NOT survive — not significant)
```
Without this correction we'd have declared a tradeable edge that isn't there.

## 5.8 IC and RankIC
**Information Coefficient** = correlation between predictions and outcomes.
**RankIC** uses Spearman (rank) correlation — it only cares about ordering, which
is what matters for picking the best stocks and is robust to outliers.

Finance reality check: IC of 0.02–0.05 is *typical for real signals*. Kronos's
paper reports ~0.025; we measured +0.048 at 20-day horizons. **Tiny numbers can
be real — but must clear costs to be tradeable.**

---

# PART 6 — Code architecture

## 6.1 Data flow

```
Dhan REST API
     │
     ├── dhan_client.py ......... HTTP, rate limiting, DH-905 fallback
     ├── instruments.py ......... symbol → securityId (scrip master, cached)
     │
     ▼
data.py .......... 7 timeframes; resample 30m/2h/3h; drop partial candles
     │
     ├──────────────► kronos_model.py ...... Kronos wrapper → Forecast objects
     │                       │
     │                       ├─► kronos_strategy.py ... vol-normalised composite (mode B)
     │                       │
     ├──► levels.py .......... fractal pivots → clustered S/R
     │        │
     │        └─► breakout.py .. breakout + volume confirmation (mode A)
     │
     ▼
signals.py ....... orchestrates a decision; builds the trade plan
     │      │
     │      ├─► costs.py ........ NSE cost model
     │      ├─► options.py ...... IV, N(d2) probabilities (optional)
     │      └─► ml_gate.py ...... loads artifact, scores, sizes
     │
     ▼
trader.py ........ paper log or Dhan Super Order; KILL_SWITCH check

BACKTEST/TRAINING PATH (same signal code, replayed over history):
backtest.py → ml/labeling.py → ml/features.py → ml/train.py
            → ml/meta_model.py (CV + calibration) → ml/regimes.py
            → ml/reports.py → ml/artifacts.py (versioned save)

MONITORING:
evaluator.py (score real trades, auto-halt) + ml/drift.py (PSI)
```

## 6.2 Module reference

| File | Responsibility | Key thing to know |
|---|---|---|
| `dhan_client.py` | All API calls | Rate-limits itself; falls back to 60m→daily aggregation when Dhan's daily endpoint returns DH-905 |
| `data.py` | Timeframe assembly | Resampling is anchored to 09:15 IST; partial (still-forming) candles are always dropped |
| `levels.py` | Support/resistance | Fractal pivots → greedy 1-D clustering by percentage distance |
| `breakout.py` | Trigger detection | Requires the level to have been *unbroken* N bars ago — prevents stale signals |
| `kronos_model.py` | AI forecasting | Lazy-loads the model on first use; returns a `Forecast` dataclass |
| `kronos_strategy.py` | Mode B scoring | Volatility-normalised composite + consensus |
| `signals.py` | Decision orchestration | Two entry points: `evaluate_symbol` (breakout), `evaluate_symbol_kronos` |
| `costs.py` | Frictions | Used in labels *and* the live cost floor — same numbers both places |
| `backtest.py` | Event mining | Uses the same level/breakout code as live, with confirmed-pivot timing discipline |
| `ml/labeling.py` | Triple barrier | Pessimistic on ambiguity; net-of-cost labels |
| `ml/features.py` | Feature extraction | One registry (`FEATURES`) shared by backtest, training and live — impossible for them to disagree |
| `ml/meta_model.py` | The filter model | Purged CV + isotonic calibration + EV threshold |
| `ml/regimes.py` | Market states | GMM, canonically ordered by volatility |
| `ml/reports.py` | Analytics | Honest tables with n, p-values, low-n flags |
| `ml/artifacts.py` | Model storage | Timestamped folders + `LATEST` pointer |
| `ml/drift.py` | PSI monitoring | Training distribution vs live |
| `ml_gate.py` | Live filtering | Degrades gracefully to pass-through if untrained |
| `evaluator.py` | Self-policing | Scores past trades; writes KILL_SWITCH automatically |
| `experiments/` | Research scripts | Signal measurement *before* strategy logic (e.g. `daily_rank_ic.py`) |

## 6.3 Key design principles

1. **One code path for backtest and live.** The backtester imports the same
   `detect_breakout`, the same `extract_features`. If they diverged, your
   backtest would be measuring a strategy you don't actually trade.
2. **Fail safe, not silent.** No artifact → gate passes through with a printed
   warning. Thin data → gate disables itself. Options API down → NaN features,
   trading continues.
3. **Everything versioned.** Each training run writes a timestamped artifact
   folder with model, metrics and report — you can always audit or roll back.
4. **Config over code.** Strategy behaviour lives in `config.yaml`; changing
   thresholds shouldn't require editing Python.

---

# PART 7 — How to extend it

**Add a feature:** write a function taking `FeatureContext`, returning a dict,
and add it to the `FEATURES` list in `ml/features.py`. Backtest, training and
live gating all pick it up automatically. Then re-run backtest → train.

**Add a strategy mode:** add `evaluate_symbol_<name>()` in `signals.py` and a
branch in `run_scan()`; add mining logic in `backtest.py`.

**Swap the model backend:** `ml.backend` in config (`lightgbm` / `histgb`), or
add a case in `_make_backend()`.

**Swap the broker:** implement a class with `intraday_history`, `daily_history`,
`option_chain`, `place_order`, `place_super_order`. Nothing else touches HTTP.

**Run a research question:** put a standalone script in `experiments/`. Measure
the signal *before* building strategy logic on it — that's what saved us from
building a whole system on Kronos intraday forecasts that turned out to be noise.

---

# GLOSSARY

**Artifact** — saved output of a training run (model + calibrator + metrics + report).
**Attention** — transformer mechanism letting a model directly reference any earlier position.
**AUC** — ranking quality metric; 0.5 = chance.
**Autoregressive** — predicting one step at a time, feeding predictions back in.
**Backtest** — replaying history to evaluate a strategy.
**Boosting** — building models sequentially, each correcting prior errors.
**Brier score** — squared error of probability predictions; measures calibration.
**Calibration** — making scores match true frequencies.
**Classification** — predicting a category.
**Clustering** — unsupervised grouping of similar data.
**Cross-validation** — repeated train/test splitting for honest evaluation.
**Data snooping** — trying many things until something looks good by chance.
**Deep learning** — neural networks with many layers.
**Drift** — live data distribution moving away from training data.
**Embargo** — enforced time gap between training and test periods.
**EV** — expected value; average outcome per trade.
**Feature** — one input measurement.
**Fine-tuning** — further training of a pre-trained model on specific data.
**Foundation model** — large pre-trained model reused across tasks.
**GMM** — Gaussian Mixture Model; soft clustering.
**Gradient boosting** — the algorithm family behind LightGBM/XGBoost.
**Hyperparameter** — a setting you choose, not learned from data.
**IC / RankIC** — correlation between predictions and outcomes (rank version).
**Inference** — using a trained model to predict.
**Isotonic regression** — order-preserving calibration technique.
**Label** — the correct answer for a training example.
**Leakage** — future information contaminating training. The cardinal sin.
**LightGBM** — fast gradient boosting implementation.
**Meta-labeling** — a second model deciding whether to act on a primary signal.
**Newey-West** — standard-error correction for autocorrelated/overlapping data.
**Neural network** — model of layered weighted units.
**Non-stationarity** — statistical properties changing over time.
**Out-of-fold (OOF)** — predictions made on data the model didn't train on.
**Overfitting** — memorising noise; performing well in-sample, badly out-of-sample.
**Parameters** — the numbers a model learns.
**Pre-training** — initial large-scale training of a foundation model.
**PSI** — Population Stability Index; drift measure.
**Purging** — removing training examples whose outcomes overlap the test window.
**p-value** — probability a result is due to chance.
**Regularisation** — penalising complexity to reduce overfitting.
**Reinforcement learning** — learning from rewards through trial and error.
**Supervised learning** — learning from labeled examples.
**Temperature** — randomness control in generative sampling.
**Token / Tokenizer** — discrete symbol / the converter that produces them.
**Top-p (nucleus) sampling** — sampling only from the most probable options.
**Transformer** — attention-based neural architecture.
**Triple-barrier** — labeling by simulating target/stop/time exits.
**t-statistic** — mean divided by its standard error.
**Unsupervised learning** — finding structure without labels.
**Walk-forward** — training on the past, testing on the future, repeatedly.
**Zero-shot** — using a pre-trained model with no task-specific training.
