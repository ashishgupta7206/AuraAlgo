# Research corpus for the historical option-mover study

Downloaded and inspected on 2026-07-28.  These papers motivate hypotheses and
validation controls; none is treated as evidence that the NSE strategy is
profitable.  The historical backtest must accept or reject every hypothesis on
its own out-of-sample data after option costs.

| File | Primary source | SHA-256 |
|---|---|---|
| `kronos_2025_arxiv_2508.02739.pdf` | https://arxiv.org/abs/2508.02739 | `5d39f93cfaeeff869d24cf2039f0e044b7557cd54f448f34b07471d6686cda57` |
| `apac_market_intraday_momentum_2023.pdf` | https://doi.org/10.1016/j.pacfin.2023.102086 | `48bb5899018bb2a5a61dcc5cf91a2223c06b5419cab2e5ab7e885f0b49f926c8` |
| `aqr_being_right_is_not_enough_2018.pdf` | https://www.aqr.com/Insights/Research/Working-Paper/Being-Right-is-Not-Enough-Buying-Options-to-Bet-on-Higher-Realized-Volatility | `f91c94b49ac70129d57afb5de811d5d8b000845604127d15663b9b73b1e793e1` |
| `garleanu_pedersen_dynamic_trading_costs_nber_w15205.pdf` | https://www.nber.org/papers/w15205 | `0060c0357f607cf113d9e6c27d4bd74f20ccde17bd5ca66e95d65a8d24df3405` |
| `bailey_lopez_de_prado_deflated_sharpe_2014.pdf` | https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf | `ca4a1e834a2954b84eb560776e903329cd9cef318d458aadf6d67bc8166d10b5` |
| `bailey_et_al_statistical_overfitting_backtest_performance_2016.pdf` | https://sdm.lbl.gov/oapapers/ssrn-id2507040-bailey.pdf | `81f7f2cbcc1dec248894ec5b8afcdfafd1250ea2d213704796fefaf4903e7c1b` |

## Pre-registered implications

1. **Kronos is a challenger feature, not the answer key.**  Its maximum context
   is 512 K-lines and its strongest directly relevant evaluation is
   cross-sectional ranking.  The study therefore uses exact 512-bar 1-minute
   and 5-minute inputs, deterministic multi-path distribution summaries, and a
   strict baseline-versus-baseline-plus-Kronos comparison.  A raw forecast sign
   is never sufficient to enter.  The paper reports pre-training data through
   June 2024 and includes XNSE among the in-distribution exchanges, so the fair
   Kronos comparison must use decisions from 2024-07-01 onward.  Earlier NSE
   observations may be reported only as baseline/diagnostic evidence and may
   not enter Kronos model selection or promotion statistics.
2. **Continuation and reversal must compete.**  APAC intraday-momentum evidence
   is market- and regime-dependent and includes subsequent reversal.  The NSE
   study tests opening return, checkpoint, time of day, volatility and abnormal
   volume interactions for both thesis continuation and exhaustion reversal.
   It does not assume that a top gainer must keep rising.
3. **Directional accuracy is not option expectancy.**  The AQR options study
   shows that being right about realized volatility can still lose after the
   option premium.  Promotion therefore depends on fixed-strike long-call/put
   P&L after brokerage, statutory charges, slippage, adverse ticks and
   liquidity screens - never on underlying direction alone.
4. **Weak signals should produce no trade.**  The transaction-cost paper
   motivates an EV/cost no-trade band and accounting for signal decay.  The
   validation fold alone chooses probability, EV and capacity thresholds; the
   test fold may legitimately contain zero trades.
5. **Every tried variant counts.**  The overfitting and Deflated Sharpe papers
   motivate a chronological nested evaluation, embargoed sessions,
   session/week-block inference, explicit trial inventory, frozen test rules,
   and a search-adjusted performance statistic.  Iterating after seeing a test
   result creates a new strategy version and requires a later untouched test
   block.

## Non-negotiable evidence order

`data audit -> causal candidates -> baseline/Kronos OOS probabilities ->
fixed-strike option labels -> validation-only policy choice -> untouched test
portfolio replay -> cost and block-bootstrap stress`

Live data, shadow decisions and orders are outside this corpus and outside the
current historical phase.
