# Option-mover live-readiness report

Date: 2026-07-28  
Decision: **LIVE DISABLED; HISTORICAL PROMOTION GATES NOT PASSED**

## What is now resolved

- Official daily NSE F&O membership is reconstructed point in time from
  2023-01-01 through 2026-07-27 rather than applying today's membership to
  history.
- Historical symbol changes/retirements, Dhan security IDs, lot sizes, strike
  intervals, holidays, and special/partial sessions are handled explicitly.
- The Dhan expired-option API's current one-based expiry codes are used and
  regression-tested.
- Historical option execution uses the next reproducible candle open, selects
  one actual strike, and exits that same strike. Missing fixed-strike exits are
  penalized rather than silently dropped.
- All promotion P&L is for long calls, long puts, or long straddles only.
- Brokerage, statutory charges, premium slippage, 1.5x/2x cost stress, and an
  additional adverse tick are modeled.
- Candidate selection is nested walk-forward. A test fold is not read unless a
  rule first passes its preceding training and validation windows.
- The option-mover research modules have no broker order route.

## Historical evidence

- The exact mover/setup study contains 79,389 real setup events and matched
  time and direction controls across 285 historical F&O symbols. No setup
  family passed its locked development gate.
- A causal 2023-only model looked positive in 2024, but its week-clustered
  lower confidence bound against time controls was negative. Later years
  therefore remained unopened for that challenger.
- Eight fixed NIFTY/BANKNIFTY directional hypotheses all failed their
  2023-2024 design gate.
- Twelve pure NIFTY option-buying rules were evaluated over 634 complete
  option sessions. None qualified in both training and validation at 1.5x
  modeled costs in any of ten walk-forward folds.
- The final Kronos-small screen completed 634/634 sessions. Its one-hour
  pure-option-buying walk-forward produced 89 OOS trades and a positive point
  estimate, but selected rules in only 6/10 folds, had only 4/10 positive
  1.5x-cost folds, a daily HAC t-statistic of 0.737, and a weekly 95% lower
  bound of -0.0473R. The locked verdict is `REJECT`.

## Remaining blockers

1. No frozen option-buying rule has at least 100 genuine out-of-sample trades
   with positive stressed mean return.
2. No rule has a positive calendar-week bootstrap 95% lower bound.
3. No rule has passed at least 70% of non-overlapping test folds.
4. Historical Dhan candles do not contain bid/ask spreads or queue position;
   these must be measured in forward shadow operation after a historical rule
   qualifies.
5. Thirty-second behavior cannot be validated from one-minute or 15-minute
   OHLC data.
6. The required 100 resolved no-order shadow plans over at least 26 calendar
   weeks do not exist.

These are promotion requirements, not items to bypass by adding parameters.
A failed historical gate means no paper or live trade.

Full repository regression result: **133 passed**.
