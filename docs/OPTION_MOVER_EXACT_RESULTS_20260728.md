# Exact NSE F&O long-option research result

Research date: 2026-07-28  
Execution status: **live orders disabled**  
Current strategy status: **research only**

## Scope and information boundary

This study tests whether NSE F&O top/bottom movers, short-horizon index
patterns, or volatility forecasts can support buying options after costs. It
does not assume that an attractive underlying return is an option profit.

All signals use completed candles, entries use the next reproducible option
candle open, actual strikes are held fixed after entry, and entered trades are
never removed because the fixed-strike exit is unavailable. The code contains
no option-mover order route.

## Exact point-in-time universe

- Official NSE daily F&O membership: 2023-01-01 through 2026-07-27.
- 877 trading sessions loaded from 931 checked weekdays; 54 weekday holidays.
- 285 historical symbols and 173,728 symbol-day rows.
- Zero missing lot sizes and zero missing strike intervals.
- Historical rename/retirement handling includes HDFC, IDFC, and PEL without
  splicing successor-company price histories.
- 277 unique Dhan underlying security IDs, all fetched successfully.
- 881 five-minute sessions and 4,389 accepted hourly ranking checkpoints.
- 877 fully accepted sessions; four partial/special sessions excluded from the
  mover ranking.
- 43,850 selected watchlist rows and 17,683 unique selected symbol-sessions.

Manual recomputation of every checkpoint on 2026-07-27 exactly matched the
stored top-five gainers and bottom-five losers.

## Underlying setup result

The full scan produced:

- 238,169 setup/control observations;
- 79,389 genuine setup events;
- 79,391 matched time placebos;
- 79,389 opposite-direction placebos;
- 285/285 symbols completed with zero failures.

The original 14 setup/direction pairs all failed the locked development gate.
Higher-low calls had a positive 60-minute mean return of 0.0708% and daily HAC
t-statistic of 2.10, but underperformed the matched time placebo by 0.1192%.
The trigger therefore added no timing edge.

A second preregistered family tested 20 candidate/direction combinations across
initial-mover continuation/reversal, high-volume continuation, pullbacks,
VWAP holds, opening drives, exhaustion reversals, and one-session holding.
None passed the 2023-2024 design gate, so 2025 and 2026 were not used to promote
one of those rules.

A final causal model challenger was fit on 2023 pre-entry features only. On
2024 it selected 556 events with a 0.2300% mean directional return and daily
HAC t-statistic of 3.49, but its week-clustered 95% lower bound versus matched
time controls was -0.1750%. The apparent return was concentrated in unstable
weeks, so 2025 and 2026 remained closed for that challenger.

## NIFTY and BANKNIFTY direction result

Both indices have 65,907 five-minute bars across 881 sessions, averaging
74.81 of 75 regular-session bars per day.

Eight fixed opening, gap, first-hour, EMA-pullback, and EMA-trend hypotheses
were tested. None had a positive week-clustered lower bound in the 2023-2024
design sample. Index directional option buying was therefore rejected before
option premiums were consulted.

## Actual option-premium result

Dhan near-expiry NIFTY weekly options were reconstructed from rolling
relative-moneyness history over `ATM +/- 10` at 15-minute resolution. Every
entry selected an actual strike, and every exit located that same strike.

A nested expanding walk-forward test from 2024-01-01 through 2026-07-27
evaluated 12 pure-buy candidates:

- eight outright ATM call/put momentum rules;
- four HAR-filtered ATM long-straddle rules.

Across 634 complete option sessions and ten non-overlapping test folds, zero
folds found a rule profitable in both its preceding training and validation
windows at 1.5 times modeled costs. Test P&L was therefore never opened for an
unselected rule. This is a rejection, not a zero-trade profitable result.

## Broker-data issues resolved

The current Dhan expired-options endpoint is one-based:

- `1` = near expiry;
- `2` = next expiry;
- `3` = far expiry.

The legacy zero-based annexure conflicts with the current endpoint. A live
read-only probe confirmed that code `0` is rejected and code `1` returns the
near-expiry series. Defaults, event-relative contract metadata, expiry
stitching, experiments, and regression tests now use the current one-based
convention.

The NIFTY weekly lot schedule was also checked against NSE circulars:

- 50 through 2024-04-25;
- 25 from 2024-04-26 through the 2024-12-19 weekly expiry;
- 75 from the next weekly contract through the 2025-12-23 weekly expiry;
- 65 for the weekly contract traded from 2025-12-24 onward.

## Kronos result

The deterministic Kronos-small screen completed all 634 requested sessions
with zero missing or malformed forecast records. It used:

- 512 causal five-minute context bars;
- 12-bar / 60-minute horizon;
- two seeded stochastic paths cached per session as the locked compute screen;
- one-hour fixed-strike ATM call, put, and straddle exits;
- HAR and previous-realized-volatility baselines;
- minimum entry volume 1,000 and OI 5,000;
- nested walk-forward selection and 1.5x/2x/tick cost stress.

### Forecast calibration

Of 633 sessions with realized outcomes, 611 also had complete causal HAR
inputs. Across those 611 sessions:

- directional accuracy was 52.86%, but return correlation was only 0.0139;
- Kronos terminal-return MAE was 0.2409%, worse than the 0.1795% MAE from
  predicting zero;
- Kronos realized-volatility MAE was 0.0835%, worse than HAR's 0.0750%;
- Kronos range correlation was 0.2816.

The apparent directional hit rate therefore did not translate into useful
return magnitude calibration.

### Actual option P&L

Eleven frozen pure-buy candidates were screened: four long-call/put
directional thresholds, four long-straddle range thresholds, and three
long-straddle realized-volatility thresholds. The expanding nested
walk-forward result was:

| Metric | Result |
|---|---:|
| Test folds | 10 |
| Folds selecting a rule | 6 (60%) |
| Positive folds at 1.5x costs | 4 (40% of all folds) |
| Genuine OOS option trades | 89 |
| Base total net P&L | Rs. 12,794.34 |
| Base mean net R | 0.0348 |
| Base daily HAC t-statistic | 0.737 |
| Base profit factor | 1.190 |
| Base maximum drawdown | Rs. -13,276.62 |
| 1.5x-cost total net P&L | Rs. 6,613.13 |
| 2x-cost total net P&L | Rs. 431.92 |
| 1.5x-cost-plus-tick total net P&L | Rs. 6,085.63 |
| Weekly block-bootstrap 95% lower bound | -0.0473 R |
| Missing fixed-strike exit penalties | 0 |

The positive point estimate is not sufficient evidence. It failed the minimum
100-trade count, fold-selection rate, positive-fold rate, HAC t-statistic, and
week-clustered lower-bound gates. The locked verdict is **REJECT**. Because the
two-path screen failed, a higher-path rerun, meta-model training, portfolio
promotion, and forward-shadow strategy are not authorized.

Frozen inference provenance:

- Kronos repository commit:
  `67b630e67f6a18c9e9be918d9b4337c960db1e9a`;
- `NeoQuasar/Kronos-small` snapshot:
  `901c26c1332695a2a8f243eb2f37243a37bea320`;
- tokenizer snapshot:
  `0e0117387f39004a9016484a186a908917e22426`;
- PyTorch `2.13.0+cpu`;
- random seed `20260728`.

Artifact SHA-256 hashes:

- P2 forecast parquet:
  `7764ECCF59564C59DB652DA41A578F1402DA725E3B7F10BDD9E283D717B859DE`;
- forecast summary:
  `2C527B5BC1DB156593A8737E0E3414180865EADB00E7CA67AC30AA6DD7B8C568`;
- calibration report:
  `EE05816776B26D234B61314C45F56B8E06E52A566F5E571FDA363BA76DED3E78`;
- option P&L manifest:
  `900A731BF9D7EC35F17D2C38C68D21070B039F86E907A629249D94F5DFAA5721`.

## Promotion rule

No live or paper strategy may be promoted unless a frozen rule has:

1. at least 100 genuine out-of-sample option trades;
2. positive mean net R at base, 1.5x, 2x, and 1.5x-plus-tick costs;
3. a positive calendar-week bootstrap 95% lower bound;
4. at least 70% positive non-overlapping test folds;
5. no missing-exit imputations or instrument/lot mismatches;
6. at least 100 resolved no-order forward-shadow plans over 26 weeks.

Profitability is not assumed or guaranteed. A failed gate means no trade.

## Final decision

No tested mover, index-direction, simple long-premium, or Kronos rule meets the
promotion standard. The repository remains research-only for this strategy,
option live orders remain disabled, and running it live on the next session
would be unsupported by the historical evidence.

Full repository regression result: **133 passed**.
