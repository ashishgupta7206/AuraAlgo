# V2 closest-rejected forced-fallback specification

Status: **pre-registered exploratory historical experiment**

V2 is derived after V1 returned `REJECT`. It may diagnose whether forcing the
best executable rejection creates useful trading outcomes, but it cannot
retroactively promote V1 or establish live profitability. A successful V2
must be frozen again and confirmed on genuinely untouched data.

## Frozen input boundary

- Parent release: `v1.0.0`
- Parent commit: `81d27e06610880149b7ecbdb1a801076d40f9d1a`
- Frozen option-plan ID: `c481976f42fd267e740cb99a`
- Horizons replayed independently: 15 minutes and 60 minutes
- Grouping grain: `(evaluation_fold, session_date, checkpoint)`
- Checkpoints: 09:45, 10:45, 11:45, 12:45, and 13:45
- Maximum fallback signals: one per checkpoint group

## Existing-policy rule

If V1 already accepted at least one trade in a checkpoint group, V2 adds no
fallback. If V1 accepted none, V2 may select the closest executable rejected
candidate in that group.

## Non-relaxable executable gates

A candidate is never force-selected unless all of these were true using only
information available by entry time:

1. Direction prediction is scored.
2. Prediction and option label are joined at the exact checkpoint candidate.
3. The setup completed before the checkpoint forecast expired (60-minute TTL).
4. Signal-completion provenance has no conflict.
5. The setup agrees with the original gainer/loser direction.
6. The setup is one of the V1 aligned setup families; exhaustion reversal is
   retained only as a diagnostic and is not forced.
7. Point-in-time entry data, pre-entry freshness, latency, liquidity, structure
   risk, and one-lot risk checks pass.
8. Entry time and risk per lot are valid.
9. Existing portfolio capacity, one-position-per-symbol, 60-minute same-symbol
    cooldown, maximum simultaneous positions, and daily trade/risk limits stay
    unchanged.

Missing entry data, invalid contracts, stale forecasts, low liquidity, invalid
risk, and causal-timing failures are hard failures, not strategy rejections.
V2 does not override them.

Future fixed-strike path completeness, target resolution, exit time, and net R
are deliberately **not** selection gates. They are checked only after the top
candidate has been frozen. If the selected candidate's future counterfactual
is unavailable, V2 records an unresolved signal and does not substitute a
lower-ranked candidate whose future path happened to be available.

## Probability-to-RR rule

V2 uses `probability_lower`, the conservative out-of-sample directional score.
It is not represented as a calibrated option-hit probability.

The frozen `adaptive_55_65_75` schedule implements the user's rule that lower
confidence requires larger reward:

| Directional lower bound | Target |
|---:|---:|
| below 0.55 | 4R |
| 0.55 to below 0.65 | 3R |
| 0.65 to below 0.75 | 2R |
| 0.75 or above | 1R |

For distance reporting only, V2 computes a non-calibrated proxy:

`proxy_ev_r = p * target_r - (1 - p) - 0.075`

This proxy ranks candidates but is never described as expected option return.

## Closest-rejected ordering

Within each checkpoint group, executable candidates are ordered using no
future outcome field:

1. smallest normalized shortfall from directional probability 0.50;
2. smallest shortfall from proxy EV 0R;
3. highest `probability_lower`;
4. highest directional point probability;
5. lower original gainer/loser selection rank;
6. setup preference: higher-low/lower-high, VWAP, opening, direct continuation;
7. higher causal relative-volume feature;
8. earlier completed setup;
9. ITM1 before ATM when the candidates are otherwise tied at entry time;
10. lexical option-candidate ID as the deterministic final tie-break.

The selected row is the one closest rejection. If its future counterfactual is
unavailable, or portfolio capacity rejects it, V2 records that failure and
does not inspect future outcomes or substitute a later winner.

## Outcome and reporting rules

- Contract, strike, entry, structure stop, trailing exit, target exit, costs,
  latency, and stressed outcomes come from the immutable V1 option labels.
- Future net R enters only after selection and portfolio admission.
- Report base, 1.5x-cost, 2x-cost, and tick-stress results.
- Report accepted trades, sessions, checkpoint coverage, three-trades/day
  coverage, win rate, profit factor, drawdown, session-block bootstrap CIs, and
  setup/side/checkpoint/moneyness breakdowns.
- V2 remains `HISTORICAL_RESEARCH_ONLY`; live and order endpoints stay disabled.
