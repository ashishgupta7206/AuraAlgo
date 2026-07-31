# V2 closest-rejected historical result

Status: **complete — `REJECT`**

V2 tested the requested fallback on the frozen V1 outer-test surface. When a
checkpoint had no V1-approved trade, it selected at most one closest rejected
candidate using only entry-time information. It did not tune the rule after
observing returns, substitute a runner-up when the selected future path was
missing, contact Dhan, or call an order endpoint.

## Frozen lineage and scope

- Parent release: `v1.0.0`
- Parent commit: `81d27e06610880149b7ecbdb1a801076d40f9d1a`
- Parent option freeze: `c481976f42fd267e740cb99a`
- Outer-test sessions: 420
- Checkpoint groups per horizon: 2,100
- Groups with at least one entry-causally executable rejection: 1,989
- Fallback signals selected per horizon: 1,989
- Maximum fallback signals per checkpoint: one
- Portfolio limits retained: five simultaneous positions, one per symbol,
  ten entries per day, and a 60-minute same-symbol cooldown
- Probability/RR schedule retained: below 0.55 → 4R, 0.55–0.65 → 3R,
  0.65–0.75 → 2R, and 0.75 or above → 1R

All selected candidates had a conservative directional score below 0.55, so
every measured trade used the required 4R target. This score is not presented
as a calibrated option-hit probability.

## Untuned historical results

| Metric | 15-minute direction | 60-minute direction |
|---|---:|---:|
| Selected fallback signals | 1,989 | 1,989 |
| Signals with measurable fixed-option paths | 833 (41.88%) | 841 (42.28%) |
| Portfolio-accepted trades | 712 | 699 |
| Total net R | -135.5790R | -114.3207R |
| Net P&L on ₹10 lakh initial equity | -₹850,869 | -₹685,348 |
| Return | -85.09% | -68.53% |
| Win rate | 15.03% | 16.88% |
| Profit factor | 0.377 | 0.452 |
| Maximum drawdown | 85.67% | 69.53% |
| Tick-stress P&L | -₹992,988 | -₹832,143 |
| 95% bootstrap lower bound, mean session R | -0.4044R | -0.3537R |
| Sessions meeting at least three trades | 123/420 (29.29%) | 114/420 (27.14%) |

The result is not isolated to one walk-forward period: total net R is negative
in every one of the five folds for both horizons. Every checkpoint is negative.
Every setup family with a meaningful sample is negative; the sole positive
cell is four 60-minute VWAP-reclaim trades, which is far too small and was
identified after outcome inspection.

ATM paths lost less than ITM1 paths in this sample, but both lost. That
observation is post-hoc diagnostic evidence and cannot be used to rewrite V2.

## Causal and reproducibility audits

- Nine focused V2 tests pass.
- The optimized session bootstrap exactly matches the V1 reference bootstrap
  on a deterministic fixture.
- Replacing every future target resolution, exit time, and return field leaves
  all 1,989 selected IDs unchanged in both horizons.
- Every persisted Parquet artifact matches the SHA-256 and byte size recorded
  in its horizon `summary.json`.
- Unmatched V1 diagnostic rows with null option IDs remain audited hard
  rejections and cannot enter the fallback pool.
- A selected signal without a measurable future path remains unresolved; V2
  never substitutes a lower-ranked candidate with a known outcome.

## Decision

V2 is rejected. Forced trading of the closest low-confidence rejection does
not rescue V1 and materially destroys capital in this historical sample. It
also fails the requested minimum-three-trades cadence on more than 70% of
sessions. No live trading, broker action, or order endpoint is authorized.

Any V3 must be a new, pre-registered hypothesis with an untouched confirmation
period. The least-bad V2 slices cannot be promoted or optimized in place.

## Local evidence

- Short horizon:
  `data_cache/option_mover/v2_closest_rejected/freeze_c481976f42fd267e740cb99a/short_15m/summary.json`
- Medium horizon:
  `data_cache/option_mover/v2_closest_rejected/freeze_c481976f42fd267e740cb99a/medium_60m/summary.json`
- Frozen selection rule: `docs/V2_CLOSEST_REJECTED_SPEC.md`
- Replay entry point: `experiments/v2_closest_rejected_replay.py`
