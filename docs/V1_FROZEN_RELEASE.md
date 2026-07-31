# V1 frozen historical research release

V1 is the completed, immutable baseline for the NSE F&O top-gainer/top-loser
Kronos options-research pipeline. Later experiments must use a new version and
must not overwrite these conclusions.

## Frozen identity

- Release: `v1.0.0`
- Freeze ID: `c481976f42fd267e740cb99a`
- Historical option manifest SHA-256:
  `b7d908ff0e556bb448ba8485c8ed8aecd2d8318d03277c07945986036ee72641`
- Strategy direction horizons: 15 minutes and 60 minutes
- Option variants: ATM and one-strike ITM
- Maximum promotion target: no-order shadow only

Large market-data caches and model artifacts are intentionally excluded from
Git. They remain locally hash-bound to the identifiers above.

## Completed evidence

- Historical option-plan rows: 158,760
- Complete archive rows: 50,125
- Diagnostic/no-fetch rows: 63,454
- Unavailable rows: 45,181
- Path-labelled rows: 66,106
- Rows eligible for model selection: 14,762
- Outer-test sessions: 420
- Outer-test candidates per replay horizon: 81,224
- Regression checks at finalization: 48 passed

The repository-wide default `pytest` discovery is not the V1 acceptance
command: the legacy `tests/test_autonomy.py` module executes assertions and
calls `sys.exit()` during collection. It also reports one pre-existing
probability-boundary assertion for a value rounded to zero. V1 is frozen with
that limitation disclosed; the audited 48-test historical pipeline suite is
the release acceptance evidence.

## Directional evaluation

| Horizon | Out-of-sample AUC | Result |
|---|---:|---|
| 15 minutes | 0.501919 | No reliable directional edge |
| 60 minutes | 0.501178 | No reliable directional edge |

## Portfolio replay

All five walk-forward folds abstained from selecting a trading policy. The
untouched test portfolio therefore executed no trades at either horizon.

| Horizon | Accepted trades | Validated P&L | Promotion verdict |
|---|---:|---:|---|
| 15 minutes | 0 | Not applicable | `REJECT` |
| 60 minutes | 0 | Not applicable | `REJECT` |

Zero trades is not a break-even profitability result. It means validation did
not authorize a policy to trade the untouched test data.

## Final V1 verdict

- Historical completion audit: `complete`
- Promotion verdict: `REJECT`
- Profitability claim: `not_supported`
- Live trading authorized: **No**
- Broker/order endpoints authorized: **No**

V2 may evaluate a forced closest-rejected fallback, but V2 must remain a
separate historical experiment. Its results cannot modify, replace, or
retroactively improve the V1 verdict.
