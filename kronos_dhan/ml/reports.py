"""Analytics report: WHERE does the strategy work?

Per-symbol, per-regime, per-time-of-day, per-day-of-week breakdowns of
out-of-fold gated performance, with honesty guards: cell sizes shown,
binomial p-value for the gate's lift, low-n cells flagged. All numbers are
NET of transaction costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOW_N = 30


def _binom_p(wins: int, n: int, base_rate: float) -> float | None:
    if n == 0 or not (0 < base_rate < 1):
        return None
    try:
        from scipy.stats import binomtest

        return float(binomtest(wins, n, base_rate, alternative="greater").pvalue)
    except ImportError:
        return None


def _tod_bucket(ts: pd.Timestamp) -> str:
    m = ts.hour * 60 + ts.minute
    if m < 10 * 60 + 30:
        return "open (09:15-10:30)"
    if m < 14 * 60:
        return "mid (10:30-14:00)"
    return "close (14:00-15:30)"


def _group_table(df: pd.DataFrame, key: str, threshold: float) -> str:
    rows = []
    for val, g in df.groupby(key, sort=True):
        acc = g[g["oof_p"] >= threshold]
        flag = " (low n)" if len(g) < LOW_N else ""
        rows.append(
            f"| {val}{flag} | {len(g)} | {g['label'].mean() * 100:.1f}% | "
            f"{g['net_r'].mean():+.3f}R | {len(acc)} | "
            f"{(acc['label'].mean() * 100 if len(acc) else float('nan')):.1f}% | "
            f"{(acc['net_r'].mean() if len(acc) else float('nan')):+.3f}R |"
        )
    header = (
        f"| {key} | n | base win | base EV | gated n | gated win | gated EV |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    return header + "\n".join(rows)


def build_report(events: pd.DataFrame, metrics: dict, threshold: float) -> str:
    """events: one row per OOF event with columns
    symbol, time, oof_p, label, net_r, gross_r, regime_name, exit_reason."""
    ev = events.dropna(subset=["oof_p"]).copy()
    ev["time"] = pd.to_datetime(ev["time"])
    ev["tod"] = ev["time"].map(_tod_bucket)
    ev["dow"] = ev["time"].dt.day_name()

    acc = ev[ev["oof_p"] >= threshold]
    base_rate = ev["label"].mean()
    p_val = _binom_p(int(acc["label"].sum()), len(acc), base_rate) if len(acc) else None

    lines = [
        "# ML Gate Report — where the strategy works",
        "",
        f"Events (out-of-fold): **{len(ev)}** | threshold: **{threshold:.2f}** | "
        f"backend: {metrics.get('backend', 'n/a')} | AUC(oof): {metrics.get('auc_oof')}",
        "",
        "## Overall (net of costs)",
        "",
        f"- Base: {len(ev)} trades, win rate {base_rate * 100:.1f}%, avg {ev['net_r'].mean():+.3f}R",
        f"- Gated: {len(acc)} trades, win rate "
        f"{(acc['label'].mean() * 100 if len(acc) else float('nan')):.1f}%, "
        f"avg {(acc['net_r'].mean() if len(acc) else float('nan')):+.3f}R",
        f"- Binomial p-value of the lift: {p_val if p_val is not None else 'n/a'}"
        + (" ⚠ not significant at 0.05 — treat the edge as unproven"
           if p_val is not None and p_val > 0.05 else ""),
        f"- Importance stability across folds: {metrics.get('importance_stability')}"
        + (" ⚠ < 0.3: features may be fitting noise (arXiv:2605.17724)"
           if (metrics.get("importance_stability") or 1) < 0.3 else ""),
        "",
        "## Which stocks it works on",
        "",
        _group_table(ev, "symbol", threshold),
        "",
        "## Which market regime it works in",
        "",
        _group_table(ev, "regime_name", threshold) if "regime_name" in ev else "_no regime data_",
        "",
        "## Time of day",
        "",
        _group_table(ev, "tod", threshold),
        "",
        "## Day of week",
        "",
        _group_table(ev, "dow", threshold),
        "",
        "## Exit reasons (all events)",
        "",
        "| exit | count |\n|---|---|\n"
        + "\n".join(f"| {k} | {v} |" for k, v in ev["exit_reason"].value_counts().items()),
        "",
        "## Per-year stability (all events, net)",
        "",
        _group_table(ev.assign(year=ev["time"].dt.year), "year", threshold),
        "",
        "## Top features (mean GBM importance across folds)",
        "",
        "\n".join(f"- {k}: {v}" for k, v in metrics.get("top_features", {}).items()),
        "",
        "---",
        f"_Cells with n < {LOW_N} are flagged (low n) — do not act on them._",
    ]
    return "\n".join(lines)
