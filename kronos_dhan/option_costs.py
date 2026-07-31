"""NSE equity-options transaction-cost models.

The model is deliberately explicit because option edges are often small relative
to brokerage, spread, slippage and taxes.  The default reflects the post-March
2026 NSE/IPFT and post-April 2026 STT regime.  Historical research should use
``historical_option_cost_model`` so statutory changes are not backfilled.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class OptionCostModel:
    brokerage_per_order: float = 20.0
    exchange_txn_pct: float = 0.03552
    sebi_pct: float = 0.0001
    ipft_pct: float = 0.0000001
    gst_pct: float = 18.0
    stt_sell_pct: float = 0.15
    stamp_buy_pct: float = 0.003
    slippage_pct_per_side: float = 0.50

    def order_cost(self, premium: float, quantity: int, side: str) -> float:
        """All-in rupee cost for one executed option order.

        ``slippage_pct_per_side`` is charged on premium turnover and is the main
        configurable liquidity stress. Brokerage is per executed order.
        """
        if premium < 0 or quantity <= 0:
            raise ValueError("premium must be non-negative and quantity positive")
        side = side.lower()
        if side not in ("buy", "sell"):
            raise ValueError("side must be buy or sell")
        turnover = premium * quantity
        exchange = turnover * self.exchange_txn_pct / 100.0
        sebi = turnover * self.sebi_pct / 100.0
        ipft = turnover * self.ipft_pct / 100.0
        taxable = self.brokerage_per_order + exchange + sebi + ipft
        gst = taxable * self.gst_pct / 100.0
        stt = turnover * self.stt_sell_pct / 100.0 if side == "sell" else 0.0
        stamp = turnover * self.stamp_buy_pct / 100.0 if side == "buy" else 0.0
        slippage = turnover * self.slippage_pct_per_side / 100.0
        return self.brokerage_per_order + exchange + sebi + ipft + gst + stt + stamp + slippage

    def round_trip(self, entry_premium: float, exit_premium: float, quantity: int) -> float:
        """Cost for buying then selling one option leg."""
        return self.order_cost(entry_premium, quantity, "buy") + self.order_cost(
            exit_premium, quantity, "sell"
        )

    def multi_leg_round_trip(
        self,
        entry_legs: list[tuple[str, float, int]],
        exit_legs: list[tuple[str, float, int]],
    ) -> float:
        """Cost an arbitrary strategy from ``(side, premium, quantity)`` legs."""
        return sum(self.order_cost(price, qty, side) for side, price, qty in entry_legs + exit_legs)


def historical_option_cost_model(
    trade_date: date | str | pd.Timestamp,
) -> OptionCostModel:
    """Return the preregistered date-aware long-option cost regime.

    Before October 2024, NSE option transaction charges were member-volume
    tiered.  The historical backtest deliberately uses the highest variable
    tier (excluding the tiny fixed first tier) as a conservative client-cost
    approximation.  Gross results remain stored separately for later
    contract-note reconciliation.
    """

    day = pd.Timestamp(trade_date).normalize()
    october_2024 = pd.Timestamp("2024-10-01")
    march_2026 = pd.Timestamp("2026-03-01")
    april_2026 = pd.Timestamp("2026-04-01")
    april_2023 = pd.Timestamp("2023-04-01")

    if day < april_2023:
        exchange_txn_pct = 0.053
        ipft_pct = 0.0000001
    elif day < october_2024:
        exchange_txn_pct = 0.050
        ipft_pct = 0.0005
    elif day < march_2026:
        exchange_txn_pct = 0.03503
        ipft_pct = 0.0005
    else:
        exchange_txn_pct = 0.03552
        ipft_pct = 0.0000001

    if day < october_2024:
        stt_sell_pct = 0.0625
    elif day < april_2026:
        stt_sell_pct = 0.10
    else:
        stt_sell_pct = 0.15

    return OptionCostModel(
        exchange_txn_pct=exchange_txn_pct,
        ipft_pct=ipft_pct,
        stt_sell_pct=stt_sell_pct,
    )
