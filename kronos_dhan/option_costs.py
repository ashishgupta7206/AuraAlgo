"""Current NSE equity-options transaction-cost model.

The model is deliberately explicit because option edges are often small relative
to four-leg brokerage, bid/ask spread, slippage and taxes. Rates reflect the
post-1-April-2026 STT regime and are configurable for stress testing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OptionCostModel:
    brokerage_per_order: float = 20.0
    exchange_txn_pct: float = 0.03553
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
