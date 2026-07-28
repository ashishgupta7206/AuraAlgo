"""NSE intraday equity transaction-cost model (Dhan).

Research note: popular signals that look profitable gross of costs are often
refuted net of costs (arXiv:2607.20093). All backtest labels and EV thresholds
in this project are computed NET of these frictions.

Components (intraday equity, both sides unless noted):
- Brokerage: min(flat ₹20, 0.03% of turnover) per executed order (Dhan)
- STT: 0.025% on the SELL side only
- Exchange transaction charges: ~0.00297% (NSE) on turnover
- SEBI fees: 0.0001% on turnover
- Stamp duty: 0.003% on the BUY side only
- GST: 18% on (brokerage + exchange txn charges)
- Slippage: assumed bps per side (market orders on breakouts pay the spread)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CostModel:
    brokerage_flat: float = 20.0
    brokerage_pct: float = 0.03
    stt_sell_pct: float = 0.025
    exch_txn_pct: float = 0.00297
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0
    slippage_pct_per_side: float = 0.03  # 3 bps each side

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "CostModel":
        return cls(**cfg) if cfg else cls()

    def _order_costs(self, turnover: float, side: str) -> float:
        brokerage = min(self.brokerage_flat, turnover * self.brokerage_pct / 100.0)
        exch = turnover * self.exch_txn_pct / 100.0
        sebi = turnover * self.sebi_pct / 100.0
        stt = turnover * self.stt_sell_pct / 100.0 if side == "sell" else 0.0
        stamp = turnover * self.stamp_buy_pct / 100.0 if side == "buy" else 0.0
        gst = (brokerage + exch) * self.gst_pct / 100.0
        slippage = turnover * self.slippage_pct_per_side / 100.0
        return brokerage + exch + sebi + stt + stamp + gst + slippage

    def round_trip_rupees(self, entry: float, exit_price: float, qty: int) -> float:
        """Total cost in rupees for buy at entry, sell at exit_price."""
        return self._order_costs(entry * qty, "buy") + self._order_costs(exit_price * qty, "sell")

    def round_trip_r(self, entry: float, exit_price: float, stop: float, qty: int) -> float:
        """Round-trip cost expressed in R (multiples of per-trade risk)."""
        risk_rupees = max((entry - stop) * qty, 1e-9)
        return self.round_trip_rupees(entry, exit_price, qty) / risk_rupees
