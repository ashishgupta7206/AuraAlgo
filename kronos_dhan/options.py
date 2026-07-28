"""Options-based probability layer.

Option IV empirically carries the most information about future volatility
(outperforms time-series models). This module converts Dhan's option chain
(IV + greeks per strike) into market-implied quantities for the breakout trade:

- atm_iv                annualized ATM implied volatility (%)
- implied_move_pct      expected |move| to expiry implied by ATM IV
- p_above_target        risk-neutral P(spot > target at expiry)  = N(d2)
- p_below_stop          risk-neutral P(spot < stop at expiry)    = N(-d2)
- pcr_oi                put/call open-interest ratio (positioning)
- iv_skew_pct           OTM-put IV minus OTM-call IV (crash-fear skew)

These feed the meta-model as `opt_*` features and (optionally) a hard sanity
gate: don't buy a breakout whose target the options market prices as
near-unreachable. All values are None-safe: if a symbol has no F&O contracts
or the chain call fails, features come back NaN and nothing breaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from .dhan_client import DhanClient, DhanError

SEG_CANDIDATES = ["NSE_EQ", "NSE_FNO", "IDX_I"]  # first that answers wins, cached


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def prob_above(spot: float, strike: float, sigma_ann: float, t_years: float,
               r: float = 0.065) -> float:
    """Risk-neutral P(S_T > strike): N(d2) under Black-Scholes."""
    if spot <= 0 or strike <= 0 or sigma_ann <= 0 or t_years <= 0:
        return float("nan")
    st = sigma_ann * math.sqrt(t_years)
    d2 = (math.log(spot / strike) + (r - 0.5 * sigma_ann**2) * t_years) / st
    return norm_cdf(d2)


@dataclass
class OptionsView:
    expiry: str
    days_to_expiry: float
    atm_iv: float               # %
    implied_move_pct: float     # expected |move| to expiry, %
    p_above_target: float
    p_below_stop: float
    pcr_oi: float
    iv_skew_pct: float

    def features(self) -> dict[str, float]:
        return {
            "opt_atm_iv": self.atm_iv,
            "opt_implied_move_pct": self.implied_move_pct,
            "opt_p_above_target": self.p_above_target,
            "opt_p_below_stop": self.p_below_stop,
            "opt_pcr_oi": self.pcr_oi,
            "opt_iv_skew_pct": self.iv_skew_pct,
            "opt_days_to_expiry": self.days_to_expiry,
        }


class OptionsAnalyzer:
    def __init__(self, client: DhanClient, cfg: dict):
        self.client = client
        self.cfg = cfg.get("options", {}) or {}
        self.r = float(self.cfg.get("risk_free_rate", 0.065))
        self._seg_cache: dict[str, str] = {}
        self._expiry_cache: dict[str, str] = {}

    # ------------------------------------------------------------------
    def _resolve(self, security_id: str) -> tuple[str, str] | None:
        """(segment, nearest expiry) for an underlying, or None if no F&O."""
        if security_id in self._seg_cache:
            return self._seg_cache[security_id], self._expiry_cache[security_id]
        segs = [self.cfg.get("underlying_seg")] if self.cfg.get("underlying_seg") else SEG_CANDIDATES
        for seg in segs:
            try:
                expiries = self.client.expiry_list(int(security_id), seg)
            except (DhanError, ValueError):
                continue
            expiries = sorted(e for e in expiries if e)
            if expiries:
                self._seg_cache[security_id] = seg
                self._expiry_cache[security_id] = expiries[0]
                return seg, expiries[0]
        return None

    # ------------------------------------------------------------------
    def view(self, security_id: str, target: float, stop: float) -> OptionsView | None:
        resolved = self._resolve(security_id)
        if resolved is None:
            return None
        seg, expiry = resolved
        try:
            data = self.client.option_chain(int(security_id), seg, expiry)
        except DhanError:
            return None
        spot = float(data.get("last_price") or 0)
        oc = data.get("oc") or {}
        if spot <= 0 or not oc:
            return None

        strikes = sorted(float(k) for k in oc.keys())
        atm = min(strikes, key=lambda k: abs(k - spot))

        def leg(strike: float, side: str) -> dict:
            return (oc.get(f"{strike:.6f}") or oc.get(str(strike)) or {}).get(side) or {}

        ivs = [leg(atm, s).get("implied_volatility") for s in ("ce", "pe")]
        ivs = [float(v) for v in ivs if v]
        if not ivs:
            return None
        atm_iv = float(np.mean(ivs))                      # e.g. 14.2 (%)
        sigma = atm_iv / 100.0

        dte = max((datetime.strptime(expiry, "%Y-%m-%d").date() - date.today()).days, 0) + 0.5
        t = dte / 365.0
        implied_move_pct = sigma * math.sqrt(t) * 100.0

        p_up = prob_above(spot, target, sigma, t, self.r)
        p_dn = 1.0 - prob_above(spot, stop, sigma, t, self.r)

        ce_oi = sum(float(leg(k, "ce").get("oi") or 0) for k in strikes)
        pe_oi = sum(float(leg(k, "pe").get("oi") or 0) for k in strikes)
        pcr = pe_oi / ce_oi if ce_oi > 0 else float("nan")

        # ~3% OTM skew
        put_k = min(strikes, key=lambda k: abs(k - spot * 0.97))
        call_k = min(strikes, key=lambda k: abs(k - spot * 1.03))
        put_iv = leg(put_k, "pe").get("implied_volatility")
        call_iv = leg(call_k, "ce").get("implied_volatility")
        skew = (float(put_iv) - float(call_iv)) if put_iv and call_iv else float("nan")

        return OptionsView(
            expiry=expiry, days_to_expiry=dte, atm_iv=atm_iv,
            implied_move_pct=round(implied_move_pct, 3),
            p_above_target=round(p_up, 4), p_below_stop=round(p_dn, 4),
            pcr_oi=round(pcr, 3) if not math.isnan(pcr) else pcr,
            iv_skew_pct=round(skew, 3) if not math.isnan(skew) else skew,
        )
