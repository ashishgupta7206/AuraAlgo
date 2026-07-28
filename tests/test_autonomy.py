"""Offline tests: options probability math, chain parsing, PSI drift, auto-halt.

Run:  python tests/test_autonomy.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kronos_dhan.ml.drift import DRIFT, STABLE, DriftMonitor, psi
from kronos_dhan.options import OptionsAnalyzer, prob_above

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


# ----------------------------------------------------------------------
# 1. Black-Scholes N(d2) probability math
# ----------------------------------------------------------------------
p_atm = prob_above(100, 100, 0.20, 30 / 365, r=0.0)
check("options: P(above ATM strike) ~ slightly under 0.5", 0.44 < p_atm < 0.50, f"{p_atm:.4f}")

p_far = prob_above(100, 130, 0.20, 7 / 365, r=0.065)
check("options: far target near-zero prob in a week", p_far < 0.01, f"{p_far:.6f}")

p_low = prob_above(100, 90, 0.25, 30 / 365, r=0.065)
check("options: deep support very likely to hold", p_low > 0.90, f"{p_low:.4f}")

check("options: higher IV raises far-target prob",
      prob_above(100, 110, 0.40, 14 / 365) > prob_above(100, 110, 0.15, 14 / 365))

# ----------------------------------------------------------------------
# 2. Chain parsing via a fake client
# ----------------------------------------------------------------------
class FakeChainClient:
    def expiry_list(self, scrip, seg):
        if seg != "NSE_EQ":
            raise ValueError("wrong seg")
        return ["2026-07-31", "2026-08-28"]

    def option_chain(self, scrip, seg, expiry):
        strikes = {}
        for k in range(90, 115, 5):
            strikes[f"{float(k):.6f}"] = {
                "ce": {"implied_volatility": 22.0 + (k - 100) * 0.1, "oi": 1000 + k,
                       "last_price": max(100 - k, 0.5) + 2.0,
                       "greeks": {"delta": 0.5}},
                "pe": {"implied_volatility": 24.0 - (k - 100) * 0.1, "oi": 1500 + k,
                       "last_price": max(k - 100, 0.5) + 2.0,
                       "greeks": {"delta": -0.5}},
            }
        return {"last_price": 101.0, "oc": strikes}


cfg = {"options": {"enabled": True, "risk_free_rate": 0.065}}
an = OptionsAnalyzer(FakeChainClient(), cfg)
ov = an.view("123", target=106.0, stop=98.0)
check("options: view built from chain", ov is not None, f"{ov}")
if ov:
    check("options: ATM IV read (~23%)", 20 < ov.atm_iv < 26, f"{ov.atm_iv}")
    check("options: probabilities in (0,1)",
          0 < ov.p_above_target < 1 and 0 < ov.p_below_stop < 1,
          f"up={ov.p_above_target} dn={ov.p_below_stop}")
    check("options: PCR computed", ov.pcr_oi > 1.0, f"{ov.pcr_oi}")
    check("options: put skew positive (fear)", ov.iv_skew_pct > 0, f"{ov.iv_skew_pct}")
    feats = ov.features()
    check("options: 7 opt_* features", len(feats) == 7 and all(k.startswith("opt_") for k in feats))

# graceful failure for non-F&O symbol
class NoFnoClient:
    def expiry_list(self, scrip, seg):
        raise ValueError("no options")


check("options: non-F&O symbol degrades to None",
      OptionsAnalyzer(NoFnoClient(), cfg).view("999", 106, 98) is None)

# ----------------------------------------------------------------------
# 3. PSI drift monitor
# ----------------------------------------------------------------------
rng = np.random.default_rng(3)
ref = pd.DataFrame({"a": rng.normal(0, 1, 2000), "b": rng.uniform(0, 10, 2000)})
mon = DriftMonitor().fit(ref)

same = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.uniform(0, 10, 300)})
score_same, verdict_same, _ = mon.score(same)
check("drift: same distribution -> stable", verdict_same == STABLE, f"psi={score_same:.3f}")

shifted = pd.DataFrame({"a": rng.normal(2.5, 1, 300), "b": rng.uniform(5, 15, 300)})
score_shift, verdict_shift, per = mon.score(shifted)
check("drift: shifted distribution -> drift", verdict_shift == DRIFT, f"psi={score_shift:.3f}")
check("drift: per-feature scores ranked", per.iloc[0] >= per.iloc[-1])
check("drift: psi() nan-safe on tiny samples", np.isnan(psi(ref["a"].values[:10], same["a"].values)))

# ----------------------------------------------------------------------
# 4. Auto-halt circuit breaker (no network needed)
# ----------------------------------------------------------------------
import kronos_dhan.evaluator as ev_mod
import kronos_dhan.trader as trader_mod

tmp = Path(tempfile.mkdtemp(prefix="kd_halt_"))
ev_mod.KILL_SWITCH = tmp / "KILL_SWITCH"
halt_cfg = {"risk": {"auto_halt_trades": 5, "auto_halt_ev": -0.30}}

ok = ev_mod.apply_auto_halt(halt_cfg, {"recent": [0.5, -1.0, 2.0, -1.0, 0.8]})
check("auto-halt: healthy EV -> no halt", not ok and not ev_mod.KILL_SWITCH.exists())

bad = ev_mod.apply_auto_halt(halt_cfg, {"recent": [-1.0, -1.0, -1.0, 0.5, -1.0]})
check("auto-halt: broken EV -> KILL_SWITCH created", bad and ev_mod.KILL_SWITCH.exists(),
      ev_mod.KILL_SWITCH.read_text(encoding="utf-8").splitlines()[1] if ev_mod.KILL_SWITCH.exists() else "")

few = ev_mod.apply_auto_halt(halt_cfg, {"recent": [-1.0, -1.0]})
check("auto-halt: too few trades -> no action", not few)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILED: {FAILURES}")
    sys.exit(1)
print("Autonomy tests passed.")
