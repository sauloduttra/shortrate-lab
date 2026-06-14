"""European options on a Vasicek zero-coupon bond (closed form).

Because rates are Gaussian, the forward bond price is lognormal and a ZCB option
has a Black-style closed form.  The option volatility uses ``B`` at the
*residual* tenor ``T_B - T_O`` (the bond's remaining life at expiry) times the
square root of the integrated short-rate variance up to expiry ``T_O``.

The call and the put are each computed from their OWN ``Phi`` terms (the put is
NOT defined as ``call - forward``), so put-call parity is a genuine test rather
than an algebraic tautology.

Identities the test suite pins:

    sigma_p == sigma B(T_B - T_O) sqrt((1 - e^(-2 kappa T_O))/(2 kappa))
    Call    == P(0,T_B) Phi(h) - K P(0,T_O) Phi(h - sigma_p)
    Call - Put == P(0,T_B) - K P(0,T_O)          (parity, via Phi(h)+Phi(-h)=1)
    0 <= Call <= P(0,T_B) ;  Call strictly decreasing in K
"""
from __future__ import annotations

import math

from scipy.stats import norm

from shortrate.vasicek import VasicekParams, B, bond_price



# ---------------------------------------------------------------------------
#  Option volatility
# ---------------------------------------------------------------------------
def option_sigma_p(p: VasicekParams, T_O: float, T_B: float) -> float:
    """Black-style volatility of the forward bond price:
    ``sigma_p = sigma * B(T_B - T_O) * sqrt((1 - e^(-2 kappa T_O))/(2 kappa))``.

    Uses ``B`` at the RESIDUAL tenor ``T_B - T_O``, not at ``T_B``.  The
    ``kappa == 0`` limit of the integrated-variance factor is ``T_O``."""
    if p.kappa == 0.0:
        var_int = T_O
    else:
        var_int = -math.expm1(-2.0 * p.kappa * T_O) / (2.0 * p.kappa)
    return p.sigma * B(p, T_B - T_O) * math.sqrt(var_int)


def _h(p: VasicekParams, r0: float, T_O: float, T_B: float, K: float,
       sig_p: float) -> float:
    p_tb = bond_price(p, r0, T_B)
    p_to = bond_price(p, r0, T_O)
    return math.log(p_tb / (K * p_to)) / sig_p + 0.5 * sig_p



# ---------------------------------------------------------------------------
#  Call / put (independent Black-style forms)
# ---------------------------------------------------------------------------
def zcb_call(p: VasicekParams, r0: float, T_O: float, T_B: float, K: float) -> float:
    """European call expiring at ``T_O`` on a ZCB maturing ``T_B > T_O``, strike
    ``K``:  ``Call = P(0,T_B) Phi(h) - K P(0,T_O) Phi(h - sigma_p)``.

    Degenerate ``sigma_p == 0`` (``T_O == 0`` or ``T_B == T_O``) returns the
    deterministic intrinsic value ``max(P(0,T_B) - K P(0,T_O), 0)`` — the
    ``sigma_p -> 0`` limit of the Black formula."""
    sig_p = option_sigma_p(p, T_O, T_B)
    if sig_p <= 0.0:
        return max(bond_price(p, r0, T_B) - K * bond_price(p, r0, T_O), 0.0)
    h = _h(p, r0, T_O, T_B, K, sig_p)
    return (bond_price(p, r0, T_B) * norm.cdf(h)
            - K * bond_price(p, r0, T_O) * norm.cdf(h - sig_p))


def zcb_put(p: VasicekParams, r0: float, T_O: float, T_B: float, K: float) -> float:
    """European put, computed DIRECTLY from its own Black-style formula (not as
    ``call - forward``), so parity is a real cross-check:
    ``Put = K P(0,T_O) Phi(-(h - sigma_p)) - P(0,T_B) Phi(-h)``.  Degenerate
    ``sigma_p == 0`` returns ``max(K P(0,T_O) - P(0,T_B), 0)``."""
    sig_p = option_sigma_p(p, T_O, T_B)
    if sig_p <= 0.0:
        return max(K * bond_price(p, r0, T_O) - bond_price(p, r0, T_B), 0.0)
    h = _h(p, r0, T_O, T_B, K, sig_p)
    return (K * bond_price(p, r0, T_O) * norm.cdf(-(h - sig_p))
            - bond_price(p, r0, T_B) * norm.cdf(-h))
