"""Vasicek ZCB options: sigma_p, golden call/put, put-call parity (call & put
computed independently), and the no-arbitrage sandwich + vega monotonicity."""
from __future__ import annotations

import numpy as np

from shortrate import bondopt as BO, vasicek as V
from shortrate.vasicek import VasicekParams

P = VasicekParams(0.3, 0.05, 0.02)
ARGS = dict(r0=0.03, T_O=1.0, T_B=4.0, K=0.85)


def test_sigma_p():
    assert np.isclose(BO.option_sigma_p(P, 1.0, 4.0), 0.0343069261610656, rtol=1e-12)


def test_call_golden():
    assert np.isclose(BO.zcb_call(P, **ARGS), 0.038118981303867023, rtol=1e-10)


def test_put_golden():
    assert np.isclose(BO.zcb_put(P, **ARGS), 0.001390000349248828, rtol=1e-10)


def test_put_call_parity():
    call = BO.zcb_call(P, **ARGS)
    put = BO.zcb_put(P, **ARGS)
    rhs = V.bond_price(P, 0.03, 4.0) - 0.85 * V.bond_price(P, 0.03, 1.0)
    assert np.isclose(call - put, rhs, rtol=1e-12)    # parity, not a tautology


def test_no_arb_sandwich_and_strike_monotonicity():
    call = BO.zcb_call(P, **ARGS)
    assert -1e-15 <= call <= V.bond_price(P, 0.03, 4.0) + 1e-15
    # strictly decreasing in strike K
    c80 = BO.zcb_call(P, 0.03, 1.0, 4.0, 0.80)
    c85 = BO.zcb_call(P, 0.03, 1.0, 4.0, 0.85)
    c90 = BO.zcb_call(P, 0.03, 1.0, 4.0, 0.90)
    assert c80 - c85 > 1e-12 and c85 - c90 > 1e-12


def test_call_increasing_in_vol():
    # vega is sign-definite (unlike dCall/dT_B); use it as the second monotonicity
    lo = BO.zcb_call(VasicekParams(0.3, 0.05, 0.01), **ARGS)
    hi = BO.zcb_call(VasicekParams(0.3, 0.05, 0.03), **ARGS)
    assert hi - lo > 1e-10


def test_put_positive_bounded():
    put = BO.zcb_put(P, **ARGS)
    assert -1e-12 <= put <= 0.85 * V.bond_price(P, 0.03, 1.0) + 1e-12


def test_degenerate_boundaries_return_intrinsic():
    # sigma_p == 0 at T_O==0, T_B==T_O, and kappa==0 -> deterministic intrinsic
    # (no ZeroDivisionError), and parity still holds
    for kw in (dict(r0=0.03, T_O=0.0, T_B=4.0, K=0.85),     # option expires now
               dict(r0=0.03, T_O=1.0, T_B=1.0, K=0.85)):    # bond matures at expiry
        call, put = BO.zcb_call(P, **kw), BO.zcb_put(P, **kw)
        rhs = V.bond_price(P, kw["r0"], kw["T_B"]) - kw["K"] * V.bond_price(P, kw["r0"], kw["T_O"])
        assert call >= 0.0 and put >= 0.0
        assert np.isclose(call - put, rhs, rtol=1e-12, atol=1e-15)
    # kappa == 0 (Brownian-motion limit) must not divide by zero
    p0 = VasicekParams(0.0, 0.05, 0.02)
    assert BO.option_sigma_p(p0, 1.0, 4.0) > 0.0
    assert BO.zcb_call(p0, 0.03, 1.0, 4.0, 0.85) >= 0.0
