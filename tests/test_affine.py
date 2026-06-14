"""Affine framework: the ODE solution reproduces both closed forms (the central
cross-module identity), the tau=0 boundary, b-saturation, and the Vasicek/CIR
duality."""
from __future__ import annotations

import math

import numpy as np

from shortrate import affine as AF, cir as C, vasicek as V
from shortrate.affine import (
    affine_bond_price, affine_zero_yield, cir_to_affine, solve_ab,
    vasicek_to_affine,
)

VP = V.VasicekParams(0.86, 0.09, 0.02)
CP = C.CIRParams(0.5, 0.06, 0.1)


# ----- THE central identity: ODE reproduces the closed forms ----------------

def test_affine_reproduces_vasicek():
    ap = vasicek_to_affine(VP)
    for tau in (0.5, 1.0, 5.0, 10.0):
        p_aff = affine_bond_price(ap, 0.05, tau)
        p_cf = V.bond_price(VP, 0.05, tau)
        assert abs(p_aff - p_cf) / p_cf < 1e-8
        a, b = solve_ab(ap, tau)
        assert np.isclose(b, V.B(VP, tau), rtol=1e-8)        # b == B_closed
        assert np.isclose(math.exp(-a), V.A(VP, tau), rtol=1e-8)   # exp(-a) == A


def test_affine_reproduces_cir():
    ap = cir_to_affine(CP)
    for tau in (0.5, 1.0, 5.0, 10.0):
        p_aff = affine_bond_price(ap, 0.04, tau)
        p_cf = C.bond_price(CP, 0.04, tau)
        assert abs(p_aff - p_cf) / p_cf < 1e-8
        a, b = solve_ab(ap, tau)
        assert np.isclose(b, C.B(CP, tau), rtol=1e-8)
        assert np.isclose(math.exp(-a), C.A(CP, tau), rtol=1e-8)


def test_affine_golden_prices():
    assert np.isclose(V.bond_price(VP, 0.05, 1), 0.938818033694778, rtol=1e-12)
    assert np.isclose(affine_bond_price(vasicek_to_affine(VP), 0.05, 1),
                      0.938818033694778, rtol=1e-8)
    assert np.isclose(C.bond_price(CP, 0.04, 5), 0.770281316614372, rtol=1e-12)
    assert np.isclose(affine_bond_price(cir_to_affine(CP), 0.04, 5),
                      0.770281316614372, rtol=1e-8)


def test_affine_zero_yield_reproduces_closed_forms():
    for tau in (0.5, 1.0, 5.0, 10.0):
        assert np.isclose(affine_zero_yield(vasicek_to_affine(VP), 0.05, tau),
                          V.zero_yield(VP, 0.05, tau), rtol=1e-8)
        assert np.isclose(affine_zero_yield(cir_to_affine(CP), 0.04, tau),
                          C.zero_yield(CP, 0.04, tau), rtol=1e-8)


def test_tau_zero_boundary_exact():
    assert affine_bond_price(vasicek_to_affine(VP), 0.05, 0.0) == 1.0
    assert affine_bond_price(cir_to_affine(CP), 0.04, 0.0) == 1.0


def test_b_saturates_not_explodes():
    ap = vasicek_to_affine(VP)
    bs = np.array([solve_ab(ap, t)[1] for t in (1, 5, 10, 20, 50)])
    assert all(np.diff(bs) > 0)                      # increasing
    assert np.all(bs < 1.0 / ap.beta + 1e-9)         # bounded by 1/beta (nu=0)


def test_vasicek_cir_duality():
    av = vasicek_to_affine(VP)
    ac = cir_to_affine(CP)
    assert av.nu == 0.0 and av.delta == VP.sigma ** 2
    assert ac.delta == 0.0 and ac.nu == CP.sigma ** 2
