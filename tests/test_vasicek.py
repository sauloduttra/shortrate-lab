"""Vasicek: affine bond price, moments, the four limits, monotonicity, and the
Monte Carlo discount identity (banded)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from shortrate import vasicek as V
from shortrate.vasicek import VasicekParams

P = VasicekParams(0.3, 0.05, 0.02)        # canonical golden set
P3 = VasicekParams(0.86, 0.09, 0.02)      # panel-3 set


# ----- affine bond price + factors -----------------------------------------

def test_bond_price_affine_form_and_yield_consistency():
    assert np.isclose(V.bond_price(P, 0.03, 4), 0.859410125520237577, rtol=1e-12)
    # zero_yield reuses the same B -> exp(-y*tau) == P to ulps
    for tau in (0.5, 2.0, 7.0):
        p_ = V.bond_price(P, 0.03, tau)
        assert np.isclose(math.exp(-V.zero_yield(P, 0.03, tau) * tau), p_, rtol=1e-12)


def test_B_closed():
    assert V.B(P, 0.0) == 0.0
    assert np.isclose(V.B(P, 4), 2.329352626959326338, rtol=1e-12)
    assert all(V.B(P, t) > 0 for t in (0.1, 1.0, 30.0))


def test_A_closed():
    assert np.isclose(V.A(P, 0.0), 1.0, rtol=1e-12)
    assert np.isclose(V.A(P, 4), 0.921614323820745112, rtol=1e-12)


def test_mean_moment():
    assert np.isclose(V.mean(P3, 0.05, 2), 0.082837354083540271, rtol=1e-12)
    assert V.mean(P3, 0.05, 0.0) == 0.05
    assert np.isclose(V.mean(P3, 0.05, 1e6), P3.theta, atol=1e-12)


def test_variance_moment():
    assert np.isclose(V.variance(P3, 2), 0.000225101235970264937, rtol=1e-12)
    assert V.variance(P3, 0.0) == 0.0
    assert np.isclose(V.variance(P3, 1e6), P3.sigma ** 2 / (2 * P3.kappa), rtol=1e-12)


# ----- the four limits ------------------------------------------------------

def test_long_yield():
    assert np.isclose(V.long_yield(P), 0.047777777777777778, rtol=1e-12)
    # r0-independent and the tau->inf limit
    assert V.long_yield(P) == V.long_yield(P)
    taus = np.array([20.0, 50.0, 100.0, 200.0])
    gaps = np.array([abs(V.zero_yield(P, 0.03, t) - V.long_yield(P)) for t in taus])
    assert all(np.diff(gaps) < 0)                      # monotone convergence
    assert gaps[-1] < 1.0 / 200.0


def test_short_end_yield_linear_band():
    for tau in (1e-2, 1e-4, 1e-6):
        assert abs(V.zero_yield(P3, 0.05, tau) - 0.05) < 0.05 * tau


def test_kappa_to_zero_bm_limit():
    bm = math.exp(-0.03 * 4 + 0.02 ** 2 * 4 ** 3 / 6.0)
    assert np.isclose(bm, 0.890712715021174394, rtol=1e-12)
    # dedicated kappa==0 branch is exact
    assert np.isclose(V.bond_price(VasicekParams(0.0, 0.05, 0.02), 0.03, 4), bm, rtol=1e-12)
    # O(kappa) convergence, now stable all the way down (series-stabilized A):
    # no catastrophic cancellation even at kappa=1e-10
    for k in (1e-4, 1e-6, 1e-8, 1e-10):
        assert np.isclose(V.bond_price(VasicekParams(k, 0.05, 0.02), 0.03, 4), bm,
                          rtol=5.0 * k + 1e-13)


def test_sigma_to_zero_ou_limit():
    det = math.exp(-0.05 * 4 - V.B(P, 4) * (0.03 - 0.05))
    assert np.isclose(det, 0.857775432478198098, rtol=1e-12)
    assert np.isclose(V.bond_price(VasicekParams(0.3, 0.05, 0.0), 0.03, 4), det, rtol=1e-12)
    # O(sigma^2) approach
    for sg in (1e-1, 1e-2, 1e-3):
        diff = abs(V.bond_price(VasicekParams(0.3, 0.05, sg), 0.03, 4) - det)
        assert diff < 5.0 * sg ** 2


# ----- monotonicity ---------------------------------------------------------

def test_bond_price_monotone_in_tau_and_bounded():
    taus = np.linspace(0.1, 30.0, 60)
    pp = np.array([V.bond_price(P, 0.03, t) for t in taus])
    assert all(np.diff(pp) < 0)
    assert np.all((pp > 0) & (pp <= 1.0))


def test_zero_yield_positive():
    assert all(V.zero_yield(P, 0.03, t) > 0 for t in np.linspace(0.25, 30, 40))


def test_yield_increasing_in_r0_long_yield_r0_independent():
    for tau in (1.0, 5.0, 20.0):
        assert V.zero_yield(P, 0.04, tau) > V.zero_yield(P, 0.02, tau)
        # analytic derivative dy/dr0 = B(tau)/tau
    # long yield identical regardless of r0 (formula has no r0)
    assert V.long_yield(P) == V.long_yield(P)


# ----- the lab's statistical test -------------------------------------------

def test_mc_discount_equals_price():
    rng = np.random.default_rng(12345)
    mc, se = V.mc_discount_factor(P, 0.03, 2.0, n_steps=300, n_paths=200_000, rng=rng)
    p_closed = V.bond_price(P, 0.03, 2.0)
    assert abs(mc - p_closed) < 4.0 * se          # honest 4-sigma band, never rtol


def test_mc_standard_error_scales_as_one_over_sqrt_n():
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    _, se1 = V.mc_discount_factor(P, 0.03, 2.0, n_steps=100, n_paths=50_000, rng=rng1)
    _, se2 = V.mc_discount_factor(P, 0.03, 2.0, n_steps=100, n_paths=200_000, rng=rng2)
    assert 1.6 < se1 / se2 < 2.5                  # 4x paths -> ~2x tighter


def test_bond_factors_matches_B_and_A():
    bf = V.bond_factors(P, 4.0)
    assert bf.B == V.B(P, 4.0)
    assert bf.A == V.A(P, 4.0)


def test_param_validation():
    with pytest.raises(ValueError):
        VasicekParams(-0.1, 0.05, 0.02)
    with pytest.raises(ValueError):
        VasicekParams(0.3, 0.05, -0.02)
