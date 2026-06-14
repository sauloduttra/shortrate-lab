"""Curve layer: yield round-trip, FD-vs-analytic forward, par yield, and the
two-sided calibration check (loose params / tight fitted yields)."""
from __future__ import annotations

import math

import numpy as np

from shortrate import curve as CV, vasicek as V
from shortrate.curve import calibrate_vasicek, instantaneous_forward, par_yield, zero_yield
from shortrate.vasicek import VasicekParams

P3 = VasicekParams(0.86, 0.09, 0.02)


def test_zero_yield_definition_round_trip():
    p_ = V.bond_price(P3, 0.05, 1)
    assert np.isclose(zero_yield(p_, 1), 0.0631336058855703, rtol=1e-12)
    for tau in (0.5, 2.0, 10.0):
        pp = V.bond_price(P3, 0.05, tau)
        assert np.isclose(math.exp(-zero_yield(pp, tau) * tau), pp, rtol=1e-12)


def test_forward_fd_vs_analytic():
    f_an = CV.vasicek_forward(P3, 0.05, 3)
    assert np.isclose(f_an, 0.086738051820795223, rtol=1e-12)
    f_fd = instantaneous_forward(lambda T: V.bond_price(P3, 0.05, T), 3.0, h=1e-6)
    assert np.isclose(f_fd, f_an, atol=1e-6)          # O(h^2), not 1e-12


def test_forward_short_end():
    assert abs(CV.vasicek_forward(P3, 0.05, 1e-4) - 0.05) < 2e-4


def test_par_yield_convention():
    prices = [math.exp(-0.05 * t) for t in (0.5, 1.0, 1.5, 2.0)]
    assert np.isclose(par_yield(prices, 0.5), 0.050630241048857716, rtol=1e-12)
    assert par_yield(prices, 0.5) > 0.05             # par above the cc-zero


def test_calibration_roundtrip_loose_params():
    taus = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    r0 = 0.05
    y_obs = np.array([V.zero_yield(P3, r0, t) for t in taus])
    res = calibrate_vasicek(taus, y_obs, r0, x0=(0.8, 0.085, 0.022))
    assert res.success
    assert np.isclose(res.params.kappa, 0.86, rtol=1e-4)
    assert np.isclose(res.params.theta, 0.09, rtol=1e-4)
    assert np.isclose(res.params.sigma, 0.02, rtol=1e-4)


def test_calibration_fitted_yields_tight_at_global_min():
    taus = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    r0 = 0.05
    y_obs = np.array([V.zero_yield(P3, r0, t) for t in taus])
    res = calibrate_vasicek(taus, y_obs, r0, x0=(0.85, 0.089, 0.0201))   # near truth
    y_fit = np.array([V.zero_yield(res.params, r0, t) for t in taus])
    assert np.max(np.abs(y_fit - y_obs)) < 1e-9       # tight at the global min


def test_zero_curve_yields_property():
    taus = np.array([1.0, 2.0, 5.0])
    prices = np.array([V.bond_price(P3, 0.05, t) for t in taus])
    zc = CV.ZeroCurve(taus, prices)
    expected = np.array([V.zero_yield(P3, 0.05, t) for t in taus])
    assert np.allclose(zc.yields, expected, rtol=1e-12)
