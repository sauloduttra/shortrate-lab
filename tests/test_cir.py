"""CIR: affine price with the (kappa+gamma) grouping, state-dependent variance,
Feller positivity, the sigma->0 limit, and exact-sampler moment checks."""
from __future__ import annotations

import math

import numpy as np
import pytest

from shortrate import cir as C, vasicek as V
from shortrate.cir import CIRParams

P = CIRParams(0.5, 0.06, 0.1)             # panel-3 Feller-satisfied set


# ----- affine bond price ----------------------------------------------------

def test_bond_price_affine_form():
    assert C.bond_price(P, 0.04, 0.0) == 1.0
    assert np.isclose(C.bond_price(P, 0.04, 1), 0.956751217293667935, rtol=1e-12)
    assert np.isclose(C.bond_price(P, 0.04, 5), 0.770281316614372, rtol=1e-12)


def test_gamma():
    assert np.isclose(C.gamma(P), 0.519615242270663188, rtol=1e-12)
    assert C.gamma(P) >= P.kappa
    assert abs(C.gamma(CIRParams(0.5, 0.06, 1e-6)) - 0.5) < 1e-11


def test_B_closed_grouping():
    assert C.B(P, 0.0) == 0.0
    assert np.isclose(C.B(P, 1), 0.785916751240100, rtol=1e-12)
    # tau->inf limit 2/(kappa+gamma) (overflow-safe form, evaluate at large tau)
    assert np.isclose(C.B(P, 1000.0), 2.0 / (P.kappa + C.gamma(P)), rtol=1e-9)


def test_A_log_form():
    assert np.isclose(C.A(P, 0.0), 1.0, rtol=1e-12)
    assert np.isclose(C.A(P, 1), 0.987306044327134, rtol=1e-12)
    # log form stays finite where the price is tiny
    assert math.isfinite(C._ln_A(P, 400.0))
    assert np.isclose(C._ln_A(P, 1), math.log(C.A(P, 1)), rtol=1e-12)


def test_long_yield_grouping():
    assert np.isclose(C.long_yield(P), 0.058845726811989564, rtol=1e-12)
    # tau->inf convergence, independent of r
    for r in (0.02, 0.08):
        assert abs(C.zero_yield(P, r, 400.0) - C.long_yield(P)) < 1.0 / 400.0


def test_short_end_yield():
    for tau in (1e-1, 1e-2, 1e-4):
        assert abs(C.zero_yield(P, 0.04, tau) - 0.04) < 0.05 * tau


# ----- moments (variance is STATE-DEPENDENT) --------------------------------

def test_expected_rate():
    assert np.isclose(C.expected_rate(P, 0.04, 1), 0.0478693868057473, rtol=1e-12)
    assert C.expected_rate(P, 0.04, 0.0) == 0.04
    assert np.isclose(C.expected_rate(P, 0.04, 1e3), P.theta, atol=1e-12)


def test_variance_state_dependent():
    assert np.isclose(C.variance_rate(P, 0.04, 1), 0.000283811847880658166, rtol=1e-12)
    assert C.variance_rate(P, 0.04, 0.0) == 0.0
    assert np.isclose(C.variance_rate(P, 0.04, 1e3),
                      P.theta * P.sigma ** 2 / (2 * P.kappa), rtol=1e-12)
    # the r0 term makes it differ from a (wrong) Vasicek-style reuse
    assert C.variance_rate(P, 0.10, 1) != C.variance_rate(P, 0.02, 1)


def test_sigma_to_zero_ou_limit():
    p_det = math.exp(-0.06 * 4 - ((1 - math.exp(-0.5 * 4)) / 0.5) * (0.04 - 0.06))
    assert np.isclose(p_det, 0.814310601586950, rtol=1e-12)
    # O(sigma^2) convergence where it dominates the ~1e-9 roundoff floor
    for sg in (1e-1, 1e-2, 1e-3):
        diff = abs(C.bond_price(CIRParams(0.5, 0.06, sg), 0.04, 4) - p_det)
        assert diff < 0.2 * sg ** 2
    # below ~1e-3 float roundoff in the log-form A dominates: still converged,
    # just floored (corrected identity: do not assert C*sigma^2 here)
    assert abs(C.bond_price(CIRParams(0.5, 0.06, 1e-4), 0.04, 4) - p_det) < 1e-8


# ----- Feller + positivity --------------------------------------------------

def test_feller_predicate_and_positivity():
    assert C.feller_satisfied(P) is True                     # 0.06 >= 0.01
    assert C.feller_satisfied(CIRParams(0.5, 0.06, 0.4)) is False   # 0.06 < 0.16
    rng = np.random.default_rng(1)
    paths = C.sample_exact(P, 0.04, dt=0.05, n_steps=40, n_paths=2000, rng=rng)
    assert np.all(paths > 0.0)
    assert 4 * P.kappa * P.theta / P.sigma ** 2 >= 2.0       # df >= 2 under Feller


# ----- exact-sampler moment match (statistical) -----------------------------

def test_moments_match_sampler():
    rng = np.random.default_rng(2)
    t = 1.0
    paths = C.sample_exact(P, 0.04, dt=t, n_steps=1, n_paths=100_000, rng=rng)
    last = paths[:, -1]
    emp_mean, emp_var = last.mean(), last.var(ddof=1)
    se = last.std(ddof=1) / math.sqrt(100_000)
    assert abs(emp_mean - C.expected_rate(P, 0.04, t)) < 4 * se
    assert np.isclose(emp_var, C.variance_rate(P, 0.04, t), rtol=0.05)   # 5% band


def test_mc_bond_price():
    rng = np.random.default_rng(3)
    mc, se = C.mc_bond_price(P, 0.04, 2.0, n_steps=120, n_paths=60_000, rng=rng)
    assert abs(mc - C.bond_price(P, 0.04, 2.0)) < 4 * se


# ----- monotonicity + cross-model -------------------------------------------

def test_bond_monotone_positive():
    taus = np.linspace(0.1, 30.0, 50)
    for r in (0.0, 0.02, 0.1):
        pp = np.array([C.bond_price(P, r, t) for t in taus])
        assert all(np.diff(pp) < 0)
        assert np.all((pp > 0) & (pp <= 1.0 + 1e-12))


def test_bond_decreasing_in_r():
    assert C.bond_price(P, 0.02, 5) > C.bond_price(P, 0.04, 5) > C.bond_price(P, 0.08, 5)


def test_cross_vasicek_cir_same_mean_diff_variance():
    vp = V.VasicekParams(0.5, 0.05, 0.1)
    cp = CIRParams(0.5, 0.05, 0.1)
    assert np.isclose(C.expected_rate(cp, 0.02, 1), V.mean(vp, 0.02, 1), rtol=1e-12)
    assert not np.isclose(C.variance_rate(cp, 0.02, 1), V.variance(vp, 1))


def test_param_validation():
    with pytest.raises(ValueError):
        CIRParams(0.0, 0.06, 0.1)
    with pytest.raises(ValueError):
        CIRParams(0.5, -0.01, 0.1)
    with pytest.raises(ValueError):
        CIRParams(0.5, 0.06, 0.0)
