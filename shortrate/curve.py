"""Curve / discount-factor layer over a model's bond prices.

Model-agnostic transforms — zero yield, instantaneous forward, par yield — plus
least-squares calibration of Vasicek to an observed zero curve.  The forward is
provided two ways: a closed-form ``vasicek_forward`` and a model-agnostic
central-difference ``instantaneous_forward``, and the test pins one against the
other.

Calibration caveat (an adversarial finding): the Vasicek yield-curve Jacobian is
ill-conditioned (cond ~1.5e3), so full 3-parameter recovery is fragile.  It is
tested two ways — a near-truth/loose-tolerance *parameter* round-trip, and a
robust tight-tolerance *fitted-yields* identity at the global optimum.

Identities the test suite pins:

    zero_yield(P, tau) == -ln P/tau ;  exp(-y tau) == P                 (round-trip)
    instantaneous_forward(-ln P, T) == vasicek_forward(T)              (FD vs analytic, O(h^2))
    par_yield: c dt sum(P_i) + P_N == 1
    on-model calibration at the global min: fitted yields == observed yields (tight)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from shortrate.vasicek import VasicekParams, zero_yield as vasicek_zero_yield



# ---------------------------------------------------------------------------
#  Yields
# ---------------------------------------------------------------------------
def zero_yield(price: float, tau: float) -> float:
    """Definitional zero yield from one discount factor: ``y = -ln(price)/tau``.
    Short-end limit ``y -> r0`` as ``tau -> 0``."""
    return -math.log(price) / tau


@dataclass(frozen=True)
class ZeroCurve:
    """A discount-factor curve; ``.yields`` returns ``-ln(prices)/taus``."""
    taus: np.ndarray
    prices: np.ndarray

    @property
    def yields(self) -> np.ndarray:
        return -np.log(np.asarray(self.prices)) / np.asarray(self.taus)



# ---------------------------------------------------------------------------
#  Instantaneous forward
# ---------------------------------------------------------------------------
def instantaneous_forward(price_fn: Callable[[float], float], T: float,
                          h: float = 1e-6) -> float:
    """Model-agnostic instantaneous forward ``f(0, T) = -d/dT ln P(0, T)`` via a
    central difference.  Truncation is O(h^2) (relerr ~2e-10 at h=1e-6), so the
    test bands it at ``atol ~1e-6``, never 1e-12."""
    return (math.log(price_fn(T - h)) - math.log(price_fn(T + h))) / (2.0 * h)


def vasicek_forward(p: VasicekParams, r0: float, T: float) -> float:
    """Analytic Vasicek instantaneous forward ``f(0, T) = -d/dT ln P(0, T)``:
    ``r0 e^(-kT) + theta(1 - e^(-kT)) - (sigma^2/(2 k^2))(1 - e^(-kT))^2``;
    ``f(0, 0) = r0``."""
    e = math.exp(-p.kappa * T)
    return (r0 * e + p.theta * (1.0 - e)
            - p.sigma * p.sigma / (2.0 * p.kappa ** 2) * (1.0 - e) ** 2)



# ---------------------------------------------------------------------------
#  Par yield
# ---------------------------------------------------------------------------
def par_yield(prices: Sequence[float], dt: float) -> float:
    """Annualized par coupon ``c`` solving ``c dt sum_i P_i + P_N = 1`` for a
    bond paying ``c dt`` at equally-spaced dates (step ``dt``); ``prices[-1]``
    is the maturity discount factor."""
    prices = np.asarray(prices, dtype=float)
    return float((1.0 - prices[-1]) / (dt * prices.sum()))


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted ``(kappa, theta, sigma)``, final least-squares cost, success flag."""
    params: VasicekParams
    cost: float
    success: bool



# ---------------------------------------------------------------------------
#  Calibration
# ---------------------------------------------------------------------------
def calibrate_vasicek(taus: np.ndarray, y_obs: np.ndarray, r0: float,
                      x0: tuple[float, float, float],
                      fix_kappa: Optional[float] = None) -> CalibrationResult:
    """Fit ``(kappa, theta, sigma)`` to observed zero yields by least squares.

    ILL-CONDITIONED: start near the truth (or pass ``fix_kappa``) for a
    parameter round-trip; the robust check is that the *fitted yields* match the
    observed yields at the global minimum."""
    taus = np.asarray(taus, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)

    def residual(x):
        kappa = fix_kappa if fix_kappa is not None else x[0]
        theta, sigma = (x[0], x[1]) if fix_kappa is not None else (x[1], x[2])
        p = VasicekParams(kappa, theta, abs(sigma))
        return np.array([vasicek_zero_yield(p, r0, t) - yo
                         for t, yo in zip(taus, y_obs)])

    start = (x0[1], x0[2]) if fix_kappa is not None else x0
    sol = least_squares(residual, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if fix_kappa is not None:
        fitted = VasicekParams(fix_kappa, sol.x[0], abs(sol.x[1]))
    else:
        fitted = VasicekParams(sol.x[0], sol.x[1], abs(sol.x[2]))
    return CalibrationResult(params=fitted, cost=float(sol.cost), success=bool(sol.success))
