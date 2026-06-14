"""Vasicek (1977) Gaussian short-rate model.

The short rate is an Ornstein-Uhlenbeck process under the risk-neutral measure:

    dr = kappa (theta - r) dt + sigma dW

It is the simplest *affine* term-structure model: the zero-coupon bond price is
``P(0, tau) = A(tau) * exp(-B(tau) * r0)`` with B, A in closed form.  Rates are
Gaussian (can go negative) — the price of analytic tractability.

Numerics: ``B`` uses ``-expm1(-kappa*tau)/kappa`` so it stays accurate as
``kappa*tau -> 0``; ``zero_yield`` reuses the *same* ``B`` so price and yield
agree to ulps.  ``kappa == 0`` is a dedicated branch (B -> tau, and the bond
price collapses to the driftless integrated-Brownian-motion form).

Identities the test suite pins:

    P(0, tau)          == A(tau) * exp(-B(tau) * r0)          (affine form)
    B(tau)             == (1 - e^(-kappa tau)) / kappa  -> tau as kappa -> 0
    y(tau -> 0)        -> r0 ;   y(tau -> inf) -> theta - sigma^2/(2 kappa^2)
    P(sigma -> 0)      -> exp(-theta tau - B (r0 - theta))    (deterministic OU)
    E_Q[exp(-int_0^T r ds)] == P(0, T)                        (Monte Carlo, banded)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
#  Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VasicekParams:
    """Risk-neutral Vasicek parameters ``dr = kappa(theta - r)dt + sigma dW``.

    ``kappa >= 0`` (``kappa == 0`` is the Brownian-motion limit) and
    ``sigma >= 0``.  ``theta`` is unconstrained (the model is linear, so
    negative rates are admissible)."""
    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if self.kappa < 0.0:
            raise ValueError("require kappa >= 0")
        if self.sigma < 0.0:
            raise ValueError("require sigma >= 0")


@dataclass(frozen=True)
class BondFactors:
    """The affine pair for a given tau: ``P = A * exp(-B * r)``."""
    B: float
    A: float


# ---------------------------------------------------------------------------
#  Conditional moments
# ---------------------------------------------------------------------------

def mean(p: VasicekParams, r0: float, t: float) -> float:
    """Conditional mean ``E[r_t | r_0] = theta + (r_0 - theta) e^(-kappa t)``.

    Limits: ``t -> 0`` gives ``r0``; ``t -> inf`` gives ``theta``."""
    return p.theta + (r0 - p.theta) * math.exp(-p.kappa * t)


def variance(p: VasicekParams, t: float) -> float:
    """Conditional variance ``Var[r_t] = sigma^2/(2 kappa) (1 - e^(-2 kappa t))``.

    State-independent (the Gaussian signature); ``-> sigma^2/(2 kappa)`` as
    ``t -> inf``.  Evaluated via ``-expm1`` for small-t accuracy."""
    if p.kappa == 0.0:
        return p.sigma * p.sigma * t
    return p.sigma * p.sigma / (2.0 * p.kappa) * (-math.expm1(-2.0 * p.kappa * t))


# ---------------------------------------------------------------------------
#  Affine factors + bond price
# ---------------------------------------------------------------------------

def B(p: VasicekParams, tau: float) -> float:
    """Affine factor ``B(tau) = (1 - e^(-kappa tau))/kappa``; ``B(0) = 0``,
    ``B -> tau`` as ``kappa -> 0``.  This is the ``b(tau)`` solving
    ``b' = 1 - kappa b``."""
    if p.kappa == 0.0:
        return tau
    return -math.expm1(-p.kappa * tau) / p.kappa


def A(p: VasicekParams, tau: float) -> float:
    """Affine prefactor ``A(tau) = exp[(theta - sigma^2/(2 kappa^2))(B - tau)
    - sigma^2 B^2/(4 kappa)]``; ``A(0) = 1``.

    The two ``sigma^2`` terms each grow like O(1/kappa) near the BM limit and
    cancel to an O(1) result, so for ``kappa*tau < 1e-3`` (including
    ``kappa == 0``) the exponent's ``sigma^2`` part is evaluated by its Taylor
    series ``sigma^2 (tau^3/6 - kappa tau^4/8 + 7 kappa^2 tau^5/120)`` — the
    cancellation removed analytically rather than lost in float64."""
    b = B(p, tau)
    theta_part = p.theta * (b - tau)
    s2 = p.sigma * p.sigma
    if p.kappa * tau < 1e-3:
        sig2_part = s2 * (tau ** 3 / 6.0 - p.kappa * tau ** 4 / 8.0
                          + 7.0 * p.kappa ** 2 * tau ** 5 / 120.0)
    else:
        sig2_part = -s2 * ((b - tau) / (2.0 * p.kappa ** 2) + b * b / (4.0 * p.kappa))
    return math.exp(theta_part + sig2_part)


def bond_factors(p: VasicekParams, tau: float) -> BondFactors:
    """Both affine factors at once."""
    return BondFactors(B=B(p, tau), A=A(p, tau))


def bond_price(p: VasicekParams, r0: float, tau: float) -> float:
    """Zero-coupon bond price ``P(0, tau) = A(tau) exp(-B(tau) r0)``.

    Stable through the ``kappa -> 0`` limit (via :func:`A`'s series branch),
    where it collapses to the driftless integrated-Brownian-motion price
    ``exp(-r0 tau + sigma^2 tau^3 / 6)`` (``Var[int_0^tau r ds] = sigma^2 tau^3/3``)."""
    return A(p, tau) * math.exp(-B(p, tau) * r0)


def zero_yield(p: VasicekParams, r0: float, tau: float) -> float:
    """Continuously-compounded spot yield ``y(tau) = -ln P(0, tau)/tau``.

    Reuses :func:`bond_price`, so ``exp(-y tau) == P`` to ulps.  ``y -> r0`` as
    ``tau -> 0``; ``y -> long_yield`` as ``tau -> inf``."""
    return -math.log(bond_price(p, r0, tau)) / tau


def long_yield(p: VasicekParams) -> float:
    """Asymptotic long yield ``theta - sigma^2/(2 kappa^2)`` (the ``tau -> inf``
    limit of :func:`zero_yield`, independent of ``r0``)."""
    return p.theta - p.sigma * p.sigma / (2.0 * p.kappa ** 2)


# ---------------------------------------------------------------------------
#  Monte Carlo discount factor (the lab's statistical cross-check)
# ---------------------------------------------------------------------------

def mc_discount_factor(p: VasicekParams, r0: float, T: float, n_steps: int,
                       n_paths: int, rng: np.random.Generator) -> tuple[float, float]:
    """Monte Carlo estimate of ``P(0, T) = E_Q[exp(-int_0^T r ds)]``.

    Simulates ``r`` with the EXACT Gaussian OU transition (no Euler bias on the
    rate) and integrates the discount with the trapezoidal rule.  Returns
    ``(mean, standard_error)``; the band is dominated by the 1/sqrt(n_paths)
    sampling error, with a small sub-SE O(dt^2) trapezoidal bias (keep
    ``n_steps >= 200``)."""
    dt = T / n_steps
    ek = math.exp(-p.kappa * dt)
    drift = p.theta * (1.0 - ek)
    sd = math.sqrt(variance(p, dt))
    r = np.full(n_paths, float(r0))
    integral = np.zeros(n_paths)
    prev = r
    for _ in range(n_steps):
        r = prev * ek + drift + sd * rng.standard_normal(n_paths)
        integral += 0.5 * (prev + r) * dt        # trapezoid
        prev = r
    disc = np.exp(-integral)
    mean_ = float(disc.mean())
    se = float(disc.std(ddof=1) / math.sqrt(n_paths))
    return mean_, se
