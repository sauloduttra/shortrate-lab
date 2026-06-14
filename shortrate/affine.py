"""The unifying affine term-structure framework.

A one-factor affine model has risk-neutral dynamics

    dr = (alpha - beta r) dt + sqrt(delta + nu r) dW

and a bond price ``P(0, tau) = exp(-a(tau) - b(tau) r)`` where ``(a, b)`` solve
the Riccati / linear ODE pair

    b'(s) = 1 - beta b - (nu/2) b^2 ,   b(0) = 0
    a'(s) = alpha b - (delta/2) b^2 ,   a(0) = 0

Vasicek is ``(alpha, beta, delta, nu) = (kappa theta, kappa, sigma^2, 0)`` and
CIR is ``(kappa theta, kappa, 0, sigma^2)`` — ``delta`` and ``nu`` swap roles
(constant-vol vs. square-root).  Integrating these ODEs numerically and forming
``exp(-a - b r)`` must reproduce each model's closed-form bond price, with the
convention ``b == B_closed`` and ``A_closed == exp(-a)``.  That is the central
cross-module identity of the lab — it proves the closed forms ARE the affine
ODE solution, not just an asserted formula.

Identities the test suite pins:

    affine_bond_price(vasicek_to_affine(p), r, tau) == vasicek.bond_price(...)   (~solver tol)
    affine_bond_price(cir_to_affine(p), r, tau)     == cir.bond_price(...)       (~solver tol)
    b(tau) == B_closed(tau) ; exp(-a(tau)) == A_closed(tau)
    affine_bond_price(., 0) == 1.0  (exact, via the tau == 0 shortcut)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
#  Affine coefficients
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AffineParams:
    """Generic risk-neutral affine coefficients.  Field order
    ``(alpha, beta, delta, nu)`` is canonical and shared by the model mappings:
    ``dr = (alpha - beta r) dt + sqrt(delta + nu r) dW``."""
    alpha: float
    beta: float
    delta: float
    nu: float


# ---------------------------------------------------------------------------
#  Model -> affine mappings
# ---------------------------------------------------------------------------

def vasicek_to_affine(p) -> AffineParams:
    """Map Vasicek params into the framework: ``delta = sigma^2``, ``nu = 0``."""
    return AffineParams(p.kappa * p.theta, p.kappa, p.sigma ** 2, 0.0)


def cir_to_affine(p) -> AffineParams:
    """Map CIR params into the framework: ``delta = 0``, ``nu = sigma^2``."""
    return AffineParams(p.kappa * p.theta, p.kappa, 0.0, p.sigma ** 2)


# ---------------------------------------------------------------------------
#  ODE solve + bond price
# ---------------------------------------------------------------------------

def solve_ab(ap: AffineParams, tau: float, rtol: float = 1e-9,
             atol: float = 1e-12) -> tuple[float, float]:
    """Integrate ``(a, b)`` from 0 to ``tau`` (``a(0) = b(0) = 0``) and return
    ``(a(tau), b(tau))``.

    Note the ``b`` RHS sign: ``1 - beta b - (nu/2) b^2`` — a sign slip on
    ``beta`` makes ``b`` explode instead of saturating."""
    def rhs(_s, y):
        a, b = y
        return [ap.alpha * b - 0.5 * ap.delta * b * b,
                1.0 - ap.beta * b - 0.5 * ap.nu * b * b]

    sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0], rtol=rtol, atol=atol,
                    dense_output=False)
    if not sol.success:
        raise RuntimeError(f"affine ODE solve failed: {sol.message}")
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def affine_bond_price(ap: AffineParams, r: float, tau: float, rtol: float = 1e-9,
                      atol: float = 1e-12) -> float:
    """Bond price ``exp(-a(tau) - b(tau) r)`` from the solved ODEs.  Returns
    exactly ``1.0`` at ``tau == 0`` (no solver call)."""
    if tau == 0.0:
        return 1.0
    a, b = solve_ab(ap, tau, rtol=rtol, atol=atol)
    return float(math.exp(-a - b * r))


def affine_zero_yield(ap: AffineParams, r: float, tau: float, rtol: float = 1e-9,
                      atol: float = 1e-12) -> float:
    """Zero yield from the affine price: ``y(tau) = (a(tau) + b(tau) r)/tau``."""
    a, b = solve_ab(ap, tau, rtol=rtol, atol=atol)
    return (a + b * r) / tau
