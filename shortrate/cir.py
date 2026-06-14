"""Cox-Ingersoll-Ross (1985) square-root short-rate model.

    dr = kappa (theta - r) dt + sigma sqrt(r) dW   (risk-neutral)

The square-root diffusion keeps rates non-negative; under the **Feller
condition** ``2 kappa theta >= sigma^2`` they stay strictly positive.  Like
Vasicek it is affine — ``P = A(tau) exp(-B(tau) r)`` — but with
``gamma = sqrt(kappa^2 + 2 sigma^2)`` in the closed forms, and a
**state-dependent** conditional variance (the CIR signature).

Numerics: ``B`` and ``A`` are written in the overflow-safe ``e^(-gamma tau)``
form (the naive ``e^(gamma tau)`` overflows at long tau), and ``A`` is built in
log space (``_ln_A``) so it stays finite where the price is tiny.  The exact
transition sampler draws from a noncentral chi-square, so simulated rates carry
no discretization bias on the marginal.

Identities the test suite pins:

    P(0, tau)   == A(tau) exp(-B(tau) r),  gamma = sqrt(kappa^2 + 2 sigma^2)
    B uses the (kappa + gamma) grouping;  y(tau -> inf) -> 2 kappa theta/(kappa+gamma)
    Var[r_t]    is state-dependent (the r0 term) — NOT Vasicek's variance
    feller:     2 kappa theta >= sigma^2  <=>  paths strictly positive, df >= 2
    P(sigma -> 0) -> exp(-theta tau - B_vasicek (r - theta))   (deterministic OU)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import ncx2


# ---------------------------------------------------------------------------
#  Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CIRParams:
    """Risk-neutral CIR parameters; ``kappa > 0``, ``theta >= 0``, ``sigma > 0``."""
    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if self.kappa <= 0.0:
            raise ValueError("require kappa > 0")
        if self.theta < 0.0:
            raise ValueError("require theta >= 0")
        if self.sigma <= 0.0:
            raise ValueError("require sigma > 0")


# ---------------------------------------------------------------------------
#  Affine factors + bond price
# ---------------------------------------------------------------------------

def gamma(p: CIRParams) -> float:
    """Riccati discriminant ``gamma = sqrt(kappa^2 + 2 sigma^2) >= kappa``
    (``-> kappa`` as ``sigma -> 0``)."""
    return math.sqrt(p.kappa * p.kappa + 2.0 * p.sigma * p.sigma)


def feller_satisfied(p: CIRParams) -> bool:
    """The Feller condition ``2 kappa theta >= sigma^2`` — when True the rate is
    strictly positive a.s. and the transition df ``= 4 kappa theta/sigma^2 >= 2``."""
    return 2.0 * p.kappa * p.theta >= p.sigma * p.sigma


def _stable_den(p: CIRParams, tau: float, g: float) -> float:
    """``(kappa+gamma)(1 - e^(-gamma tau)) + 2 gamma e^(-gamma tau)`` — the
    overflow-safe denominator shared by B and A (== e^(-gamma tau) times the
    naive ``(kappa+gamma)(e^(gamma tau)-1)+2 gamma``)."""
    em = math.exp(-g * tau)
    return (p.kappa + g) * (-math.expm1(-g * tau)) + 2.0 * g * em


def B(p: CIRParams, tau: float) -> float:
    """``B(tau) = 2(1 - e^(-gamma tau)) / [(kappa+gamma)(1 - e^(-gamma tau))
    + 2 gamma e^(-gamma tau)]``; ``B(0) = 0``, ``-> 2/(kappa+gamma)`` as
    ``tau -> inf``.  The grouping is ``(kappa + gamma)``, not ``(gamma - kappa)``."""
    g = gamma(p)
    return 2.0 * (-math.expm1(-g * tau)) / _stable_den(p, tau, g)


def _ln_A(p: CIRParams, tau: float) -> float:
    """Log of the affine prefactor (stable spine of :func:`A`):
    ``ln A = (2 kappa theta/sigma^2)[ln(2 gamma) + (kappa - gamma) tau/2
    - ln(stable_den)]``.  Stays finite at long tau where ``A`` underflows."""
    g = gamma(p)
    coef = 2.0 * p.kappa * p.theta / (p.sigma * p.sigma)
    return coef * (math.log(2.0 * g) + 0.5 * (p.kappa - g) * tau
                   - math.log(_stable_den(p, tau, g)))


def A(p: CIRParams, tau: float) -> float:
    """Affine prefactor ``A(tau) = exp(_ln_A(tau))``; ``A(0) = 1``."""
    return math.exp(_ln_A(p, tau))


def bond_price(p: CIRParams, r: float, tau: float) -> float:
    """Zero-coupon bond price ``P = A(tau) exp(-B(tau) r)``; ``P(.,0) = 1`` and
    ``0 < P <= 1`` for ``r >= 0``."""
    if tau == 0.0:
        return 1.0
    return math.exp(_ln_A(p, tau) - B(p, tau) * r)


def zero_yield(p: CIRParams, r: float, tau: float) -> float:
    """Spot yield ``y(tau) = -ln P/tau = (-ln A(tau) + B(tau) r)/tau``."""
    return (-_ln_A(p, tau) + B(p, tau) * r) / tau


def long_yield(p: CIRParams) -> float:
    """Asymptotic long yield ``2 kappa theta/(kappa + gamma)`` (the ``tau -> inf``
    limit, independent of ``r``); the cleanest check of the ``(kappa+gamma)``
    grouping."""
    return 2.0 * p.kappa * p.theta / (p.kappa + gamma(p))


# ---------------------------------------------------------------------------
#  Conditional moments (variance is state-dependent)
# ---------------------------------------------------------------------------

def expected_rate(p: CIRParams, r0: float, t: float) -> float:
    """``E[r_t | r_0] = theta + (r_0 - theta) e^(-kappa t)`` (same form as
    Vasicek)."""
    return p.theta + (r0 - p.theta) * math.exp(-p.kappa * t)


def variance_rate(p: CIRParams, r0: float, t: float) -> float:
    """Conditional variance — STATE-DEPENDENT (the ``r0`` term is the CIR
    signature; do NOT reuse Vasicek's):

    ``Var = r0 (sigma^2/kappa)(e^(-kt) - e^(-2kt))
            + theta (sigma^2/(2 kappa))(1 - e^(-kt))^2``.

    ``Var(0) = 0``; ``-> theta sigma^2/(2 kappa)`` as ``t -> inf``."""
    ek = math.exp(-p.kappa * t)
    s2k = p.sigma * p.sigma / p.kappa
    return r0 * s2k * (ek - ek * ek) + p.theta * (s2k / 2.0) * (1.0 - ek) ** 2


# ---------------------------------------------------------------------------
#  Exact transition sampler + Monte Carlo
# ---------------------------------------------------------------------------

def sample_exact(p: CIRParams, r0: float, dt: float, n_steps: int, n_paths: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Exact CIR transition via a noncentral chi-square draw.

    ``r_{t+dt} = c * X``, ``X ~ chi^2_nc(df, nc)`` with
    ``c = sigma^2 (1 - e^(-kappa dt))/(4 kappa)``, ``df = 4 kappa theta/sigma^2``,
    ``nc = r * 4 kappa e^(-kappa dt)/(sigma^2 (1 - e^(-kappa dt)))``.  Returns the
    ``(n_paths, n_steps + 1)`` path array; rates stay strictly positive under
    Feller."""
    ek = math.exp(-p.kappa * dt)
    c = p.sigma * p.sigma * (1.0 - ek) / (4.0 * p.kappa)
    df = 4.0 * p.kappa * p.theta / (p.sigma * p.sigma)
    nc_factor = 4.0 * p.kappa * ek / (p.sigma * p.sigma * (1.0 - ek))
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = r0
    r = np.full(n_paths, float(r0))
    for j in range(1, n_steps + 1):
        nc = r * nc_factor
        r = c * ncx2.rvs(df, nc, size=n_paths, random_state=rng)
        paths[:, j] = r
    return paths


def mc_bond_price(p: CIRParams, r0: float, tau: float, n_steps: int, n_paths: int,
                  rng: np.random.Generator) -> tuple[float, float]:
    """Monte Carlo ``P(0, tau) = E_Q[exp(-int_0^tau r ds)]`` via the exact
    sampler and a trapezoidal discount integral.  Returns ``(mean, standard_error)``."""
    dt = tau / n_steps
    paths = sample_exact(p, r0, dt, n_steps, n_paths, rng)
    integral = np.trapz(paths, dx=dt, axis=1)
    disc = np.exp(-integral)
    return float(disc.mean()), float(disc.std(ddof=1) / math.sqrt(n_paths))
