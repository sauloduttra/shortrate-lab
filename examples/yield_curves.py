"""Vasicek vs CIR term structures: the short end pins to r0, the long end to the
model's asymptotic yield, and the shape bends in between.

    PYTHONPATH=. python examples/yield_curves.py
"""
from __future__ import annotations

from shortrate import cir, vasicek

vp = vasicek.VasicekParams(kappa=0.3, theta=0.05, sigma=0.02)
cp = cir.CIRParams(kappa=0.5, theta=0.06, sigma=0.10)
r0 = 0.03

print(f"Vasicek  kappa={vp.kappa} theta={vp.theta} sigma={vp.sigma}   r0={r0}")
print(f"CIR      kappa={cp.kappa} theta={cp.theta} sigma={cp.sigma}   "
      f"Feller {2*cp.kappa*cp.theta:.3f} >= {cp.sigma**2:.3f} -> {cir.feller_satisfied(cp)}\n")

print(f"{'tau':>5} {'P_vas':>10} {'y_vas %':>9} {'P_cir':>10} {'y_cir %':>9}")
for tau in (0.25, 1, 2, 5, 10, 20, 30):
    pv, pc = vasicek.bond_price(vp, r0, tau), cir.bond_price(cp, r0, tau)
    yv, yc = vasicek.zero_yield(vp, r0, tau), cir.zero_yield(cp, r0, tau)
    print(f"{tau:>5} {pv:>10.6f} {yv*100:>9.4f} {pc:>10.6f} {yc*100:>9.4f}")

print(f"\nshort end (tau->0): y -> r0 = {r0:.4%}")
print(f"long yield  Vasicek: {vasicek.long_yield(vp):.4%}   "
      f"= theta - sigma^2/(2 kappa^2)")
print(f"long yield  CIR:     {cir.long_yield(cp):.4%}   "
      f"= 2 kappa theta/(kappa + gamma)")
