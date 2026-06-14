"""The central identity: ONE affine ODE solver, fed each model's
(alpha, beta, delta, nu), reproduces the Vasicek AND CIR closed-form bond
prices — proving the closed forms ARE the affine solution, not just asserted.

    PYTHONPATH=. python examples/affine_unification.py
"""
from __future__ import annotations

from shortrate import affine, cir, vasicek

vp = vasicek.VasicekParams(0.86, 0.09, 0.02)
cp = cir.CIRParams(0.5, 0.06, 0.1)

print("dr = (alpha - beta r) dt + sqrt(delta + nu r) dW   ->   P = exp(-a - b r)")
print("  b' = 1 - beta b - (nu/2) b^2 ,   a' = alpha b - (delta/2) b^2\n")
av, ac = affine.vasicek_to_affine(vp), affine.cir_to_affine(cp)
print(f"Vasicek -> (alpha,beta,delta,nu) = ({av.alpha:.4f}, {av.beta}, {av.delta}, {av.nu})  "
      f"[nu=0: constant vol]")
print(f"CIR     -> (alpha,beta,delta,nu) = ({ac.alpha:.4f}, {ac.beta}, {ac.delta}, {ac.nu})  "
      f"[delta=0: square-root vol]\n")

for name, p, ap, bp, r in [("Vasicek", vp, av, vasicek.bond_price, 0.05),
                           ("CIR", cp, ac, cir.bond_price, 0.04)]:
    print(f"{name}:  {'tau':>4} {'closed form':>16} {'affine ODE':>16} {'rel err':>10}")
    for tau in (0.5, 1, 5, 10):
        cf = bp(p, r, tau)
        od = affine.affine_bond_price(ap, r, tau)
        print(f"        {tau:>4} {cf:>16.12f} {od:>16.12f} {abs(od-cf)/cf:>10.1e}")
    print()
