"""A Vasicek zero-coupon bond option (closed form) with put-call parity, plus
the Monte Carlo check that E_Q[exp(-int r ds)] really is the bond price.

    PYTHONPATH=. python examples/bond_option_and_mc.py
"""
from __future__ import annotations

import numpy as np

from shortrate import bondopt, vasicek

p = vasicek.VasicekParams(0.3, 0.05, 0.02)
r0, T_O, T_B, K = 0.03, 1.0, 4.0, 0.85

call = bondopt.zcb_call(p, r0, T_O, T_B, K)
put = bondopt.zcb_put(p, r0, T_O, T_B, K)
sig_p = bondopt.option_sigma_p(p, T_O, T_B)
p_tb, p_to = vasicek.bond_price(p, r0, T_B), vasicek.bond_price(p, r0, T_O)

print(f"Vasicek ZCB option: expiry {T_O:.0f}y on a {T_B:.0f}y bond, strike {K}")
print(f"  forward-bond vol sigma_p = {sig_p:.6f}")
print(f"  call = {call:.8f}")
print(f"  put  = {put:.8f}")
print(f"  put-call parity:  call - put = {call - put:.8f}")
print(f"                    P(0,T_B) - K P(0,T_O) = {p_tb - K * p_to:.8f}")
print(f"  (call & put computed independently; parity residual "
      f"{abs((call - put) - (p_tb - K * p_to)):.1e})")

print("\nMonte Carlo: E_Q[exp(-int_0^T r ds)] should equal P(0,T)")
rng = np.random.default_rng(2026)
for T in (2.0, 5.0):
    mc, se = vasicek.mc_discount_factor(p, r0, T, n_steps=300, n_paths=200_000, rng=rng)
    closed = vasicek.bond_price(p, r0, T)
    z = (mc - closed) / se
    print(f"  T={T:.0f}:  MC = {mc:.6f} +/- {se:.6f}   closed = {closed:.6f}   "
          f"z = {z:+.2f}")
