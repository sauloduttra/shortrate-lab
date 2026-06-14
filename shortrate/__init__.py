"""shortrate-lab: stochastic short-rate term-structure models from first principles.

Vasicek and CIR share an intentional API surface (``bond_price``, ``zero_yield``,
``long_yield``, ``B``, ``A``), so they are used module-qualified:

    from shortrate import vasicek, cir, affine, curve, bondopt
    vasicek.bond_price(vasicek.VasicekParams(0.3, 0.05, 0.02), r0=0.03, tau=4)
"""
from shortrate import affine, bondopt, cir, curve, vasicek
from shortrate.affine import AffineParams
from shortrate.cir import CIRParams
from shortrate.curve import CalibrationResult, ZeroCurve
from shortrate.vasicek import BondFactors, VasicekParams

__version__ = "0.1.0"
