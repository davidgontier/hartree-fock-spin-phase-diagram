"""Spin symmetry breaking in the translation-invariant Hartree-Fock electron gas.

Companion code of D. Gontier and M. Lewin, SIAM J. Math. Anal. 51(4), 2019,
https://arxiv.org/abs/1812.07679. Equation numbers refer to that article.
"""

from hf_spin.grid import MomentumGrid
from hf_spin.no_spin import (
    NoSpinStates,
    extremal_state,
    solve_at_density,
)
from hf_spin.polarization import FreeEnergyCurve, optimal_polarization

__all__ = [
    "FreeEnergyCurve",
    "MomentumGrid",
    "NoSpinStates",
    "extremal_state",
    "optimal_polarization",
    "solve_at_density",
]

__version__ = "1.0.0"
