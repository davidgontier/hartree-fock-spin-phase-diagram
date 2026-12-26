"""Explicit formulas at zero temperature (Section 3 of the article).

At T = 0 the no-spin minimizer is the indicator of a ball (Theorem 2.6), so the
polarization is found by minimizing an explicit function of ``t``.
"""

import numpy as np

# Coefficients of the no-spin energy KAPPA * rho^(5/3) - LAMBDA * rho^(4/3) of the
# three-dimensional Coulomb gas.
KAPPA = 3 ** (5 / 3) * np.pi ** (4 / 3) / (5 * 2 ** (1 / 3))
LAMBDA = 3 ** (4 / 3) / (2 ** (5 / 3) * np.pi ** (1 / 3))

#: Density (2.7) of the first-order transition for the 3D Coulomb gas.
CRITICAL_DENSITY = 125 / (24 * np.pi**5) / (1 + 2 ** (1 / 3)) ** 3


def coulomb_energy(rho):
    """No-spin energy per unit volume of the 3D Coulomb gas at T = 0."""
    return KAPPA * rho ** (5 / 3) - LAMBDA * rho ** (4 / 3)


def coulomb_chemical_potential(rho):
    """Chemical potential (2.8), the derivative of :func:`coulomb_energy`."""
    return 5 / 3 * KAPPA * rho ** (2 / 3) - 4 / 3 * LAMBDA * rho ** (1 / 3)


def mixing(t, exponent):
    """The function ``t^p + (1 - t)^p``."""
    return t**exponent + (1 - t) ** exponent


def riesz_profile(t, coupling, s, d=3):
    """The function ``f_lambda`` of Lemma 3.2, for the interaction ``|x|^(-s)``."""
    return mixing(t, 1 + 2 / d) - coupling * mixing(t, 1 + s / d)


def riesz_couplings(s, d=3):
    """Critical couplings of Lemma 3.2.

    Returns ``(lambda_c,)`` if ``s < min(2, d)`` (first-order transition), and
    ``(lambda_min, lambda_max)`` if ``2 < s < d`` (second-order transition).
    """
    if not 0 < s < d or s == 2:
        raise ValueError("We need 0 < s < d and s != 2.")
    q, p = 1 + 2 / d, 1 + s / d
    if s < 2:
        return ((1 - 2 ** (1 - q)) / (1 - 2 ** (1 - p)),)
    return (q * (q - 1) / (p * (p - 1)) * 2 ** (p - q), q / p)


def two_riesz_energy(t, rho, couplings, exponents, d=3):
    """Energy of a sum of two Riesz interactions (Section 3.2), divided by kappa(d)."""
    energy = rho ** (1 + 2 / d) * mixing(t, 1 + 2 / d)
    for coupling, s in zip(couplings, exponents, strict=True):
        energy = energy - coupling * rho ** (1 + s / d) * mixing(t, 1 + s / d)
    return energy
