"""Optimal spin polarization, by minimization over the mixing parameter ``t``.

By Theorem 2.2, the free energy of the gas with spin is

    E(rho, T) = min_{0 <= t <= 1/2} E_nospin(t rho, T) + E_nospin((1 - t) rho, T).

The minimizer ``t`` is the polarization: ``t = 1/2`` is the paramagnetic phase, and
``t < 1/2`` is a ferromagnetic phase (``t = 0`` being pure ferromagnetism).
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from hf_spin.grid import MomentumGrid
from hf_spin.no_spin import solve_at_density


class FreeEnergyCurve:
    """Interpolation of ``rho -> E_nospin(rho, T)`` at fixed temperature.

    At low density the energy behaves like ``T rho log(rho)``, and the optimal
    ``t`` can be extremely small. We therefore interpolate the free energy per
    particle as a function of ``log(rho)``. Its derivative is known exactly, because
    ``dE/drho = mu`` (2.12), which allows for a cubic Hermite interpolation.
    """

    def __init__(self, rho, mu, free_energy):
        per_particle = free_energy / rho
        self.rho_min, self.rho_max = float(rho[0]), float(rho[-1])
        self._spline = CubicHermiteSpline(
            np.log(rho), per_particle, mu - per_particle, extrapolate=False
        )
        self._derivative = self._spline.derivative()

    @classmethod
    def compute(
        cls,
        temperature: float,
        grid: MomentumGrid,
        rho_max: float,
        rho_min: float = 1e-16,
        n_densities: int = 500,
    ) -> "FreeEnergyCurve":
        """Solve the no-spin problem on a geometric grid of densities."""
        states = solve_at_density(
            np.geomspace(rho_min, rho_max, n_densities), temperature, grid
        )
        return cls(states.rho, states.mu, states.free_energy)

    def __call__(self, rho):
        """Free energy per unit volume."""
        return rho * self._spline(np.log(rho))

    def chemical_potential(self, rho):
        """Chemical potential ``mu = dE/drho``."""
        x = np.log(rho)
        return self._spline(x) + self._derivative(x)


def optimal_polarization(curve: FreeEnergyCurve, rho, n_t: int = 1000) -> np.ndarray:
    """Minimizer ``t`` in [0, 1/2] of (2.3), for each density in ``rho``.

    We look for the global minimum on a geometric grid of ``t``, and then zoom in
    around it. At equal energies, the smallest ``t`` is returned.
    """
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    if np.any(rho <= 2 * curve.rho_min) or np.any(rho > curve.rho_max):
        raise ValueError("Some densities are outside the range of the curve.")

    # The factor 1 + 1e-12 avoids leaving the interpolation range by rounding.
    log_low = np.log(curve.rho_min * (1 + 1e-12) / rho)
    log_high = np.full_like(log_low, np.log(0.5))
    columns = np.arange(rho.size)
    n_samples = n_t
    for _ in range(5):
        log_t = np.linspace(log_low, log_high, n_samples)
        t = np.minimum(np.exp(log_t), 0.5)
        # Energy per particle, relative to the paramagnetic state.
        energy = (curve(t * rho) + curve((1 - t) * rho) - 2 * curve(rho / 2)) / rho
        best = np.argmin(energy, axis=0)
        log_low = log_t[np.maximum(best - 1, 0), columns]
        log_high = log_t[np.minimum(best + 1, n_samples - 1), columns]
        n_samples = 21
    return t[best, columns]
