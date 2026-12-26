"""Solver for the no-spin problem at positive temperature.

The no-spin free energy per unit volume (1.5) is

    F(g) = kinetic(g) - exchange(g) - T * entropy(g),    0 <= g <= 1.

Its critical points solve the nonlinear equation (2.4),

    g = 1 / (1 + exp((k^2/2 - g*w - mu) / T)).

For a given ``mu`` this equation may have several solutions: this is the mechanism
behind the breaking of spin symmetry. At fixed density ``rho``, on the contrary,
the solution is believed to be unique (Conjecture 2.5).
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from hf_spin.grid import MomentumGrid


@dataclass(frozen=True)
class NoSpinStates:
    """Critical points of the no-spin free energy, one per density.

    Attributes
    ----------
    rho, mu, free_energy : ndarray, shape (n_densities,)
        Densities, chemical potentials, and free energies per unit volume.
    g : ndarray, shape (n_points, n_densities)
        Momentum distributions.
    """

    rho: np.ndarray
    mu: np.ndarray
    free_energy: np.ndarray
    g: np.ndarray


def _match_density(energy, rho, temperature, weights, mu):
    """Fermi-Dirac states of given one-body energies and densities.

    Finds ``mu`` with Newton's method on ``log(rho)``, safeguarded by bisection.
    ``energy`` has shape (n_points, n_densities), and ``mu`` is the initial guess.
    """
    # The density at mu = lower is at most rho * exp(-1), by the bound f <= exp(-x).
    boltzmann = weights @ np.exp((energy.min(axis=0) - energy) / temperature)
    lower = energy.min(axis=0) + temperature * (np.log(rho / boltzmann) - 1)
    upper = np.full_like(rho, energy.max())
    mu = np.clip(mu, lower, upper)
    for _ in range(200):
        g = expit((mu - energy) / temperature)
        density = weights @ g
        if np.all(np.abs(density - rho) <= 1e-13 * rho):
            return g, mu
        too_low = density < rho
        lower = np.where(too_low, mu, lower)
        upper = np.where(too_low, upper, mu)
        compressibility = weights @ (g * (1 - g)) / temperature
        newton = mu + np.log(rho / density) * density / compressibility
        inside = (newton > lower) & (newton < upper)
        mu = np.where(inside, newton, (lower + upper) / 2)
    # Only rounding errors can prevent the strict tolerance from being reached.
    if np.any(np.abs(density - rho) > 1e-10 * rho):
        raise RuntimeError("Could not match the density: is k_max large enough?")
    return g, mu


def free_energy(g, temperature: float, grid: MomentumGrid) -> np.ndarray:
    """No-spin free energy per unit volume (1.5) of a state ``g``."""
    g = np.asarray(g, dtype=float)
    kinetic = (grid.density_weights * grid.k**2 / 2) @ g
    exchange = grid.density_weights @ (g * grid.exchange_potential(g)) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy_density = -np.where(g > 0, g * np.log(g), 0.0) - np.where(
            g < 1, (1 - g) * np.log1p(-g), 0.0
        )
    return kinetic - exchange - temperature * (grid.density_weights @ entropy_density)


def solve_at_density(
    rho,
    temperature: float,
    grid: MomentumGrid,
    *,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> NoSpinStates:
    """Compute no-spin critical points at fixed densities.

    We iterate ``g_{n+1} = 1/(1 + exp((k^2/2 - g_n*w - mu_n)/T))``, where ``mu_n`` is
    tuned so that ``g_{n+1}`` has density ``rho``. The exchange term is concave, since
    the Coulomb potential is positive, so it lies below its linearization at ``g_n``.
    As ``g_{n+1}`` minimizes the linearized functional at density ``rho``, the free
    energy decreases along the iterations.

    The limit is a critical point. That it is the minimizer relies on Conjecture 2.5
    of the article, which is proved only in part of the (rho, T) plane.

    Parameters
    ----------
    rho : array_like
        Positive densities. They are all treated together.
    temperature : float
        Positive temperature.
    grid : MomentumGrid
        Discretization.
    tol : float
        Tolerance on the change of ``g`` in one iteration, relative to ``max(g)``.
    max_iter : int
        Maximal number of iterations.

    Raises
    ------
    RuntimeError
        If some densities have not converged after ``max_iter`` iterations.
    """
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    if temperature <= 0 or np.any(rho <= 0):
        raise ValueError("The temperature and the densities must be positive.")

    kinetic = grid.k[:, None] ** 2 / 2
    g = np.zeros((grid.k.size, rho.size))
    mu = np.zeros(rho.size)
    active = np.arange(rho.size)  # densities that have not converged yet
    for _ in range(max_iter):
        old = g[:, active]
        energy = kinetic - grid.exchange_potential(old)
        new, mu[active] = _match_density(
            energy, rho[active], temperature, grid.density_weights, mu[active]
        )
        g[:, active] = new
        change = np.max(np.abs(new - old), axis=0) / np.max(new, axis=0)
        active = active[change > tol]
        if active.size == 0:
            return NoSpinStates(rho, mu, free_energy(g, temperature, grid), g)
    raise RuntimeError(
        f"No convergence at T = {temperature} for {active.size} densities "
        f"between {rho[active].min():.3e} and {rho[active].max():.3e}."
    )


def extremal_state(
    mu: float,
    temperature: float,
    grid: MomentumGrid,
    which: str,
    *,
    tol: float = 1e-12,
    max_iter: int = 100_000,
) -> np.ndarray:
    """Minimal or maximal solution of (2.4) at fixed chemical potential.

    Every solution lies between these two (Lemma 4.5). They are the limits of the
    monotone iterations starting from ``g = 0`` and ``g = 1``.

    Parameters
    ----------
    which : {"min", "max"}
        Which solution to compute.
    """
    if which not in ("min", "max"):
        raise ValueError("`which` must be 'min' or 'max'.")
    g = np.full(grid.k.size, 0.0 if which == "min" else 1.0)
    for _ in range(max_iter):
        energy = grid.k**2 / 2 - grid.exchange_potential(g)
        new = expit((mu - energy) / temperature)
        if np.max(np.abs(new - g)) <= tol * np.max(new):
            return new
        g = new
    raise RuntimeError(f"No convergence at mu = {mu}, T = {temperature}.")
