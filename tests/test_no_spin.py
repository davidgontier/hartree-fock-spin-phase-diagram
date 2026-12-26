import numpy as np
import pytest
from scipy.special import expit

from hf_spin import MomentumGrid, extremal_state, solve_at_density
from hf_spin.no_spin import _match_density, free_energy
from hf_spin.zero_temperature import coulomb_energy

DENSITIES = np.geomspace(1e-8, 2e-3, 25)


@pytest.mark.parametrize("temperature", [0.005, 0.01, 0.03])
def test_solution_of_the_euler_lagrange_equation(grid, temperature):
    states = solve_at_density(DENSITIES, temperature, grid)
    energy = grid.k[:, None] ** 2 / 2 - grid.exchange_potential(states.g)
    residual = states.g - expit((states.mu - energy) / temperature)
    assert np.max(np.abs(residual)) < 1e-9
    np.testing.assert_allclose(grid.density(states.g), DENSITIES, rtol=1e-10)


def test_chemical_potential_is_the_derivative_of_the_energy(grid):
    """Equation (2.12), including where mu is a decreasing function of rho."""
    rho, step = np.array([1e-5, 2e-4, 1e-3]), 1e-3
    middle = solve_at_density(rho, 0.01, grid)
    upper = solve_at_density(rho * (1 + step), 0.01, grid)
    lower = solve_at_density(rho * (1 - step), 0.01, grid)
    slope = (upper.free_energy - lower.free_energy) / (2 * step * rho)
    np.testing.assert_allclose(slope, middle.mu, rtol=1e-5)


def test_classical_gas_at_low_density(grid):
    """At low density, mu = T log(rho (2 pi / T)^(3/2))."""
    rho, temperature = 1e-14, 0.03
    states = solve_at_density(rho, temperature, grid)
    expected = temperature * np.log(rho * (2 * np.pi / temperature) ** 1.5)
    assert states.mu[0] == pytest.approx(expected, rel=1e-6)


def test_zero_temperature_limit():
    rho = np.array([5e-4, 1e-3, 1.5e-3])
    states = solve_at_density(rho, 5e-4, MomentumGrid(3000, k_max=1.0))
    np.testing.assert_allclose(states.free_energy, coulomb_energy(rho), rtol=1e-3)


def test_free_energy_decreases_along_the_iterations(grid):
    temperature, rho = 0.01, np.array([2e-4])
    g, mu = np.zeros((grid.k.size, 1)), np.zeros(1)
    energies = []
    for _ in range(8):
        energy = grid.k[:, None] ** 2 / 2 - grid.exchange_potential(g)
        g, mu = _match_density(energy, rho, temperature, grid.density_weights, mu)
        energies.append(free_energy(g, temperature, grid)[0])
    assert np.all(np.diff(energies) < 0)


def test_nonuniqueness_at_fixed_chemical_potential(grid):
    """The minimal and maximal solutions are also solutions at fixed density."""
    mu, temperature = -0.04, 0.01
    g_min = extremal_state(mu, temperature, grid, "min")
    g_max = extremal_state(mu, temperature, grid, "max")
    assert np.all(g_min <= g_max)
    assert grid.density(g_max) > 100 * grid.density(g_min)
    for g in (g_min, g_max):
        states = solve_at_density(grid.density(g), temperature, grid)
        assert states.mu[0] == pytest.approx(mu, abs=1e-8)
        np.testing.assert_allclose(states.g[:, 0], g, atol=1e-7)


def test_grid_convergence():
    coarse = solve_at_density(DENSITIES, 0.005, MomentumGrid(1200, 1.5))
    fine = solve_at_density(DENSITIES, 0.005, MomentumGrid(2000, 1.5))
    np.testing.assert_allclose(coarse.free_energy, fine.free_energy, rtol=1e-6)


@pytest.mark.parametrize(
    ("temperature", "rho", "energy"),
    [
        (0.004, 0.0012, -5.696290e-05),
        (0.01, 0.0014, -6.675370e-05),
        (0.02, 0.0006, -3.063382e-05),
        (0.02, 0.0012, -6.093410e-05),
        (0.032, 0.0008, -4.790444e-05),
    ],
)
def test_energies_of_the_2018_computation(grid, temperature, rho, energy):
    """Values behind Figure 1 of the article, which had a 0.1% quadrature error."""
    states = solve_at_density(rho, temperature, grid)
    assert states.free_energy[0] == pytest.approx(energy, rel=2e-3)


def test_invalid_arguments(grid):
    with pytest.raises(ValueError, match="positive"):
        solve_at_density(0.0, 0.01, grid)
    with pytest.raises(ValueError, match="positive"):
        solve_at_density(1e-3, 0.0, grid)
    with pytest.raises(ValueError, match="which"):
        extremal_state(-0.04, 0.01, grid, "middle")


def test_failure_is_not_silent(grid):
    with pytest.raises(RuntimeError, match="No convergence"):
        solve_at_density(1e-3, 0.01, grid, max_iter=2)
