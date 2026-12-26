import numpy as np
import pytest

from hf_spin import FreeEnergyCurve, optimal_polarization, solve_at_density
from hf_spin.zero_temperature import CRITICAL_DENSITY


@pytest.fixture(scope="module")
def curve(grid):
    return FreeEnergyCurve.compute(0.01, grid, rho_max=2e-3, n_densities=300)


def test_interpolation(curve, grid):
    rho = np.geomspace(1.1e-9, 1.9e-3, 17)
    states = solve_at_density(rho, 0.01, grid)
    np.testing.assert_allclose(curve(rho), states.free_energy, rtol=1e-6)
    np.testing.assert_allclose(curve.chemical_potential(rho), states.mu, rtol=1e-4)


def test_two_spin_populations_share_the_chemical_potential(curve):
    """Condition for spin symmetry breaking, see Section 2.3."""
    rho = np.array([2e-4, 6e-4, 1.2e-3])
    t = optimal_polarization(curve, rho)
    assert np.all(t < 0.1)
    np.testing.assert_allclose(
        curve.chemical_potential(t * rho),
        curve.chemical_potential((1 - t) * rho),
        rtol=1e-3,
    )


def test_phases_at_low_temperature(curve):
    """Paramagnetic, then ferromagnetic, then paramagnetic again."""
    t = optimal_polarization(curve, [1e-6, 1e-3, 1.45e-3])
    np.testing.assert_allclose(t[[0, 2]], 0.5, atol=1e-3)
    assert t[1] < 0.01


def test_paramagnetic_at_high_temperature(grid):
    curve = FreeEnergyCurve.compute(0.036, grid, rho_max=2e-3, n_densities=300)
    t = optimal_polarization(curve, np.linspace(1e-5, 2e-3, 50))
    np.testing.assert_allclose(t, 0.5, atol=1e-3)


def test_critical_density_at_low_temperature(grid):
    """The transition density converges to (2.7) as T goes to zero."""
    curve = FreeEnergyCurve.compute(0.003, grid, rho_max=2e-3, n_densities=300)
    rho = np.linspace(1.4e-3, 1.5e-3, 201)
    ferromagnetic = optimal_polarization(curve, rho) < 0.4
    transition = rho[ferromagnetic].max()
    assert transition == pytest.approx(CRITICAL_DENSITY, rel=5e-3)


def test_densities_outside_the_range(curve):
    with pytest.raises(ValueError, match="outside the range"):
        optimal_polarization(curve, 3e-3)
