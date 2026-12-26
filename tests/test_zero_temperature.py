import numpy as np
import pytest

from hf_spin.zero_temperature import (
    CRITICAL_DENSITY,
    coulomb_chemical_potential,
    coulomb_energy,
    riesz_couplings,
    riesz_profile,
    two_riesz_energy,
)

T_GRID = np.linspace(0, 0.5, 5001)


def test_critical_density():
    """At the transition both phases have the same energy; rs = 5.45 in textbooks."""
    rho = CRITICAL_DENSITY
    assert coulomb_energy(rho) == pytest.approx(2 * coulomb_energy(rho / 2), rel=1e-12)
    assert (3 / (4 * np.pi * rho)) ** (1 / 3) == pytest.approx(5.45, abs=5e-3)


def test_chemical_potential():
    rho, step = 1e-3, 1e-8
    slope = (coulomb_energy(rho + step) - coulomb_energy(rho - step)) / (2 * step)
    assert coulomb_chemical_potential(rho) == pytest.approx(slope, rel=1e-6)


def polarization(coupling, s):
    return T_GRID[np.argmin(riesz_profile(T_GRID, coupling, s))]


def test_first_order_transition():
    (critical,) = riesz_couplings(s=1)
    assert polarization(critical + 1e-3, s=1) == 0
    assert polarization(critical - 1e-3, s=1) == 0.5


def test_second_order_transition():
    low, high = riesz_couplings(s=2.5)
    assert polarization(low - 1e-3, s=2.5) == 0.5
    assert polarization(high + 1e-3, s=2.5) == 0
    inside = [polarization(c, s=2.5) for c in np.linspace(low, high, 12)[1:-1]]
    assert np.all(np.diff(inside) < 0)


@pytest.mark.parametrize("s", [0, 2, 3])
def test_invalid_exponents(s):
    with pytest.raises(ValueError, match="0 < s < d"):
        riesz_couplings(s)


def test_successive_transitions_with_two_interactions():
    """Figure 5: ferromagnetic, paramagnetic, then ferromagnetic."""
    rho = np.array([0.02, 0.1, 0.25])
    energy = two_riesz_energy(T_GRID[:, None], rho, (1 / 2, 1), (1 / 5, 14 / 5))
    np.testing.assert_allclose(T_GRID[np.argmin(energy, axis=0)], [0, 0.5, 0])
