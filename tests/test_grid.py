import numpy as np
import pytest

from hf_spin import MomentumGrid


def gaussian_errors(n_points):
    """Errors on the density and exchange energy of g(k) = exp(-k^2 / (2 a^2)).

    In position space g becomes a Gaussian, and both quantities are explicit.
    """
    a = 0.2
    grid = MomentumGrid(n_points, k_max=2.0)
    g = np.exp(-(grid.k**2) / (2 * a**2))
    exchange = grid.density(g * grid.exchange_potential(g)) / 2
    return (
        abs(grid.density(g) / (a**3 / (2 * np.pi) ** 1.5) - 1),
        abs(exchange / (a**4 / (8 * np.pi**2)) - 1),
    )


def test_gaussian_state():
    density_error, exchange_error = gaussian_errors(400)
    assert density_error < 1e-12
    assert exchange_error < 1e-5


def test_exchange_converges_at_third_order():
    errors = [gaussian_errors(n)[1] for n in (100, 200, 400)]
    assert errors[0] / errors[1] > 7
    assert errors[1] / errors[2] > 7


def test_exchange_is_positive(grid):
    """The exchange energy is a positive quadratic form, as in the continuum."""
    identity = np.eye(grid.k.size)
    form = grid.density_weights[:, None] * grid.exchange_potential(identity)
    np.testing.assert_allclose(form, form.T, atol=1e-18)
    assert np.linalg.eigvalsh(form).min() > -1e-18


@pytest.mark.parametrize("fermi_momentum", [0.2, 0.4])
def test_potential_of_a_ball(fermi_momentum):
    """At k = 0 the exchange potential of the ball of radius kF is 2 kF / pi."""
    grid = MomentumGrid(3000, k_max=1.5)
    potential = grid.exchange_potential((grid.k < fermi_momentum).astype(float))
    assert potential[0] == pytest.approx(2 * fermi_momentum / np.pi, rel=1e-3)
