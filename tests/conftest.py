import pytest

from hf_spin import MomentumGrid


@pytest.fixture(scope="session")
def grid():
    """A coarse grid: accurate enough for the tests, and fast."""
    return MomentumGrid(n_points=600, k_max=1.5)
