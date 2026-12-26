"""Radial momentum grid and discretized Coulomb exchange operator (d = 3)."""

import numpy as np


class MomentumGrid:
    """Midpoint grid on ``[0, k_max]`` for radial functions of ``k`` in R^3.

    For a radial state ``g``, the density is

        rho = 1/(2 pi^2) * int_0^infty k^2 g(k) dk,

    and the exchange potential ``V = g * w``, with ``w(k) = 1/(2 pi^2 |k|^2)``, is

        V(k) = 1/(pi k) * int_0^infty s g(s) log((k + s)/|k - s|) ds.

    Extending ``g`` to an even function, the integral becomes a convolution of the
    odd function ``s g(s)`` with ``-log|k - s|`` on the whole line. We use the
    trapezoidal rule and replace the infinite value of the logarithm at ``s = k`` by
    ``log(dk / 2 pi)``. This is the standard correction for a logarithmic
    singularity, and the resulting error is O(dk^3) for smooth ``g``.

    Parameters
    ----------
    n_points : int
        Number of grid points.
    k_max : float
        Momentum cutoff. States must be negligible beyond it.

    Attributes
    ----------
    k : ndarray, shape (n_points,)
        Grid points ``(j + 1/2) dk``.
    dk : float
        Grid spacing.
    density_weights : ndarray, shape (n_points,)
        Weights such that ``rho = density_weights @ g``.
    """

    def __init__(self, n_points: int = 1200, k_max: float = 1.5):
        self.dk = k_max / n_points
        self.k = (np.arange(n_points) + 0.5) * self.dk
        self.density_weights = self.k**2 * self.dk / (2 * np.pi**2)

        k = self.k
        difference = np.abs(k[:, None] - k[None, :])
        np.fill_diagonal(difference, self.dk / (2 * np.pi))
        log_kernel = np.log((k[:, None] + k[None, :]) / difference)
        # Matrix of g -> V, including the quadrature weights.
        self._exchange = (self.dk / np.pi) * log_kernel * (k[None, :] / k[:, None])

    def density(self, g: np.ndarray) -> np.ndarray:
        """Density of ``g``. The first axis of ``g`` is the momentum axis."""
        return self.density_weights @ g

    def exchange_potential(self, g: np.ndarray) -> np.ndarray:
        """Exchange potential ``V = g * w`` on the grid."""
        return self._exchange @ g
