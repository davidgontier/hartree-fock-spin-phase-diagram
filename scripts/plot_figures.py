"""Reproduce the six figures of the article in the folder ``figures/``.

Usage: python scripts/plot_figures.py
Figure 1 reads ``data/phase_diagram.npz`` (see ``compute_phase_diagram.py``).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Polygon
from scipy.interpolate import splev, splprep

from hf_spin import MomentumGrid, solve_at_density
from hf_spin.zero_temperature import (
    coulomb_chemical_potential,
    riesz_couplings,
    riesz_profile,
    two_riesz_energy,
)

ROOT = Path(__file__).parents[1]

INK, MUTED = "#191919", "#666666"
BLUE, RED = "#257de0", "#dc3c3d"
BLUES = ["#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#84b9f3", "#9dc8f7", "#b6d5f8"]
BLUES += ["#dbeafb"]

STYLE = {
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlesize": 10,
    "font.size": 10,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}

# Parameters of Section 3.2: a sum of two Riesz interactions.
TWO_RIESZ = {"couplings": (1 / 2, 1), "exponents": (1 / 5, 14 / 5)}


def save(figure, name):
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print(f"Saved {path.relative_to(ROOT)}")


def plot_profiles(profiles, titles, n_columns):
    """Small multiples of functions of t, on [0, 1/2], with their minima."""
    n_rows = int(np.ceil(len(profiles) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(2.1 * n_columns, 1.9 * n_rows),
        layout="constrained",
        squeeze=False,
    )
    t = np.linspace(0, 0.5, 2001)
    for ax, profile, title in zip(axes.flat, profiles, titles, strict=True):
        values = profile(t)
        # At a first-order transition the two minima agree up to rounding errors.
        minima = np.flatnonzero(values - values.min() < 1e-12 * np.ptp(values))
        ax.plot(t, values, color=BLUE)
        ax.plot(t[minima], values[minima], "o", color=INK, clip_on=False, zorder=3)
        ax.set(title=title, xticks=[0, 0.25, 0.5], yticks=[], xlabel="$t$")
        ax.margins(y=0.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("energy")
    return figure


def ferromagnetic_region(rho, temperature, polarization):
    """Boundary of the ferromagnetic region, and polarization extended beyond it.

    The polarization jumps across part of the boundary, and contour lines would
    follow the cells of the grid there. We therefore continue it by a constant to the
    right of the region, and clip the plot along the boundary.
    """
    extended = polarization.copy()
    edges = np.concatenate([[0], rho])
    left, right = [], []  # rows (density, temperature, half-width of the cell)
    for i, row in enumerate(polarization):
        inside = np.flatnonzero(row < 0.495)
        if inside.size == 0:
            continue
        first, last = inside[0], inside[-1]
        extended[i, last + 1 :] = row[last]
        for side, cell in ((left, first), (right, last + 1)):
            low, high = edges[cell : cell + 2]
            side.append(((low + high) / 2, temperature[i], (high - low) / 2))
    *points, half_width = np.transpose(left + right[::-1])
    # A parametric spline closes the curve at the top. It is smoothed within the
    # resolution of the density grid: a uniform error on [-1, 1] has variance 1/3.
    scale = np.ptp(points, axis=1)
    weights = scale[0] / np.maximum(half_width, 1e-3)
    spline, _ = splprep(points / scale[:, None], w=weights, s=half_width.size / 3)
    boundary = scale * np.transpose(splev(np.linspace(0, 1, 2000), spline))
    return boundary, extended


def figure_1():
    """Phase diagram: level sets of the polarization."""
    data = np.load(ROOT / "data" / "phase_diagram.npz")
    rho, temperature = 1e3 * data["density"], data["temperature"]
    boundary, polarization = ferromagnetic_region(
        rho, temperature, data["polarization"]
    )
    levels = [1e-4, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]

    figure, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    region = Polygon(boundary, transform=ax.transData)
    bounds = [0, *levels, 0.51]
    filled = ax.contourf(
        rho,
        temperature,
        polarization,
        levels=bounds,
        cmap=ListedColormap(BLUES),
        norm=BoundaryNorm(bounds, len(BLUES)),
    )
    filled.set_clip_path(region)
    lines = ax.contour(
        rho, temperature, polarization, levels=levels, colors="white", linewidths=0.8
    )
    # Labels are placed where each level crosses this vertical line.
    column = np.searchsorted(rho, 0.55)
    heights = [np.interp(x, polarization[:, column], temperature) for x in levels]
    labels = ax.clabel(
        lines, fmt="%g", fontsize=8, manual=[(rho[column], y) for y in heights]
    )
    for label, level in zip(labels, levels, strict=True):
        label.set_color("white" if level < 0.1 else INK)
    lines.set_clip_path(region)
    ax.plot(*boundary.T, color=INK, linewidth=1.8)
    ax.text(1.25, 0.030, "paramagnetic\n($t = 1/2$)", ha="center", color=INK)
    ax.text(0.75, 0.0055, "ferromagnetic ($t < 1/2$)", ha="center", color="white")
    ax.set(
        xlim=(0, 1.6),
        ylim=(0.003, 0.035),
        xlabel=r"density $\rho$ ($\times 10^{-3}$)",
        ylabel="temperature $T$",
        title="Polarization $t$ of the Hartree-Fock electron gas",
    )
    save(figure, "fig1_phase_diagram")


def figure_2():
    """Chemical potential as a function of the density."""
    grid = MomentumGrid()
    figure, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    rho = 0.0035 * np.linspace(0, 1, 401)[1:] ** 3
    ax.plot(1e3 * rho, coulomb_chemical_potential(rho), color=INK, label="$T = 0$")
    for temperature, color in ((0.01, RED), (0.03, BLUE)):
        states = solve_at_density(rho, temperature, grid)
        ax.plot(1e3 * rho, states.mu, color=color, label=f"$T = {temperature}$")
    ax.set(
        xlim=(-0.05, 3.5),
        ylim=(-0.06, -0.01),
        xlabel=r"density $\rho$ ($\times 10^{-3}$)",
        ylabel=r"chemical potential $\mu$",
    )
    ax.legend()
    save(figure, "fig2_chemical_potential")


def figure_3():
    """First-order transition: Coulomb interaction, d = 3 and s = 1."""
    (critical,) = riesz_couplings(s=1)
    # The coupling lambda is a decreasing function of rho when s < 2.
    couplings = [critical + 0.05, critical, critical - 0.05]
    profiles = [lambda t, c=c: riesz_profile(t, c, s=1) for c in couplings]
    titles = [rf"$\rho {sign} \rho_c$" for sign in ("<", "=", ">")]
    save(plot_profiles(profiles, titles, 3), "fig3_first_order")


def figure_4():
    """Second-order transition: Riesz interaction, d = 3 and s = 5/2."""
    low, high = riesz_couplings(s=5 / 2)
    # The coupling lambda is an increasing function of rho when s > 2.
    thetas = [-0.25, 0.25, 0.5, 0.75, 1]
    couplings = [(1 - theta) * low + theta * high for theta in thetas]
    profiles = [lambda t, c=c: riesz_profile(t, c, s=5 / 2) for c in couplings]
    figure = plot_profiles(profiles, [rf"$\theta = {x}$" for x in thetas], 5)
    figure.suptitle(
        r"$\lambda = (1 - \theta)\,\lambda_{\min} + \theta\,\lambda_{\max}$"
    )
    save(figure, "fig4_second_order")


def figure_5():
    """Polarization for a sum of two Riesz interactions."""
    rho = np.linspace(0, 0.25, 2001)[1:]
    t = np.linspace(0, 0.5, 2001)
    energy = two_riesz_energy(t[:, None], rho, **TWO_RIESZ)
    figure, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    ax.plot(rho, t[np.argmin(energy, axis=0)], color=BLUE)
    ax.set(xlabel=r"density $\rho$", ylabel="polarization $t$", xlim=(0, 0.25))
    save(figure, "fig5_two_transitions")


def figure_6():
    """Energy profiles for a sum of two Riesz interactions."""
    densities = [0.02, 0.03, 0.04, 0.18, 0.19, 0.2, 0.205, 0.21, 0.25]
    profiles = [lambda t, r=r: two_riesz_energy(t, r, **TWO_RIESZ) for r in densities]
    titles = [rf"$\rho = {r}$" for r in densities]
    save(plot_profiles(profiles, titles, 3), "fig6_two_transitions_profiles")


def main():
    plt.rcParams.update(STYLE)
    for figure in (figure_1, figure_2, figure_3, figure_4, figure_5, figure_6):
        figure()


if __name__ == "__main__":
    main()
