"""Compute the polarization on a (rho, T) grid, and save it for Figure 1.

Usage: python scripts/compute_phase_diagram.py [--help]
The default parameters take about ten minutes on two CPU cores.
"""

import argparse
from pathlib import Path

import numpy as np

from hf_spin import FreeEnergyCurve, MomentumGrid, optimal_polarization

DEFAULT_OUTPUT = Path(__file__).parents[1] / "data" / "phase_diagram.npz"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--t-min", type=float, default=0.002)
    parser.add_argument("--t-max", type=float, default=0.036)
    parser.add_argument("--n-temperatures", type=int, default=171)
    parser.add_argument("--rho-max", type=float, default=0.0016)
    parser.add_argument("--n-densities", type=int, default=800)
    parser.add_argument("--n-momenta", type=int, default=1200)
    parser.add_argument("--k-max", type=float, default=1.5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_arguments()
    grid = MomentumGrid(args.n_momenta, args.k_max)
    temperatures = np.linspace(args.t_min, args.t_max, args.n_temperatures)
    # Quadratic spacing: the diagram varies quickly at low density.
    densities = args.rho_max * np.linspace(0, 1, args.n_densities + 1)[1:] ** 2

    polarization = np.empty((temperatures.size, densities.size))
    for i, temperature in enumerate(temperatures):
        curve = FreeEnergyCurve.compute(temperature, grid, args.rho_max)
        polarization[i] = optimal_polarization(curve, densities)
        print(f"[{i + 1}/{temperatures.size}] T = {temperature:.4f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        temperature=temperatures,
        density=densities,
        polarization=polarization.astype(np.float32),
    )
    print(f"Saved in {args.output}")


if __name__ == "__main__":
    main()
