# Spin symmetry breaking in the Hartree-Fock electron gas

[![tests](https://github.com/davidgontier/hartree-fock-spin-phase-diagram/actions/workflows/tests.yml/badge.svg)](https://github.com/davidgontier/hartree-fock-spin-phase-diagram/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-1812.07679-b31b1b.svg)](https://arxiv.org/abs/1812.07679)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This code computes the phase diagram of the translation-invariant Hartree-Fock
electron gas in three dimensions, at positive temperature. The initial code was written by David GONTIER in 2018, and has been rewritten by Claude Opus 5.6 in 2026 (see below for a list of main differences).


It reproduces the figures of the article

> D. Gontier and M. Lewin, *Spin symmetry breaking in the translation-invariant
> Hartree-Fock electron gas*, SIAM J. Math. Anal. **51**(4), 3388-3423 (2019).
> [Journal](https://doi.org/10.1137/19M1243142) ·
> [arXiv](https://arxiv.org/abs/1812.07679)

![Phase diagram](figures/fig1_phase_diagram.png)

The gas is *paramagnetic* when its two spin populations are equal, and
*ferromagnetic* otherwise. The polarization $t \in [0, 1/2]$ is the fraction of the
electrons in the minority spin state.

## The model

By Theorem 2.2 of the article, the spin variable can be eliminated. The free energy
per unit volume, at density $\rho$ and temperature $T$, is

$$E(\rho, T) = \min_{0 \le t \le 1/2} \left[ E_0(t\rho, T) + E_0((1-t)\rho, T) \right],$$

where $E_0$ is the minimal free energy for spinless electrons. Its minimizers
$0 \le g(k) \le 1$ solve

$$g(k) = \left[ 1 + \exp\left( \frac{1}{T} \left( \frac{k^2}{2} - (g * w)(k) - \mu \right) \right) \right]^{-1},
\qquad w(k) = \frac{1}{2\pi^2 |k|^2}.$$

For a given chemical potential $\mu$, this equation may have several solutions. The
two spin populations can then have different densities, which breaks the spin symmetry.

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/davidgontier/hartree-fock-spin-phase-diagram.git
cd hartree-fock-spin-phase-diagram
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```python
import numpy as np
from hf_spin import FreeEnergyCurve, MomentumGrid, optimal_polarization

grid = MomentumGrid()
curve = FreeEnergyCurve.compute(temperature=0.01, grid=grid, rho_max=2e-3)
optimal_polarization(curve, rho=[1e-6, 1e-3, 1.45e-3])
# array([0.5       , 0.00051272, 0.5       ])
```

To plot the six figures of the article, from the phase diagram stored in `data/`:

```bash
python scripts/plot_figures.py
```

To compute the phase diagram again (about ten minutes on two CPU cores):

```bash
python scripts/compute_phase_diagram.py
```

| File | Content |
|---|---|
| `src/hf_spin/grid.py` | momentum grid and exchange operator |
| `src/hf_spin/no_spin.py` | solver for the no-spin problem |
| `src/hf_spin/polarization.py` | minimization over the polarization $t$ |
| `src/hf_spin/zero_temperature.py` | explicit formulas at $T = 0$ |
| `scripts/` | computation of the phase diagram, and figures |
| `tests/` | tests, including the exact results of the article |

## Numerical method

1. **Exchange term.** The radial convolution with $w$ has a logarithmic singularity.
   It is computed with a corrected trapezoidal rule, with an error $O(\delta k^3)$.
2. **No-spin problem.** We iterate the equation on $g$ at fixed density, and adjust
   $\mu$ at each step. The free energy decreases along the iterations, because the
   exchange term is concave.
3. **Polarization.** We interpolate $\rho \mapsto E_0(\rho, T)$ using its exact
   derivative $\mu$, and minimize over $t$.

Step 2 gives critical points at fixed density. They are the minimizers if the
no-spin problem has a unique critical point at each density. The article proves this
in part of the $(\rho, T)$ plane. It also conjectures that the minimizer is always
unique (Conjecture 2.5).

### Differences with the 2018 computation

The code was rewritten in 2026, and the published figures come from an earlier
version. That version iterated the equation at fixed $\mu$, where the solution is not
unique, and its quadrature was less accurate. The free energies differ by about 0.1%
in most of the diagram, and by up to a few percent at low density and low
temperature. 

## Citation

If you use this code, please cite the article:

```bibtex
@article{GontierLewin2019,
  author  = {Gontier, David and Lewin, Mathieu},
  title   = {Spin symmetry breaking in the translation-invariant {H}artree--{F}ock electron gas},
  journal = {SIAM J. Math. Anal.},
  volume  = {51},
  number  = {4},
  pages   = {3388--3423},
  year    = {2019},
  doi     = {10.1137/19M1243142}
}
```

## License and funding

The code is distributed under the [MIT license](LICENSE). The article received
funding from the European Research Council (ERC) under the European Union's Horizon
2020 research and innovation programme (grant MDFT 725528 of Mathieu Lewin).
