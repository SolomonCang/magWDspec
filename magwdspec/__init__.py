"""magwdspec — Magnetic White Dwarf Spectral Convolution Tool
=============================================================

Build a forward model of white dwarf spectral lines broadened by
ultra-high magnetic fields (megagauss scale).

Quick start::

    from magwdspec import convolve_magnetic
    import numpy as np

    # Build a toy Hα absorption spectrum
    wave = np.linspace(6400, 6700, 3000)   # Å
    flux = np.ones_like(wave)
    flux[1400:1600] = 0.5                   # absorption feature

    # Apply 10 MG isotropic field
    flux_obs = convolve_magnetic(wave, flux, B=1e7)

    # Dipole field, 30° inclination, 50 MG polar strength
    flux_obs = convolve_magnetic(wave, flux, B=5e7,
                                 geometry='dipole', inclination=30.0)

Class interface (caches the kernel for repeated use)::

    from magwdspec import MagneticConvolver

    conv = MagneticConvolver(B=1e7, geometry='isotropic',
                              reference_wavelength=6563.0)
    flux_obs = conv.convolve(wave, flux)
"""

from .core import MagneticConvolver, convolve_magnetic
from .zeeman import linear_zeeman_splitting, zeeman_components
from . import constants, geometry, zeeman, convolution

__version__ = "0.1.0"
__all__ = [
    "MagneticConvolver",
    "convolve_magnetic",
    "linear_zeeman_splitting",
    "zeeman_components",
    "constants",
    "geometry",
    "zeeman",
    "convolution",
]
