"""Main user-facing API for magnetic white dwarf spectral convolution.

Typical usage::

    from magwdspec import convolve_magnetic

    # Apply a 10 MG isotropic field to a spectrum
    flux_obs = convolve_magnetic(wavelengths, flux, B=1e7)

    # Dipole field, 30° inclination
    flux_obs = convolve_magnetic(
        wavelengths, flux, B=5e7,
        geometry='dipole', inclination=30.0
    )

Or with the object-oriented interface::

    from magwdspec import MagneticConvolver

    conv = MagneticConvolver(B=1e7, geometry='isotropic')
    flux_obs = conv.convolve(wavelengths, flux)
"""

import numpy as np

from .geometry import (
    single_angle_distribution,
    isotropic_distribution,
    gaussian_B_distribution,
    dipole_distribution,
)
from .convolution import apply_zeeman_kernel

# Canonical (user-facing) geometry names
_GEOMETRIES_CANONICAL = ('isotropic', 'single_angle', 'gaussian_B', 'dipole')
# Lowercase set used for case-insensitive validation
_GEOMETRIES_LOWER = frozenset(g.lower() for g in _GEOMETRIES_CANONICAL)


def convolve_magnetic(
    wavelengths,
    flux,
    B,
    geometry='isotropic',
    *,
    theta=None,
    B_sigma=None,
    inclination=0.0,
    n_samples=200,
    n_theta=80,
    n_phi=80,
    reference_wavelength=None,
    fill_value='edge',
):
    """Apply magnetic Zeeman broadening to a white dwarf spectrum.

    Splits spectral lines into Zeeman components (σ−, π, σ+) according to
    the specified field geometry and returns the disk-integrated spectrum.
    This is a forward-model step: given an unbroadened spectrum (e.g., from
    a model atmosphere) and a field strength, it produces the spectrum that
    would be observed from a magnetic white dwarf.

    Parameters
    ----------
    wavelengths : array-like
        Wavelength array [Å], monotonically increasing.  Typical spectral
        resolution R = λ/Δλ = 10 – 100 000.
    flux : array-like
        Flux (or normalised flux) array, same length as *wavelengths*.
    B : float
        Magnetic field strength [Gauss].

        - ``geometry='isotropic'`` or ``'single_angle'``: uniform |B|.
        - ``geometry='gaussian_B'``: mean field strength ⟨B⟩.
        - ``geometry='dipole'``: polar field strength B_pole.

    geometry : {'isotropic', 'single_angle', 'gaussian_B', 'dipole'}
        Field geometry model:

        ``'isotropic'`` (default)
            Uniform B, orientation averaged.  Each of σ−, π, σ+ carries
            weight 1/3.  Fast analytical model.
        ``'single_angle'``
            Uniform B at a fixed angle *theta* to the line of sight.
            *theta* [degrees] must be supplied.
        ``'gaussian_B'``
            Gaussian distribution of field strengths N(B, B_sigma²).
            *B_sigma* [Gauss] must be supplied.  Each sample uses isotropic
            angle averaging.
        ``'dipole'``
            Centred magnetic dipole with polar strength *B* and magnetic
            axis inclination *inclination* [degrees] to the LOS.  The
            visible hemisphere is numerically integrated on an n_theta × n_phi
            grid.

    theta : float, optional
        Viewing angle [degrees] for ``geometry='single_angle'``.
    B_sigma : float, optional
        Standard deviation of field distribution [G] for
        ``geometry='gaussian_B'``.
    inclination : float, optional
        Inclination of the magnetic axis to the line of sight [degrees] for
        ``geometry='dipole'`` (default 0°).
    n_samples : int, optional
        Number of B-value samples for ``geometry='gaussian_B'`` (default 200).
    n_theta : int, optional
        Latitudinal integration grid size for ``geometry='dipole'``
        (default 80).
    n_phi : int, optional
        Longitudinal integration grid size for ``geometry='dipole'``
        (default 80).
    reference_wavelength : float, optional
        Wavelength [Å] used to compute the Zeeman kernel.  Defaults to the
        median of *wavelengths*.  Must fall inside the wavelength range for
        meaningful results.
    fill_value : {'edge', 'zero'} or float, optional
        Fill value used when a Zeeman-shifted wavelength falls outside the
        input array.  Default ``'edge'``.

    Returns
    -------
    flux_magnetic : ndarray
        Magnetically broadened flux array (same shape as *flux*).

    Raises
    ------
    ValueError
        If an unknown geometry string is passed, or if required parameters
        for the chosen geometry are missing.

    Examples
    --------
    Simple isotropic broadening at 10 MG:

    >>> import numpy as np
    >>> from magwdspec import convolve_magnetic
    >>> wave = np.linspace(6400, 6700, 3000)
    >>> flux = np.ones_like(wave)
    >>> flux[1400:1600] = 0.5          # synthetic absorption line
    >>> flux_obs = convolve_magnetic(wave, flux, B=1e7)

    Dipole field seen at 45° inclination:

    >>> flux_obs = convolve_magnetic(wave, flux, B=5e7,
    ...                              geometry='dipole', inclination=45.0)
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    flux = np.asarray(flux, dtype=float)

    if reference_wavelength is None:
        reference_wavelength = float(np.median(wavelengths))

    geometry = geometry.lower()
    if geometry not in _GEOMETRIES_LOWER:
        raise ValueError(
            f"Unknown geometry '{geometry}'. "
            f"Choose one of: {_GEOMETRIES_CANONICAL}"
        )

    # Build the Zeeman kernel for the chosen geometry
    if geometry == 'isotropic':
        shifts, weights = isotropic_distribution(reference_wavelength, B)

    elif geometry == 'single_angle':
        if theta is None:
            raise ValueError(
                "Parameter 'theta' [degrees] is required for "
                "geometry='single_angle'."
            )
        cos_theta = np.cos(np.radians(float(theta)))
        shifts, weights = single_angle_distribution(
            reference_wavelength, B, cos_theta
        )

    elif geometry == 'gaussian_b':
        if B_sigma is None:
            raise ValueError(
                "Parameter 'B_sigma' [Gauss] is required for "
                "geometry='gaussian_B'."
            )
        shifts, weights = gaussian_B_distribution(
            reference_wavelength, B, B_sigma, n_samples=n_samples
        )

    elif geometry == 'dipole':
        shifts, weights = dipole_distribution(
            reference_wavelength, B,
            inclination_deg=float(inclination),
            n_theta=n_theta,
            n_phi=n_phi,
        )

    return apply_zeeman_kernel(
        wavelengths, flux, shifts, weights,
        reference_wavelength=reference_wavelength,
        fill_value=fill_value,
    )


class MagneticConvolver:
    """Reusable convolver for a fixed magnetic field configuration.

    Building the Zeeman kernel (especially for the ``'dipole'`` and
    ``'gaussian_B'`` geometries) can be expensive.  This class computes
    the kernel once and caches it so that the same configuration can be
    applied to multiple spectra cheaply.

    Parameters
    ----------
    B : float
        Magnetic field strength [Gauss].
    geometry : str
        Field geometry model (same choices as :func:`convolve_magnetic`).
    reference_wavelength : float
        Wavelength [Å] at which the kernel is computed.  Should be near the
        centre of the spectral lines of interest.
    **kwargs
        All keyword arguments accepted by :func:`convolve_magnetic`
        (``theta``, ``B_sigma``, ``inclination``, ``n_samples``,
        ``n_theta``, ``n_phi``) are forwarded to the geometry function.

    Examples
    --------
    >>> from magwdspec import MagneticConvolver
    >>> conv = MagneticConvolver(B=1e7, geometry='isotropic',
    ...                          reference_wavelength=6563.0)
    >>> flux_obs = conv.convolve(wavelengths, flux)
    """

    def __init__(self, B, geometry='isotropic', reference_wavelength=6563.0,
                 **kwargs):
        self.B = float(B)
        self.geometry = geometry.lower()
        self.reference_wavelength = float(reference_wavelength)

        # Pre-compute and cache the Zeeman kernel
        self._shifts, self._weights = self._build_kernel(**kwargs)

    def _build_kernel(self, **kwargs):
        """Build the Zeeman kernel for the stored configuration."""
        lam = self.reference_wavelength
        g = self.geometry

        if g == 'isotropic':
            return isotropic_distribution(lam, self.B)

        elif g == 'single_angle':
            theta = kwargs.get('theta')
            if theta is None:
                raise ValueError(
                    "Parameter 'theta' [degrees] is required for "
                    "geometry='single_angle'."
                )
            cos_theta = np.cos(np.radians(float(theta)))
            return single_angle_distribution(lam, self.B, cos_theta)

        elif g == 'gaussian_b':
            B_sigma = kwargs.get('B_sigma')
            if B_sigma is None:
                raise ValueError(
                    "Parameter 'B_sigma' [Gauss] is required for "
                    "geometry='gaussian_B'."
                )
            n_samples = kwargs.get('n_samples', 200)
            return gaussian_B_distribution(lam, self.B, B_sigma,
                                           n_samples=n_samples)

        elif g == 'dipole':
            inclination = kwargs.get('inclination', 0.0)
            n_theta = kwargs.get('n_theta', 80)
            n_phi = kwargs.get('n_phi', 80)
            return dipole_distribution(
                lam, self.B,
                inclination_deg=float(inclination),
                n_theta=n_theta,
                n_phi=n_phi,
            )

        raise ValueError(
            f"Unknown geometry '{g}'. Choose one of: {_GEOMETRIES_CANONICAL}"
        )

    def convolve(self, wavelengths, flux, fill_value='edge'):
        """Apply the stored Zeeman kernel to a spectrum.

        Parameters
        ----------
        wavelengths : array-like
            Wavelength array [Å].
        flux : array-like
            Flux array.
        fill_value : {'edge', 'zero'} or float
            Fill value outside the wavelength range (default ``'edge'``).

        Returns
        -------
        flux_magnetic : ndarray
            Magnetically broadened flux.
        """
        return apply_zeeman_kernel(
            wavelengths, flux,
            self._shifts, self._weights,
            reference_wavelength=self.reference_wavelength,
            fill_value=fill_value,
        )

    def __repr__(self):
        return (
            f"MagneticConvolver("
            f"B={self.B:.3g} G, "
            f"geometry='{self.geometry}', "
            f"reference_wavelength={self.reference_wavelength:.1f} Å)"
        )
