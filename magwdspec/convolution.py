"""Spectral convolution routines for Zeeman broadening.

The core algorithm redistributes flux according to a set of discrete
Zeeman components (shifts δᵢ, weights wᵢ):

    F_out(λ) = Σᵢ wᵢ × F_in(λ − δᵢ(λ))

where the shifts scale with wavelength as

    δᵢ(λ) = δᵢ(λ_ref) × (λ / λ_ref)²

to capture the λ²-dependence of the linear Zeeman effect across a broad
spectral window.  Flux at shifted positions is obtained by linear
interpolation of the input spectrum.
"""

import numpy as np


def apply_zeeman_kernel(wavelengths, flux, shifts, weights,
                         reference_wavelength=None, fill_value='edge'):
    """Apply a discrete Zeeman kernel to a spectrum.

    Computes the magnetically-broadened spectrum::

        F_out(λ) = Σᵢ wᵢ × F_in(λ − δᵢ(λ))

    where ``δᵢ(λ) = shifts[i] × (λ / λ_ref)²`` rescales each component
    shift for the quadratic wavelength dependence of the Zeeman effect.

    Parameters
    ----------
    wavelengths : array-like
        Wavelength array [Å], monotonically increasing.
    flux : array-like
        Input flux array (same length as *wavelengths*).
    shifts : array-like
        Zeeman component wavelength shifts [Å] evaluated at
        *reference_wavelength*.
    weights : array-like
        Normalised component weights (must be ≥ 0; will be re-normalised
        internally).
    reference_wavelength : float, optional
        Wavelength [Å] at which *shifts* were computed.  Defaults to the
        median of *wavelengths*.
    fill_value : {'edge', 'zero'} or float
        Fill value for wavelengths outside the input range.
        ``'edge'`` (default) uses the first/last flux value;
        ``'zero'`` uses 0; any float is used directly.

    Returns
    -------
    flux_out : ndarray
        Magnetically-broadened flux array (same shape as *flux*).
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    flux = np.asarray(flux, dtype=float)
    shifts = np.asarray(shifts, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if reference_wavelength is None:
        reference_wavelength = float(np.median(wavelengths))

    # Re-normalise weights
    w_total = weights.sum()
    if w_total == 0:
        raise ValueError("All component weights are zero.")
    weights = weights / w_total

    # Fill values at the spectral edges
    if fill_value == 'edge':
        left_fill = float(flux[0])
        right_fill = float(flux[-1])
    elif fill_value == 'zero':
        left_fill = 0.0
        right_fill = 0.0
    else:
        left_fill = float(fill_value)
        right_fill = float(fill_value)

    # Quadratic wavelength scaling of the shifts:
    # delta_i(lambda) = shifts[i] * (lambda / lambda_ref)^2
    lambda_scale = (wavelengths / reference_wavelength) ** 2

    flux_out = np.zeros_like(flux)
    for shift, weight in zip(shifts, weights):
        if weight == 0.0:
            continue
        # Interpolate F_in at (lambda - delta_i(lambda))
        shifted_wavelengths = wavelengths - shift * lambda_scale
        flux_shifted = np.interp(
            shifted_wavelengths,
            wavelengths,
            flux,
            left=left_fill,
            right=right_fill,
        )
        flux_out += weight * flux_shifted

    return flux_out
