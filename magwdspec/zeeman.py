"""Zeeman effect physics for white dwarf spectral lines.

A magnetic field B splits each spectral line into three groups of components:

  - sigma-minus (Δm = -1): shifted to *shorter* wavelengths by Δλ_Z
  - pi          (Δm =  0): near the rest wavelength (no linear shift)
  - sigma-plus  (Δm = +1): shifted to *longer*  wavelengths by Δλ_Z

Linear Zeeman splitting (in Angstroms)::

    Δλ_Z = ZEEMAN_SPLIT_CONST × B[G] × λ[Å]²
         ≈ 4.6686 × 10⁻¹³ × B[G] × λ[Å]²

At B = 1 MG (10⁶ G) and Hα (λ = 6563 Å): Δλ_Z ≈ 20 Å

The relative intensities of the components depend on the angle θ between the
magnetic field direction and the observer's line of sight:

  - σ± : I ∝ (1 + cos²θ) / 4  (each component)
  - π  : I ∝ sin²θ / 2

Averaged over all orientations (isotropic limit): each component carries
equal weight 1/3.
"""

import numpy as np
from .constants import ZEEMAN_SPLIT_CONST


def linear_zeeman_splitting(wavelength_AA, B_gauss):
    """Compute the linear Zeeman splitting in Angstroms.

    The sigma-plus component is shifted to ``wavelength + delta_lambda``
    and the sigma-minus component to ``wavelength - delta_lambda``.

    Parameters
    ----------
    wavelength_AA : float or array-like
        Wavelength(s) in Angstroms.
    B_gauss : float
        Magnetic field strength in Gauss.

    Returns
    -------
    delta_lambda : float or ndarray
        Linear Zeeman splitting Δλ_Z [Å] (always ≥ 0).

    Examples
    --------
    >>> linear_zeeman_splitting(6563.0, 1e6)  # Hα, 1 MG
    20.09...
    """
    return ZEEMAN_SPLIT_CONST * B_gauss * np.asarray(wavelength_AA, dtype=float) ** 2


def component_weights(cos_theta):
    """Compute intensity weights of the three Zeeman components.

    Parameters
    ----------
    cos_theta : float
        Cosine of the angle θ between the magnetic field and the line of
        sight.  ``cos_theta = 1`` is the longitudinal (field along LOS)
        geometry; ``cos_theta = 0`` is the transverse geometry.

    Returns
    -------
    w_sigma_minus : float
    w_pi : float
    w_sigma_plus : float
        Relative weights of σ−, π, σ+ (sum to 1).
    """
    cos2 = float(cos_theta) ** 2
    sin2 = max(0.0, 1.0 - cos2)
    w_sigma = (1.0 + cos2) / 4.0  # same for σ+ and σ−
    w_pi = sin2 / 2.0
    return w_sigma, w_pi, w_sigma


def zeeman_components(wavelength_AA, B_gauss, cos_theta):
    """Return Zeeman component shifts and weights for a fixed field angle.

    Parameters
    ----------
    wavelength_AA : float
        Reference wavelength in Angstroms.
    B_gauss : float
        Magnetic field strength in Gauss.
    cos_theta : float
        Cosine of the angle between **B** and the line of sight.

    Returns
    -------
    shifts : ndarray, shape (3,)
        Wavelength shifts [Å] of [σ−, π, σ+] components.
    weights : ndarray, shape (3,)
        Normalised intensity weights (sum to 1).

    Examples
    --------
    >>> shifts, w = zeeman_components(6563.0, 1e7, cos_theta=0.0)  # transverse
    >>> # Expect  w ≈ [0.25, 0.50, 0.25]
    """
    dλ = linear_zeeman_splitting(wavelength_AA, B_gauss)
    shifts = np.array([-dλ, 0.0, dλ])
    w_sm, w_pi, w_sp = component_weights(cos_theta)
    weights = np.array([w_sm, w_pi, w_sp])
    weights /= weights.sum()
    return shifts, weights
