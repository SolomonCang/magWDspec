"""Magnetic field geometry models for white dwarf spectral convolution.

Each function returns ``(shifts, weights)`` arrays that encode a discrete
representation of the Zeeman broadening kernel evaluated at a reference
wavelength.  The shifts are in Angstroms; weights are normalised to 1.

Four models are provided:

``single_angle``
    Uniform field of known magnitude viewed at a fixed angle θ to the LOS.
``isotropic``
    Uniform field, orientation averaged over all solid angles (equal 1/3
    weight for each of σ−, π, σ+).
``gaussian_B``
    Gaussian distribution of field strengths with isotropic viewing angles.
    Useful for disordered or polycyclic field configurations.
``dipole``
    Centred magnetic dipole, integrated numerically over the visible
    hemisphere.  The polar field strength B_pole and the inclination of the
    magnetic axis to the line of sight can be specified.
"""

import numpy as np
from scipy.stats import norm as _norm

from .zeeman import linear_zeeman_splitting, component_weights


# ---------------------------------------------------------------------------
# Individual geometry models
# ---------------------------------------------------------------------------

def single_angle_distribution(wavelength_AA, B_gauss, cos_theta):
    """Zeeman distribution for a uniform field at a fixed viewing angle.

    Parameters
    ----------
    wavelength_AA : float
        Reference wavelength [Å].
    B_gauss : float
        Magnetic field strength [G].
    cos_theta : float
        cos(θ) where θ is the angle between **B** and the line of sight.

    Returns
    -------
    shifts : ndarray, shape (3,)
        Wavelength shifts [Å] of [σ−, π, σ+].
    weights : ndarray, shape (3,)
        Normalised intensity weights.
    """
    dλ = linear_zeeman_splitting(wavelength_AA, B_gauss)
    w_sm, w_pi, w_sp = component_weights(cos_theta)
    shifts = np.array([-dλ, 0.0, dλ])
    weights = np.array([w_sm, w_pi, w_sp])
    weights /= weights.sum()
    return shifts, weights


def isotropic_distribution(wavelength_AA, B_gauss):
    """Zeeman distribution averaged over all field orientations.

    Integrating the angle-dependent intensity formulae uniformly over the
    sphere gives equal weight 1/3 to each of σ−, π, σ+.

    Parameters
    ----------
    wavelength_AA : float
        Reference wavelength [Å].
    B_gauss : float
        Magnetic field strength [G].

    Returns
    -------
    shifts : ndarray, shape (3,)
        Wavelength shifts [Å] of [σ−, π, σ+].
    weights : ndarray, shape (3,)
        ``[1/3, 1/3, 1/3]``.
    """
    dλ = linear_zeeman_splitting(wavelength_AA, B_gauss)
    shifts = np.array([-dλ, 0.0, dλ])
    weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    return shifts, weights


def gaussian_B_distribution(wavelength_AA, B_mean, B_sigma,
                              n_samples=200, cos_theta=None):
    """Zeeman distribution for a Gaussian spread of field strengths.

    Useful when the field is not perfectly uniform across the emitting region.
    The field magnitudes are drawn from N(B_mean, B_sigma²) (negative values
    are clipped to zero) and each sample uses isotropic angle averaging unless
    a fixed cos_theta is supplied.

    Parameters
    ----------
    wavelength_AA : float
        Reference wavelength [Å].
    B_mean : float
        Mean field strength [G].
    B_sigma : float
        Standard deviation of the field distribution [G].
    n_samples : int
        Number of quadrature points (default 200).
    cos_theta : float or None
        If provided, use a fixed viewing angle instead of isotropic averaging.

    Returns
    -------
    shifts : ndarray
        Wavelength shifts [Å] (length 3 × n_samples).
    weights : ndarray
        Normalised intensity weights.
    """
    # Deterministic quantile sampling of the Gaussian
    quantiles = np.linspace(0.005, 0.995, n_samples)
    B_values = np.clip(_norm.ppf(quantiles, loc=B_mean, scale=B_sigma), 0.0, None)

    all_shifts = []
    all_weights = []

    for B in B_values:
        if cos_theta is None:
            s, w = isotropic_distribution(wavelength_AA, B)
        else:
            s, w = single_angle_distribution(wavelength_AA, B, cos_theta)
        all_shifts.append(s)
        all_weights.append(w / n_samples)  # equal sample weight before normalise

    shifts = np.concatenate(all_shifts)
    weights = np.concatenate(all_weights)
    weights /= weights.sum()
    return shifts, weights


def dipole_distribution(wavelength_AA, B_pole, inclination_deg=0.0,
                         n_theta=80, n_phi=80):
    """Zeeman distribution for a centred magnetic dipole.

    Numerically integrates the Zeeman effect over the visible hemisphere for
    a centred dipole field.  The field magnitude varies with magnetic
    colatitude θ_m as::

        B(θ_m) = (B_pole / 2) × √(1 + 3 cos²θ_m)

    giving B_pole at the magnetic pole and B_pole/2 at the magnetic equator.

    Parameters
    ----------
    wavelength_AA : float
        Reference wavelength [Å].
    B_pole : float
        Polar field strength [G].
    inclination_deg : float
        Inclination of the magnetic axis to the observer's line of sight
        [degrees].  0° = magnetic axis toward observer; 90° = magnetic axis
        in the plane of the sky.
    n_theta : int
        Integration grid points in magnetic colatitude (default 80).
    n_phi : int
        Integration grid points in longitude (default 80).

    Returns
    -------
    shifts : ndarray
        Wavelength shifts [Å] from all surface elements.
    weights : ndarray
        Normalised intensity weights.

    Notes
    -----
    The surface integral is weighted by the projected area element
    ``sin(θ_m) dθ_m dφ_m × (r̂ · ẑ_obs)`` where ẑ_obs is the unit vector
    toward the observer.  Limb darkening is not applied.
    """
    inc = np.radians(inclination_deg)
    cos_inc = np.cos(inc)
    sin_inc = np.sin(inc)

    # Observer direction in the magnetic-frame coordinate system
    # (magnetic axis = z-axis; observer at inclination i from z in x-z plane)
    obs_dir = np.array([sin_inc, 0.0, cos_inc])

    theta_m_arr = np.linspace(0.0, np.pi, n_theta + 1)
    theta_m_arr = 0.5 * (theta_m_arr[:-1] + theta_m_arr[1:])   # cell centres
    phi_m_arr = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    all_shifts = []
    all_weights = []

    for theta_m in theta_m_arr:
        cos_tm = np.cos(theta_m)
        sin_tm = np.sin(theta_m)

        # Dipole field magnitude at this magnetic colatitude
        B_mag = (B_pole / 2.0) * np.sqrt(1.0 + 3.0 * cos_tm ** 2)
        dλ_Z = linear_zeeman_splitting(wavelength_AA, B_mag)

        # Normalisation factor shared by all phi at this theta_m
        B_norm = np.sqrt(1.0 + 3.0 * cos_tm ** 2)

        for phi_m in phi_m_arr:
            cos_pm = np.cos(phi_m)
            sin_pm = np.sin(phi_m)

            # Surface position unit vector in magnetic frame
            r_hat = np.array([sin_tm * cos_pm, sin_tm * sin_pm, cos_tm])

            # Visibility: element must face the observer
            vis = np.dot(r_hat, obs_dir)
            if vis <= 0.0:
                continue

            # Dipole field direction at this surface element (unit vector)
            # B̂ = (2 cos_tm r̂ + sin_tm θ̂_m) / sqrt(1 + 3 cos²tm)
            # θ̂_m = ∂r̂/∂θ_m  (unit vector in direction of increasing θ_m)
            theta_hat_m = np.array([cos_tm * cos_pm, cos_tm * sin_pm, -sin_tm])
            B_hat = (2.0 * cos_tm * r_hat + sin_tm * theta_hat_m) / B_norm

            # cos of angle between B and line of sight
            cos_alpha = np.dot(B_hat, obs_dir)
            cos2_alpha = cos_alpha ** 2
            sin2_alpha = max(0.0, 1.0 - cos2_alpha)

            # Zeeman intensity weights
            w_sigma = (1.0 + cos2_alpha) / 4.0
            w_pi = sin2_alpha / 2.0

            # Projected area element: sin(θ_m) dθ_m dφ_m × vis
            dA = sin_tm * vis

            all_shifts.extend([-dλ_Z, 0.0, dλ_Z])
            all_weights.extend([w_sigma * dA, w_pi * dA, w_sigma * dA])

    if not all_shifts:
        # Degenerate case (entire disk hidden) — return unshifted kernel
        return np.array([0.0]), np.array([1.0])

    shifts = np.array(all_shifts)
    weights = np.array(all_weights)
    weights /= weights.sum()
    return shifts, weights
