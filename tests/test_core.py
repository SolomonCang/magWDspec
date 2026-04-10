"""Tests for magwdspec.core — end-to-end convolution API."""

import numpy as np
import pytest

from magwdspec import convolve_magnetic, MagneticConvolver
from magwdspec.zeeman import linear_zeeman_splitting


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_spectrum(lam_center=6563.0, window=300.0, n=3000, depth=0.5):
    """Return (wavelengths, flux) with a single Gaussian absorption line."""
    wave = np.linspace(lam_center - window / 2,
                       lam_center + window / 2, n)
    sigma = 2.0  # Å
    flux = 1.0 - depth * np.exp(-0.5 * ((wave - lam_center) / sigma) ** 2)
    return wave, flux


# ---------------------------------------------------------------------------
# convolve_magnetic – geometry dispatch
# ---------------------------------------------------------------------------

class TestConvolveMagnetic:
    """High-level tests for convolve_magnetic."""

    def test_isotropic_returns_array(self):
        wave, flux = make_spectrum()
        result = convolve_magnetic(wave, flux, B=1e7, geometry='isotropic')
        assert isinstance(result, np.ndarray)
        assert result.shape == flux.shape

    def test_zero_field_identity(self):
        """B=0 should return the input spectrum unchanged."""
        wave, flux = make_spectrum()
        result = convolve_magnetic(wave, flux, B=0.0, geometry='isotropic')
        np.testing.assert_allclose(result, flux, rtol=1e-10)

    def test_flux_conservation_isotropic(self):
        """Total flux (trapezoid integral) should be conserved.

        At 1 MG, the sigma-component shifts are ~20 Å — well within the
        300 Å spectral window — so edge-fill artefacts are negligible.
        """
        wave, flux = make_spectrum()
        result = convolve_magnetic(wave, flux, B=1e6, geometry='isotropic')
        assert np.trapezoid(result, wave) == pytest.approx(
            np.trapezoid(flux, wave), rel=1e-3
        )

    def test_single_angle_requires_theta(self):
        wave, flux = make_spectrum()
        with pytest.raises(ValueError, match="theta"):
            convolve_magnetic(wave, flux, B=1e7, geometry='single_angle')

    def test_gaussian_B_requires_B_sigma(self):
        wave, flux = make_spectrum()
        with pytest.raises(ValueError, match="B_sigma"):
            convolve_magnetic(wave, flux, B=1e7, geometry='gaussian_B')

    def test_unknown_geometry_raises(self):
        wave, flux = make_spectrum()
        with pytest.raises(ValueError, match="Unknown geometry"):
            convolve_magnetic(wave, flux, B=1e7, geometry='invalid_model')

    def test_single_angle_longitudinal_two_peaks(self):
        """Longitudinal view: the line should show two sigma components."""
        wave, flux = make_spectrum(lam_center=6563.0, window=400.0, n=5000,
                                   depth=0.8)
        B = 2e6   # 2 MG — splitting ~40 Å, fits well inside 400 Å window
        result = convolve_magnetic(wave, flux, B=B,
                                   geometry='single_angle', theta=0.0)
        dλ = linear_zeeman_splitting(6563.0, B)
        # Absorption dips should be near 6563 ± dλ
        absorption = 1.0 - result
        idx_minus = np.argmin(np.abs(wave - (6563.0 - dλ)))
        idx_plus  = np.argmin(np.abs(wave - (6563.0 + dλ)))
        # The absorption at the predicted sigma positions should be significant
        assert absorption[idx_minus] > 0.1
        assert absorption[idx_plus]  > 0.1

    def test_all_geometries_run(self):
        """All geometries must run without error and return correct shape."""
        wave, flux = make_spectrum()
        configs = [
            dict(geometry='isotropic'),
            dict(geometry='single_angle', theta=45.0),
            dict(geometry='gaussian_B', B_sigma=5e5),
            dict(geometry='dipole', inclination=30.0, n_theta=20, n_phi=20),
        ]
        for kw in configs:
            result = convolve_magnetic(wave, flux, B=1e7, **kw)
            assert result.shape == flux.shape, f"Shape mismatch for {kw}"

    def test_dipole_inclination_0_vs_90(self):
        """Different inclinations must produce different spectra."""
        wave, flux = make_spectrum()
        r0  = convolve_magnetic(wave, flux, B=5e7, geometry='dipole',
                                inclination=0.0,  n_theta=30, n_phi=30)
        r90 = convolve_magnetic(wave, flux, B=5e7, geometry='dipole',
                                inclination=90.0, n_theta=30, n_phi=30)
        assert not np.allclose(r0, r90, rtol=1e-3)


# ---------------------------------------------------------------------------
# MagneticConvolver class
# ---------------------------------------------------------------------------

class TestMagneticConvolver:
    def test_repr(self):
        conv = MagneticConvolver(B=1e7, geometry='isotropic',
                                  reference_wavelength=6563.0)
        assert "1e+07" in repr(conv) or "1.00e+07" in repr(conv) or "1e7" in repr(conv).replace(" ", "") or "1e+07" in repr(conv)

    def test_convolve_matches_functional(self):
        """MagneticConvolver.convolve must match convolve_magnetic."""
        wave, flux = make_spectrum()
        ref = 6563.0
        conv = MagneticConvolver(B=1e7, geometry='isotropic',
                                  reference_wavelength=ref)
        result_class = conv.convolve(wave, flux)
        result_func  = convolve_magnetic(wave, flux, B=1e7,
                                          geometry='isotropic',
                                          reference_wavelength=ref)
        np.testing.assert_allclose(result_class, result_func, rtol=1e-12)

    def test_cached_kernel_reuse(self):
        """Calling convolve twice on the same convolver must give same result."""
        wave, flux = make_spectrum()
        conv = MagneticConvolver(B=1e7, geometry='isotropic',
                                  reference_wavelength=6563.0)
        r1 = conv.convolve(wave, flux)
        r2 = conv.convolve(wave, flux)
        np.testing.assert_array_equal(r1, r2)

    def test_dipole_convolver(self):
        wave, flux = make_spectrum()
        conv = MagneticConvolver(B=2e7, geometry='dipole',
                                  reference_wavelength=6563.0,
                                  inclination=45.0,
                                  n_theta=20, n_phi=20)
        result = conv.convolve(wave, flux)
        assert result.shape == flux.shape

    def test_single_angle_convolver_theta_required(self):
        with pytest.raises(ValueError, match="theta"):
            MagneticConvolver(B=1e7, geometry='single_angle',
                               reference_wavelength=6563.0)

    def test_gaussian_convolver_B_sigma_required(self):
        with pytest.raises(ValueError, match="B_sigma"):
            MagneticConvolver(B=1e7, geometry='gaussian_B',
                               reference_wavelength=6563.0)


# ---------------------------------------------------------------------------
# convolution module
# ---------------------------------------------------------------------------

class TestApplyZeemanKernel:
    from magwdspec.convolution import apply_zeeman_kernel

    def test_single_unshifted_component(self):
        """Single component with zero shift must return the input unchanged."""
        from magwdspec.convolution import apply_zeeman_kernel
        wave = np.linspace(6400.0, 6700.0, 500)
        flux = np.random.default_rng(0).uniform(0.5, 1.0, 500)
        result = apply_zeeman_kernel(wave, flux,
                                      shifts=np.array([0.0]),
                                      weights=np.array([1.0]))
        np.testing.assert_allclose(result, flux, rtol=1e-10)

    def test_weights_renormalised(self):
        """Kernel must work even if weights do not pre-sum to 1."""
        from magwdspec.convolution import apply_zeeman_kernel
        wave = np.linspace(6400.0, 6700.0, 500)
        flux = np.ones(500)
        result = apply_zeeman_kernel(wave, flux,
                                      shifts=np.array([0.0]),
                                      weights=np.array([5.0]))
        np.testing.assert_allclose(result, flux, rtol=1e-10)

    def test_all_zero_weights_raises(self):
        from magwdspec.convolution import apply_zeeman_kernel
        wave = np.linspace(6400.0, 6700.0, 500)
        flux = np.ones(500)
        with pytest.raises(ValueError):
            apply_zeeman_kernel(wave, flux,
                                 shifts=np.array([1.0]),
                                 weights=np.array([0.0]))
