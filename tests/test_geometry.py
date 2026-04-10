"""Tests for magwdspec.geometry — field geometry models."""

import numpy as np
import pytest

from magwdspec.geometry import (
    single_angle_distribution,
    isotropic_distribution,
    gaussian_B_distribution,
    dipole_distribution,
)


LAM = 6563.0   # Hα reference wavelength [Å]
B = 1e7        # 10 MG


class TestSingleAngle:
    def test_weights_sum_to_one(self):
        for deg in [0, 30, 60, 90]:
            cos_t = np.cos(np.radians(deg))
            _, w = single_angle_distribution(LAM, B, cos_t)
            assert w.sum() == pytest.approx(1.0, rel=1e-10)

    def test_three_components(self):
        shifts, w = single_angle_distribution(LAM, B, 0.5)
        assert len(shifts) == 3
        assert len(w) == 3

    def test_shifts_at_expected_positions(self):
        from magwdspec.zeeman import linear_zeeman_splitting
        dλ = linear_zeeman_splitting(LAM, B)
        shifts, _ = single_angle_distribution(LAM, B, 0.5)
        assert shifts[0] == pytest.approx(-dλ, rel=1e-10)
        assert shifts[1] == pytest.approx(0.0, abs=1e-12)
        assert shifts[2] == pytest.approx(dλ, rel=1e-10)

    def test_longitudinal_pi_zero(self):
        _, w = single_angle_distribution(LAM, B, cos_theta=1.0)
        assert w[1] == pytest.approx(0.0, abs=1e-12)


class TestIsotropic:
    def test_equal_weights(self):
        shifts, w = isotropic_distribution(LAM, B)
        assert w[0] == pytest.approx(1 / 3, rel=1e-10)
        assert w[1] == pytest.approx(1 / 3, rel=1e-10)
        assert w[2] == pytest.approx(1 / 3, rel=1e-10)

    def test_weights_sum_to_one(self):
        _, w = isotropic_distribution(LAM, B)
        assert w.sum() == pytest.approx(1.0, rel=1e-10)

    def test_zero_field_zero_shifts(self):
        shifts, _ = isotropic_distribution(LAM, 0.0)
        assert np.all(shifts == 0.0)


class TestGaussianB:
    def test_weights_sum_to_one(self):
        _, w = gaussian_B_distribution(LAM, B_mean=B, B_sigma=B * 0.1,
                                        n_samples=50)
        assert w.sum() == pytest.approx(1.0, rel=1e-8)

    def test_output_length(self):
        n = 30
        shifts, w = gaussian_B_distribution(LAM, B_mean=B, B_sigma=B * 0.1,
                                             n_samples=n)
        assert len(shifts) == 3 * n
        assert len(w) == 3 * n

    def test_zero_sigma_near_isotropic(self):
        """Tiny sigma should be close to isotropic result."""
        s_iso, w_iso = isotropic_distribution(LAM, B)
        s_g, w_g = gaussian_B_distribution(LAM, B_mean=B, B_sigma=1.0,
                                            n_samples=200)
        # Compare total weight near the sigma-plus peak
        dλ = s_iso[2]
        # Weight within dλ ± 5% should be ≈ 1/3
        mask = (s_g > dλ * 0.9) & (s_g < dλ * 1.1)
        assert w_g[mask].sum() == pytest.approx(1 / 3, abs=0.05)


class TestDipole:
    def test_weights_sum_to_one(self):
        for inc in [0.0, 45.0, 90.0]:
            _, w = dipole_distribution(LAM, B_pole=B,
                                       inclination_deg=inc,
                                       n_theta=20, n_phi=20)
            assert w.sum() == pytest.approx(1.0, rel=1e-8)

    def test_weights_nonnegative(self):
        _, w = dipole_distribution(LAM, B_pole=B, inclination_deg=30.0,
                                   n_theta=20, n_phi=20)
        assert np.all(w >= 0.0)

    def test_symmetric_inclination_zero(self):
        """At i=0 the star is symmetric: σ− and σ+ should carry equal weight."""
        shifts, w = dipole_distribution(LAM, B_pole=B, inclination_deg=0.0,
                                        n_theta=40, n_phi=40)
        # Group weights by sign of shift
        w_neg = w[shifts < -1e-6].sum()
        w_pos = w[shifts >  1e-6].sum()
        assert w_neg == pytest.approx(w_pos, rel=0.02)

    def test_shift_range_consistent_with_b_pole(self):
        """All shifts must lie within ±Δλ_Z(B_pole)."""
        from magwdspec.zeeman import linear_zeeman_splitting
        dλ_max = linear_zeeman_splitting(LAM, B)
        shifts, _ = dipole_distribution(LAM, B_pole=B, inclination_deg=0.0,
                                        n_theta=40, n_phi=40)
        assert np.all(np.abs(shifts) <= dλ_max * 1.001)
