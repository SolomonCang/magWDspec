"""Tests for magwdspec.zeeman — Zeeman physics."""

import numpy as np
import pytest

from magwdspec.zeeman import (
    linear_zeeman_splitting,
    component_weights,
    zeeman_components,
)
from magwdspec.constants import ZEEMAN_SPLIT_CONST


class TestLinearZeemanSplitting:
    """Tests for the linear Zeeman splitting formula."""

    def test_known_value_ha_1mg(self):
        """Hα at 1 MG should give ~20 Å splitting."""
        dλ = linear_zeeman_splitting(6563.0, 1e6)
        # 4.6686e-13 * 1e6 * 6563^2 ≈ 20.09 Å
        assert abs(dλ - 20.09) < 0.1, f"Got {dλ:.4f} Å"

    def test_scales_with_b(self):
        """Splitting must be proportional to B."""
        lam = 4861.0  # Hβ
        d1 = linear_zeeman_splitting(lam, 1e6)
        d2 = linear_zeeman_splitting(lam, 2e6)
        assert abs(d2 / d1 - 2.0) < 1e-10

    def test_scales_with_lambda_squared(self):
        """Splitting must be proportional to λ²."""
        B = 1e7
        d1 = linear_zeeman_splitting(5000.0, B)
        d2 = linear_zeeman_splitting(10000.0, B)
        assert abs(d2 / d1 - 4.0) < 1e-10

    def test_zero_field_gives_zero(self):
        assert linear_zeeman_splitting(6563.0, 0.0) == 0.0

    def test_array_input(self):
        """Accepts array wavelengths."""
        lams = np.array([4861.0, 6563.0])
        result = linear_zeeman_splitting(lams, 1e6)
        assert result.shape == (2,)
        assert result[0] < result[1]  # larger λ → larger splitting

    def test_constant_value(self):
        """ZEEMAN_SPLIT_CONST must be close to the known value 4.6686e-13."""
        assert abs(ZEEMAN_SPLIT_CONST - 4.6686e-13) / 4.6686e-13 < 1e-3


class TestComponentWeights:
    """Tests for component_weights."""

    def test_longitudinal_no_pi(self):
        """Longitudinal geometry (cos_theta=1): π weight should be 0."""
        w_sm, w_pi, w_sp = component_weights(1.0)
        assert w_pi == pytest.approx(0.0, abs=1e-12)

    def test_longitudinal_equal_sigma(self):
        """Longitudinal: σ− and σ+ should be equal with weight 0.5 each."""
        w_sm, w_pi, w_sp = component_weights(1.0)
        assert w_sm == pytest.approx(0.5, rel=1e-10)
        assert w_sp == pytest.approx(0.5, rel=1e-10)

    def test_transverse_ratios(self):
        """Transverse geometry (cos_theta=0): σ : π : σ = 1 : 2 : 1."""
        w_sm, w_pi, w_sp = component_weights(0.0)
        assert w_sm == pytest.approx(0.25, rel=1e-10)
        assert w_pi == pytest.approx(0.50, rel=1e-10)
        assert w_sp == pytest.approx(0.25, rel=1e-10)

    def test_sum_to_one(self):
        """Weights must sum to 1 for any angle."""
        for cos_t in np.linspace(-1, 1, 21):
            w = component_weights(cos_t)
            assert sum(w) == pytest.approx(1.0, rel=1e-10)

    def test_isotropic_average_equal(self):
        """Average over isotropic orientations → each component weight = 1/3."""
        cos_thetas = np.linspace(-1, 1, 1000)
        w_sm_all, w_pi_all, w_sp_all = zip(*[component_weights(c) for c in cos_thetas])
        assert np.mean(w_sm_all) == pytest.approx(1 / 3, rel=1e-2)
        assert np.mean(w_pi_all) == pytest.approx(1 / 3, rel=1e-2)
        assert np.mean(w_sp_all) == pytest.approx(1 / 3, rel=1e-2)


class TestZeemanComponents:
    """Tests for zeeman_components."""

    def test_shifts_symmetric(self):
        """σ+ and σ− shifts must be equal and opposite."""
        shifts, w = zeeman_components(6563.0, 1e7, cos_theta=0.5)
        assert shifts[0] == pytest.approx(-shifts[2], rel=1e-10)

    def test_pi_shift_zero(self):
        """π component must have zero shift (no linear Zeeman shift)."""
        shifts, w = zeeman_components(6563.0, 1e7, cos_theta=0.5)
        assert shifts[1] == 0.0

    def test_weights_normalised(self):
        """Weights must sum to 1."""
        _, w = zeeman_components(6563.0, 1e7, cos_theta=0.5)
        assert w.sum() == pytest.approx(1.0, rel=1e-10)

    def test_longitudinal(self):
        """Longitudinal view: π weight ≈ 0."""
        shifts, w = zeeman_components(4861.0, 5e6, cos_theta=1.0)
        assert w[1] == pytest.approx(0.0, abs=1e-12)
