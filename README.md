# magWDspec

**magwdspec** — Magnetic White Dwarf Spectral Convolution Tool

Build a forward model of white dwarf spectral lines broadened by
ultra-high magnetic fields (megagauss scale, R = 10 – 100 000).

---

## Overview

When a white dwarf possesses a surface magnetic field of megagauss strength
(10⁶ – 10⁹ G), each spectral line is split into **Zeeman components**:

| Component | Δm | Wavelength shift | Intensity (transverse) |
|-----------|----|-----------------|------------------------|
| σ−        | −1 | −Δλ_Z           | (1 + cos²θ)/4          |
| π         |  0 | 0               | sin²θ/2                |
| σ+        | +1 | +Δλ_Z           | (1 + cos²θ)/4          |

The **linear Zeeman splitting** is:

```
Δλ_Z [Å] ≈ 4.6686 × 10⁻¹³ × B [G] × λ [Å]²
```

At B = 1 MG and Hα (6563 Å): **Δλ_Z ≈ 20 Å**.  
At B = 10 MG: **Δλ_Z ≈ 200 Å**.

`magwdspec` convolves a given spectrum with the disk-integrated Zeeman
kernel for several field geometries, producing the spectrum that would be
*observed* from a magnetic white dwarf.  The result can be used to fit
observed spectra and measure the surface field strength.

---

## Installation

```bash
pip install .
# or, for development:
pip install -e ".[dev]"
```

**Requirements**: Python ≥ 3.8, NumPy ≥ 1.20, SciPy ≥ 1.6.

---

## Quick Start

```python
import numpy as np
from magwdspec import convolve_magnetic

# Build a synthetic Hα spectrum
wave = np.linspace(6300, 6800, 10000)          # Å
flux = 1.0 - 0.8 * np.exp(-0.5 * ((wave - 6563.0) / 5.0) ** 2)

# Apply a 10 MG isotropic field
flux_obs = convolve_magnetic(wave, flux, B=1e7)

# Dipole field, polar strength 50 MG, 30° inclination
flux_obs = convolve_magnetic(wave, flux, B=5e7,
                              geometry='dipole', inclination=30.0)
```

Using the reusable class interface (pre-computes and caches the kernel):

```python
from magwdspec import MagneticConvolver

conv = MagneticConvolver(B=1e7, geometry='isotropic',
                          reference_wavelength=6563.0)
flux_obs = conv.convolve(wave, flux)
print(conv)
# MagneticConvolver(B=1e+07 G, geometry='isotropic', reference_wavelength=6563.0 Å)
```

---

## Field Geometry Models

| `geometry=`    | Description |
|----------------|-------------|
| `'isotropic'`  | Uniform B, averaged over all viewing angles. Each of σ−, π, σ+ carries weight **1/3**. Fast analytical model. |
| `'single_angle'`| Uniform B at a fixed angle `theta` [degrees] to the line of sight. |
| `'gaussian_B'` | Gaussian distribution of field strengths N(B, B_sigma²). Useful for disordered fields. |
| `'dipole'`     | Centred magnetic dipole. Surface-integrated on an n_theta × n_phi grid. `inclination` [degrees] sets the angle between the magnetic axis and the LOS. |

---

## API Reference

### `convolve_magnetic`

```python
convolve_magnetic(
    wavelengths, flux, B,
    geometry='isotropic',
    *,
    theta=None,           # degrees; required for geometry='single_angle'
    B_sigma=None,         # Gauss;   required for geometry='gaussian_B'
    inclination=0.0,      # degrees; for geometry='dipole'
    n_samples=200,        # for geometry='gaussian_B'
    n_theta=80,           # for geometry='dipole'
    n_phi=80,             # for geometry='dipole'
    reference_wavelength=None,  # Å; defaults to median(wavelengths)
    fill_value='edge',
)
```

Returns the magnetically broadened flux array (same shape as `flux`).

### `MagneticConvolver`

```python
MagneticConvolver(B, geometry='isotropic', reference_wavelength=6563.0, **kwargs)
conv.convolve(wavelengths, flux, fill_value='edge')
```

### Low-level helpers

```python
from magwdspec import linear_zeeman_splitting, zeeman_components

# Linear Zeeman splitting in Å
dλ = linear_zeeman_splitting(6563.0, 1e7)   # → ~201 Å at 10 MG

# Component positions and weights for a given angle
shifts, weights = zeeman_components(6563.0, 1e7, cos_theta=0.0)
# shifts  ≈ [-201, 0, +201]  Å
# weights ≈ [0.25, 0.50, 0.25]   (transverse)
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Physical Notes

- The **linear Zeeman splitting** (Δλ ∝ B λ²) dominates for B ≲ 100 MG.
- At higher fields, a **quadratic Zeeman shift** becomes important and
  individual components deviate from the simple ±Δλ_Z picture.  This
  regime requires tabulated transition energies (e.g. Ruder et al. 1994).
- The `reference_wavelength` sets the scale of the kernel; for spectra
  spanning many hundreds of Å, set it to the wavelength of interest.
- `fill_value='edge'` can introduce small flux artefacts when Zeeman
  shifts push components outside the spectral range; use a wider
  wavelength grid if precision is critical.

---

## References

- Ruder, H., Wunner, G., Herold, H., Geyer, F. (1994)  
  *Atoms in Strong Magnetic Fields*, Springer
- Wickramasinghe, D. T., Ferrario, L. (2000)  
  *PASP* 112, 873
- Schimeczek, C., Wunner, G. (2014)  
  *ApJS* 212, 26
