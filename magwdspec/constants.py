"""Physical constants for magnetic white dwarf spectroscopy.

All values are in CGS-Gaussian units unless noted otherwise.
"""

# Larmor (cyclotron) frequency constant
# nu_L = LARMOR_CONST * B  [Hz],  B in Gauss
# nu_L = e / (4 * pi * m_e * c)
#      = 4.80326e-10 / (4*pi * 9.10938e-28 * 2.99792e10)
#      = 1.39962e6  Hz / G
LARMOR_CONST = 1.39962e6  # Hz / G

# Speed of light in Angstroms per second
C_LIGHT_AA_S = 2.99792458e18  # Å / s

# Linear Zeeman splitting constant
# Delta_lambda [Å] = ZEEMAN_SPLIT_CONST * B [G] * lambda [Å]^2
#
# Derivation:
#   The sigma-plus component frequency: nu+ = nu_0 + nu_L
#   Wavelength shift: Delta_lambda = (lambda^2 / c) * nu_L
#                                  = (lambda^2 / c) * LARMOR_CONST * B
#   With lambda in Å and c in Å/s:
#   ZEEMAN_SPLIT_CONST = LARMOR_CONST / C_LIGHT_AA_S
#                      = 1.39962e6 / 2.99792e18
#                      ≈ 4.6686e-13  [G^-1 Å^-1]
#
# Example: Hα (6563 Å), B = 1 MG = 1e6 G
#   Delta_lambda ≈ 4.6686e-13 * 1e6 * 6563^2 ≈ 20.1 Å
ZEEMAN_SPLIT_CONST = LARMOR_CONST / C_LIGHT_AA_S  # G^-1 Å^-1
