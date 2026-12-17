"""Zero-torque Kerr thermal disk and local electron-scattering atmosphere.

Coordinates and units: Boyer-Lindquist radius in GM/c^2, G=M=c=1,
positive angular momentum disk, signed black-hole spin -1 < a < 1.
No returning radiation, absorption opacity, corona, or magnetic atmosphere.

References
* Bambi, ApJ 761, 174 (2012), arXiv:1210.5679v2, Eqs. (1)-(3), (17):
  the Page-Thorne flux integral and photon specific intensity transfer.
  https://arxiv.org/html/1210.5679v2
* Loktev et al., A&A 685, A84 (2024), Eq. (14): polarization fit.
  https://doi.org/10.1051/0004-6361/202347821
* Nitindala et al., A&A 694, A230 (2025), Eq. (8): linear limb law.
  https://doi.org/10.1051/0004-6361/202453188

The polarization fraction is nonnegative. Its direction (perpendicular to the
local ray-normal meridional plane) must be supplied by the transfer module.
"""

from functools import lru_cache
from numbers import Real

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar


def _check_spin(spin):
    if not isinstance(spin, Real) or isinstance(spin, bool) or not -1 < spin < 1:
        raise ValueError("spin must be a finite scalar in (-1, 1)")


def isco_radius(spin):
    """ISCO radius for the positive angular momentum equatorial orbit."""
    _check_spin(spin)
    z1 = 1 + np.cbrt(1 - spin**2) * (np.cbrt(1 + spin) + np.cbrt(1 - spin))
    z2 = np.sqrt(3 * spin**2 + z1**2)
    return float(3 + z2 - np.sign(spin) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2)))


def _circular_terms(r, spin):
    """Return Omega, dOmega/dr, E-Omega*L and dL/dr on stable orbits."""
    root = np.sqrt(r)
    d = r * root - 3 * root + 2 * spin
    denom = r**0.75 * np.sqrt(d)
    numerator_l = r**2 - 2 * spin * root + spin**2
    ell = numerator_l / denom
    ell_r = (2 * r - spin / root) / denom - ell * (0.75 / r + 0.75 * (root - 1 / root) / d)
    omega = 1 / (r * root + spin)
    omega_r = -1.5 * root * omega**2
    e_minus_omega_l = r**0.75 * np.sqrt(d) * omega
    return omega, omega_r, e_minus_omega_l, ell_r


@lru_cache(maxsize=8)
def _gauss_rule(order):
    return leggauss(order)


def nt_flux_profile(r, spin, quadrature_order=96):
    """Dimensionless Page-Thorne flux F = 4*pi*M^2*physical_flux/Mdot.

    F = -Omega_r/[r*(E-Omega L)^2] int_ISCO^r (E-Omega L)L_r dr.
    This uses the near-equatorial metric factor sqrt(-G)=r.
    The profile retains its physical scaling before peak normalization.
    F=0 at and inside ISCO. F approaches 3/(2*r^3) at large r.

    Gauss-Legendre quadrature is performed in log radius to resolve both
    the inner boundary and wide radial ranges. No ray-dependent sampling
    enters the profile. Quadrature order may be varied for convergence.
    """
    _check_spin(spin)
    r = np.asarray(r, dtype=float)
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("r must be finite and positive")
    if int(quadrature_order) != quadrature_order or quadrature_order < 8:
        raise ValueError("quadrature_order must be an integer >= 8")
    rin = isco_radius(spin)
    flat = r.ravel()
    result = np.zeros(flat.shape)
    indices = np.flatnonzero(flat > rin)
    nodes, weights = _gauss_rule(int(quadrature_order))
    for begin in range(0, len(indices), 4096):
        idx = indices[begin : begin + 4096]
        radius = flat[idx]
        width = np.log(radius / rin)
        sample = rin * np.exp(width[:, None] * (nodes + 1) / 2)
        _, _, el, ell_r = _circular_terms(sample, spin)
        integral = width / 2 * np.sum(weights * el * ell_r * sample, axis=1)
        _, omega_r, el_r, _ = _circular_terms(radius, spin)
        result[idx] = np.maximum(-omega_r * integral / (radius * el_r**2), 0)
    return result.reshape(r.shape)


@lru_cache(maxsize=32)
def _peak_flux(spin):
    rin = isco_radius(spin)
    opt = minimize_scalar(
        lambda logr: -float(nt_flux_profile(np.exp(logr), spin)),
        bounds=(np.log(rin * (1 + 1e-8)), np.log(10 * rin)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    if not opt.success or not np.isfinite(opt.fun) or opt.fun >= 0:
        raise RuntimeError("NT flux peak optimization failed")
    return -float(opt.fun)


def scattering_atmosphere(mu_em):
    """Return (positive polarization fraction, flux-normalized limb law).

    p=0.1171*(1-mu)/(1+3.582*mu) and
    limb=(1+2.06*mu)/(1+2*2.06/3), with 2*int_0^1 limb*mu dmu=1.
    There is no extra projected-mu factor when integrating image pixels.
    """
    mu = np.asarray(mu_em, dtype=float)
    if np.any(~np.isfinite(mu)) or np.any(mu < -1e-8) or np.any(mu > 1 + 1e-8):
        raise ValueError("mu_em must lie in [0, 1]")
    mu = np.clip(mu, 0, 1)
    return 0.1171 * (1 - mu) / (1 + 3.582 * mu), (1 + 2.06 * mu) / (1 + 2 * 2.06 / 3)
