"""Thermal radiation reflected once by a Kerr disk.

The calculation traces rays back from each illuminated surface element, solves
a conservative Rayleigh half-space, and then transports the reflected light
to each sky direction. One disk encounter includes multiple local elastic
scatterings. The direct image is calculated separately.

See Schnittman & Krolik (2009), arXiv:0902.3982, and Taverna et al. (2020),
arXiv:2002.11788, section 3.2 and Appendix A. The atmosphere polarization
and limb law follow Loktev et al. (2024), Eq. 14, and Nitindala et al.
(2025), Eq. 8, as in the direct image.
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline

from .geodesic import back, coh, disk_profile, observe, tensor
from .slab import response


class _Grid(NamedTuple):
    radii: int
    incidence: int
    azimuth: int
    emission: int
    disk_step: float
    log_temperature_step: float
    screen_radii: int
    screen_step: float
    log_energy_step: float
    stride: int
    energies: int


# The outer grid refines illumination and local transfer at fixed screen size.
_GRIDS = {
    "quick": _Grid(17, 16, 64, 13, 0.065, 0.035, 48, 0.075, 0.04, 3, 90),
    "main": _Grid(53, 56, 256, 31, 0.038, 0.016, 128, 0.06, 0.020, 4, 135),
    "outer": _Grid(85, 92, 416, 45, 0.027, 0.01, 128, 0.06, 0.0125, 5, 173),
}


@njit(parallel=True)
def _illuminate(a, rin, radii, th, mus, nphi, dt, stepT, nt):
    """Bin polarized illumination by the redshifted local temperature."""
    J = np.zeros((len(radii), len(mus), 6, nt))
    counts = np.zeros((len(radii), 5))
    for idx in prange(len(radii)):
        r = radii[idx]
        for k in range(len(mus)):
            for j in range(nphi):
                phi = 2.0 * math.pi * (j + 0.5) / nphi
                kind, _, re, g, mu, n, pol, error = back(a, rin, r, mus[k], phi, dt)
                counts[idx, kind + 2] += 1
                if kind != 1:
                    continue
                counts[idx, 4] = max(counts[idx, 4], error)
                loc = math.sqrt((re - rin) / (60.0 - rin)) * (len(th) - 1)
                ix = min(int(loc), len(th) - 2)
                h = g * (th[ix] + (loc - ix) * (th[ix + 1] - th[ix]))
                weight = (1.0 + 2.06 * mu) / (1.0 + 2.0 * 2.06 / 3.0) * (2.0 * math.pi / nphi)
                if h < math.exp(-9.0):
                    continue
                z = (math.log(h) + 9.0) / stepT
                i = int(z)
                if i >= nt - 1:
                    counts[idx, 0] += 1
                    continue
                p = 0.1171 * (1.0 - mu) / (1.0 + 3.582 * mu)
                C = coh(n, pol, p)
                for t in range(6):
                    y = weight * C[t]
                    J[idx, k, t, i] += y * (1.0 - (z - i))
                    J[idx, k, t, i + 1] += y * (z - i)
    return J, counts


def _surface(J, mu, w, outmu, logt, loce):
    """Return the six reflected tensor moments at each radius and energy."""
    # Rayleigh half-space operator already includes positive quadrature weights.
    B = response(mu, w, outmu, omega=1.0)
    x = np.exp(loce[None, :] - logt[:, None])
    tab = np.exp(-x + 2 * loce[None, :]) / (-np.expm1(-x))
    # X scaled by (E_local/Tmax)^2 for accurate interpolation in the Wien tail.
    X = np.empty((len(J), len(outmu), len(loce), 6))
    for i, sub in enumerate(J):
        H = (sub.reshape(-1, len(logt)) @ tab).reshape(len(mu), 6, len(loce)).transpose(1, 0, 2)
        X[i, :, :, 0] = B[:, :, 0] @ H[0] + B[:, :, 1] @ H[1]
        X[i, :, :, 1] = B[:, :, 2] @ H[0] + B[:, :, 3] @ H[1]
        for j in range(2, 6):
            X[i, :, :, j] = B[:, :, 4 if j < 4 else 5] @ H[j]
    return X


@njit(parallel=True)
def _rays(a, rin, r0, dt, u, edges, nphi):
    # Geodesic: precompute g, mu, log radius, screen weights and projected tensors.
    nr = len(edges) - 1
    obs = np.zeros((len(u), nphi * nr, 22))
    for j in prange(len(u)):
        b = u[j]
        s = math.sqrt(1.0 - b * b)
        scale = 1.0 - b
        k0 = 0
        for k in range(nphi):
            t = (k + 0.5) * 2.0 * math.pi / nphi
            phi = t - scale * 0.5 * math.sin(2 * t)
            dA = (1.0 - scale * math.cos(2 * t)) * math.pi / nphi
            xx = math.cos(phi)
            yy = math.sin(phi)
            for ir in range(nr):
                lo = edges[ir] ** 2
                hi = edges[ir + 1] ** 2
                mid = math.sqrt(0.5 * (lo + hi))
                r, g, n, U, V, _ = observe(a, rin, b, s, mid * xx, mid * yy, r0, dt)
                if not r:
                    continue
                AA = tensor(U, U)
                BB = tensor(V, V)
                AB = tensor(U, V)
                obs[j, k0, 0] = g
                obs[j, k0, 1] = math.sqrt(n[2])
                obs[j, k0, 2] = math.log(r / rin) / math.log(60.0 / rin)
                obs[j, k0, 3] = (hi - lo) * dA
                for m in range(6):
                    obs[j, k0, 4 + m] = AA[m] + BB[m]
                    obs[j, k0, 10 + m] = AA[m] - BB[m]
                    obs[j, k0, 16 + m] = 2.0 * AB[m]
                k0 += 1
    return obs


@njit(parallel=True, fastmath=True)
def _render(obs, X, nb, dz, step, offset):
    # Bilinear in log radius and sqrt(mu). Linear in scaled log energy.
    Y = np.zeros((len(obs), 3, nb))
    for j in prange(len(obs)):
        for idx in range(obs.shape[1]):
            v = obs[j, idx]
            g = v[0]
            if g == 0.0:
                break
            r = v[2] * (X.shape[0] - 1)
            m = v[1] * (X.shape[1] - 1)
            ir = min(int(r), X.shape[0] - 2)
            im = min(int(m), X.shape[1] - 2)
            q = offset - math.log(g) / dz
            iq = math.floor(q)
            if iq < 0:
                continue
            h = q - iq
            for s in range(2):
                for t in range(2):
                    wt = (1.0 - abs(r - ir - s)) * (1.0 - abs(m - im - t)) * v[3] * g * g
                    col = X[ir + s, im + t]
                    for k in range(nb):
                        z = iq + k * step
                        if z + 1 >= len(col):
                            break
                        i1 = q1 = u1 = 0.0
                        for m0 in range(6):
                            x = col[z, m0] * (1.0 - h) + col[z + 1, m0] * h
                            i1 += v[4 + m0] * x
                            q1 += v[10 + m0] * x
                            u1 += v[16 + m0] * x
                        Y[j, 0, k] += wt * i1
                        Y[j, 1, k] += wt * q1
                        Y[j, 2, k] += wt * u1
    return Y


def returned_source(z, u, spin=0.99, *, resolution="main"):
    """Return only the once-reflected contribution in the direct image basis.

    Parameters
    ----------
    z : array_like
        Photon energy divided by the peak disk color temperature, from
        0.001 to 42. A positive one-dimensional array is required.
    u : array_like
        Cosines of the observer inclinations in (0, 1]. The order is
        preserved, including any extra sight lines after the angular grid.
    spin : float
        Dimensionless Kerr spin in (-1, 1).
    resolution : {"quick", "main", "outer"}
        Use quick for a smoke test, main for the reference calculation or
        outer for a finer surface and illumination grid.

    Returns
    -------
    numpy.ndarray
        Stokes (I, Q, U) occupation weights of shape (len(u), 3, len(z)).
        Add these to the direct source before multiplying by photon energy
        squared. The output includes the intrinsic atmosphere polarization.
    """
    if resolution not in _GRIDS:
        raise ValueError("resolution must be 'quick', 'main', or 'outer'")
    cfg = _GRIDS[resolution]
    z = np.asarray(z, dtype=float)
    u = np.asarray(u, dtype=float)
    if z.ndim != 1 or not z.size or not np.all((z >= 0.001) & (z <= 42.0)):
        raise ValueError("z must be a nonempty 1-D array in [0.001, 42]")
    if u.ndim != 1 or not u.size or not np.all((u > 0) & (u <= 1)):
        raise ValueError("u must be a nonempty 1-D array in (0, 1]")
    if not np.isscalar(spin) or not -1.0 < spin < 1.0:
        raise ValueError("spin must be a scalar in (-1, 1)")
    spin = float(spin)
    rin, temperature = disk_profile(spin)
    radii = np.geomspace(rin, 60.0, cfg.radii)
    mu, weights = np.polynomial.legendre.leggauss(cfg.incidence)
    mu = (mu + 1.0) / 2.0
    weights /= 2.0
    outgoing = np.linspace(0.0, 1.0, cfg.emission) ** 2
    step_t = cfg.log_temperature_step
    log_t = np.arange(-9.0, 4.0, step_t)
    incident, counts = _illuminate(
        spin,
        rin,
        radii,
        temperature,
        mu,
        cfg.azimuth,
        cfg.disk_step,
        step_t,
        len(log_t),
    )
    if counts[:, 0].any() or not np.isfinite(incident).all():
        raise RuntimeError("illumination exceeded the geodesic or temperature grid")

    # Pad the local spectrum to allow for redshifts between disk and screen.
    # The reference mesh starts at exp(-6.8). Its low-energy extrapolation
    # extends only to the first source node at z = 0.001.
    offset = 100
    dz = cfg.log_energy_step
    logs = -6.8 + dz * cfg.stride * np.arange(cfg.energies)
    n_local = cfg.energies * cfg.stride + int(7.0 / dz) + offset
    local = -6.8 + dz * (np.arange(n_local) - offset)
    reflected = _surface(incident, mu, weights, outgoing, log_t, local)
    del incident

    # A full set of geodesics can be large. Process independent views in
    # small batches to keep the working memory bounded as len(u) increases.
    ns = cfg.screen_radii
    edges = np.r_[0.0, np.geomspace(0.5, 68.0, ns)]
    values = np.empty((len(u), 3, cfg.energies))
    for first in range(0, len(u), 8):
        block = slice(first, first + 8)
        screen = _rays(spin, rin, 1000.0, cfg.screen_step, u[block], edges, 2 * ns)
        if screen[..., 0].max() >= np.exp(offset * dz):
            raise RuntimeError("screen blueshift exceeds the local energy grid")
        values[block] = _render(screen, reflected, cfg.energies, dz, cfg.stride, offset)
        del screen

    if not np.isfinite(values).all() or np.any(values[:, 0] <= 0):
        raise RuntimeError("nonpositive or nonfinite reflected spectrum")
    # Interpolate log intensity and signed fractional Stokes separately.
    values[:, 1:] /= values[:, :1]
    values[:, 0] = np.log(values[:, 0])
    result = CubicSpline(logs, values, axis=-1)(np.log(z))
    result[:, 0] = np.exp(result[:, 0]) / z**2
    result[:, 1:] *= result[:, :1]
    if not np.isfinite(result).all() or np.any(np.hypot(result[:, 1], result[:, 2]) > result[:, 0]):
        raise RuntimeError("unphysical reflected Stokes spectrum")
    return result
