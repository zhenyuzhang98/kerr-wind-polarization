"""Kerr transfer from a thin opaque thermal disk to a distant wind.

Use geometrized units G=M=c=1. The emitting disk extends from the ISCO
to 60 gravitational radii. The camera uses asymptotic screen coordinates.
The positive Q axis lies along the projection of the disk spin axis.

For null geodesics see Gralla & Lupsasca (arXiv:1910.12881). For the
polarization conventions see Gelles et al. (arXiv:2105.09440), Eqs.
(9)-(14), (24), (29)-(33). The local atmosphere follows the fits cited
in kerrwind.disk.
"""

import math

import numpy as np
from numba import njit, prange

from .disk import _peak_flux, isco_radius, nt_flux_profile


@njit(inline="always")
def step(x, v, h, c, d, e):
    """Advance x'' = x(c + dx + ex^2) by one fourth-order Runge-Kutta step."""
    k1 = x * (c + x * (d + e * x))
    q = x + 0.5 * h * v
    k2 = q * (c + q * (d + e * q))
    q = x + 0.5 * h * (v + 0.5 * h * k1)
    k3 = q * (c + q * (d + e * q))
    q = x + h * (v + 0.5 * h * k2)
    k4 = q * (c + q * (d + e * q))
    return x + h * (v + h * (k1 + k2 + k3) / 6.0), v + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


@njit
def stokes(a, r, s, sx, sy, lam, v, w, g, mu):
    """Return fractional Q and U via the Walker-Penrose constant."""
    delta = r * r - 2 * r + a * a
    gpp = r * r + a * a + 2 * a * a / r
    om = 1 / (r**1.5 + a)
    ut = 1 / (g * (1 - om * lam))
    ell = (-2 * a / r + gpp * om) * ut
    b = math.sqrt(gpp + ell * ell)
    pt = (-a * (a - lam) + (r * r + a * a) * (r * r + a * a - a * lam) / delta) / (r * r)
    pp = (-(a - lam) + a * (r * r + a * a - a * lam) / delta) / (r * r)
    # v and w denote past-directed derivatives of 1/r and cos(theta).
    pr = v
    ptheta = w / (r * r)
    pr_loc = r / math.sqrt(delta) * pr
    pp_loc = (lam - ell / g) / b
    # Keep the polarization vector unnormalized, as only its direction enters.
    ft = -pr_loc * ell * ut / b
    fr = pp_loc * math.sqrt(delta) / r
    fp = -pr_loc * (1 + ell * om * ut) / b
    k1 = r * ((pt * fr - pr * ft) + a * (pr * fp - pp * fr))
    k2 = r * ptheta * ((r * r + a * a) * fp - a * ft)
    x = sx + a * s
    fx = sy * k2 + x * k1
    fy = sy * k1 - x * k2
    norm = fx * fx + fy * fy
    if norm < 1.0e-30:
        return 0.0, 0.0
    p = 0.1171 * max(0.0, 1.0 - mu) / (1.0 + 3.582 * mu)
    # Screen (alpha,beta) -> wind sky (beta,-alpha).
    return p * (fy * fy - fx * fx) / norm, -2 * p * fx * fy / norm


@njit
def ray(a, rin, b, s, sx, sy, r0, dt):
    """Trace a screen ray to its first physical disk intersection.

    The arguments b and s are the cosine and sine of the inclination.
    The output is (radius, redshift, emission cosine, Q/I, U/I, earlier
    crossings). A zero radius indicates a miss. Skip the empty inner hole.
    """
    lam = -sx * s
    eta = sy * sy + (sx * sx - a * a) * b * b
    if eta <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    c = a * a - eta - lam * lam
    t = eta + (lam - a) * (lam - a)
    x0 = 1.0 / r0
    x = x0
    v = math.sqrt(1.0 + x * x * (c + x * (2 * t - a * a * eta * x)))
    # Integrate x=1/r and y=cos(theta) backward in Mino time.
    y = b
    w = s * sy
    scale = max(2.0, math.sqrt(sx * sx + sy * sy))
    h = dt / scale
    horizon = 1.0 / ((1.0 + math.sqrt(1.0 - a * a)) * 1.0001)
    crosses = 0
    for _ in range(int(30.0 / dt)):
        x1, v1 = step(x, v, h, c, 3 * t, -2 * a * a * eta)
        y1, w1 = step(y, w, h, c, 0.0, -2 * a * a)
        if y1 * y < 0:
            # Refine the equator crossing within the completed step.
            z = h * y / (y - y1)
            for k in range(3):
                yt, wt = step(y, w, z, c, 0.0, -2.0 * a * a)
                z -= yt / wt
            _, wt = step(y, w, z, c, 0.0, -2.0 * a * a)
            xt, vt = step(x, v, z, c, 3 * t, -2 * a * a * eta)
            if 1.0 / 60.0 <= xt <= 1.0 / rin:
                r = 1.0 / xt
                g = math.sqrt(1.0 - 3.0 * xt + 2.0 * a * xt**1.5) / (1.0 + (a - lam) * xt**1.5)
                mu = math.sqrt(eta) * xt * g
                q, uu = stokes(a, r, s, sx, sy, lam, vt, wt, g, mu)
                return r, g, mu, q, uu, crosses
            crosses += 1
            if crosses >= 12:
                break
        if x1 >= horizon or x1 <= 0.99 * x0:
            break
        x = x1
        v = v1
        y = y1
        w = w1
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0


@njit(parallel=True)
def hist(a, rin, u, edges, nphi, r0, dt, th, ng):
    """Accumulate solid-angle-weighted I, Q and U by observed temperature.

    The temperature grid runs from zero to twice the peak local temperature.
    A ray contributes linearly to its two neighboring temperature nodes.
    """
    rows = np.zeros((len(u), 3, ng + 1))
    maxmu = np.zeros(len(u))
    for j in prange(len(u)):
        b = u[j]
        s = math.sqrt(1.0 - b * b)
        scale = 1.0 - b
        for k in range(nphi):
            t = (k + 0.5) * 2.0 * math.pi / nphi
            phi = t - scale * 0.5 * math.sin(2 * t)
            dA = (1.0 - scale * math.cos(2 * t)) * math.pi / nphi
            xx = math.cos(phi)
            yy = math.sin(phi)
            for ir in range(len(edges) - 1):
                lo = edges[ir] ** 2
                hi = edges[ir + 1] ** 2
                mid = math.sqrt(0.5 * (lo + hi))
                r, g, mu, q, uu, cross = ray(a, rin, b, s, mid * xx, mid * yy, r0, dt)
                if r == 0.0:
                    continue
                maxmu[j] = max(mu, maxmu[j])
                f = math.sqrt((r - rin) / (60.0 - rin)) * (len(th) - 1)
                m = min(int(f), len(th) - 2)
                ht = g * (th[m] + (f - m) * (th[m + 1] - th[m]))
                tt = ht * ng / 2.0
                if tt < 0 or tt >= ng:
                    continue
                index = int(tt)
                area = (hi - lo) * dA * (1.0 + 2.06 * mu) / (1.0 + 2.0 * 2.06 / 3.0)
                for i in range(3):
                    factor = 1.0 if i == 0 else (q if i == 1 else uu)
                    rows[j, i, index] += area * factor * (1.0 - (tt - index))
                    rows[j, i, index + 1] += area * factor * (tt - index)
    return rows, maxmu


def direct_source(spin=0.99, nu=100, *, nr=128, nphi=256, nt=8000, nz=4201):
    """Tabulate direct disk photon Stokes spectra for the wind.

    Parameters
    ----------
    spin : float
        Signed Kerr spin in (-1, 1), with positive disk angular momentum.
    nu : int
        Number of uniform midpoint samples in emission direction cosine.
    nr, nphi : int
        Numbers of radial and azimuthal image pixels.
    nt : int
        Number of intervals in the redshifted temperature histogram.
    nz : int
        Number of uniformly spaced spectral samples.

    Returns
    -------
    z, u, Y : ndarray
        z spans E/(kT_max) from 0.001 to 42. The first nu entries of u are
        the directional midpoints. A separate 75-degree sightline is appended
        and must be excluded from angular integrals. Y has shape
        (nu + 1, 3, nz) in I, Q, U order. Multiply by E**2 for the photon
        Stokes spectrum, up to a common normalization.

    Notes
    -----
    The camera is at r=1000. Decreasing the resolution is useful for quick
    tests. Check convergence before interpreting polarization differences.
    """
    for name, value, minimum in (
        ("nu", nu, 1),
        ("nr", nr, 4),
        ("nphi", nphi, 8),
        ("nt", nt, 4),
        ("nz", nz, 4),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")

    rin = isco_radius(spin)
    spin = float(spin)
    u = np.r_[(np.arange(nu) + 0.5) / nu, np.cos(np.deg2rad(75.0))]
    radii = rin + (60.0 - rin) * np.linspace(0.0, 1.0, 12001) ** 2
    temperature = (nt_flux_profile(radii, spin) / _peak_flux(spin)) ** 0.25
    edges = np.r_[0.0, np.geomspace(0.5, 68.0, nr)]
    rows, max_mu = hist(spin, rin, u, edges, nphi, 1000.0, 0.06, temperature, nt)
    if max_mu.max() > 1.0000001:
        raise RuntimeError("Unphysical emission cosine in disk image")
    if np.any(rows[:, 0, :].sum(axis=1) <= 0):
        raise RuntimeError("Empty disk image. Increase nr and nphi.")

    z = np.linspace(0.001, 42.0, nz)
    Y = np.empty((nu + 1, 3, nz))
    # The zero-temperature node emits no photons. Evaluate Planck factors
    # in blocks to limit memory on dense grids, including in the Wien tail.
    t = 2.0 * np.arange(1, nt + 1)[:, None] / nt
    block = max(1, 1_536_000 // nt)
    for start in range(0, nz, block):
        section = slice(start, start + block)
        x = z[None, section] / t
        occupation = np.exp(-x) / -np.expm1(-x)
        Y[:, :, section] = rows[:, :, 1:] @ occupation
    return z, u, Y
