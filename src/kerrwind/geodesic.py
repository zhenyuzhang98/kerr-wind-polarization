"""Equatorial Kerr frames and polarization transport for first disk returns.

Units are G = M = c = 1. A future-directed photon momentum is integrated
backwards in Mino time. The Killing energy can be negative on disk-to-disk
paths. The local polarization basis uses the Walker-Penrose constant in
the conventions of Gelles et al. (2021), arXiv:2105.09440. Both faces use
the same screen convention as the direct image in :mod:`kerrwind.rays`.
"""

import math
import numpy as np
from numba import njit

from .rays import _peak_flux, isco_radius, nt_flux_profile, step


@njit(inline="always")
def frame(r, a):
    """Metric and velocity factors of a circular equatorial orbit."""
    dr = math.sqrt(r * r - 2 * r + a * a)
    om = 1 / (r * math.sqrt(r) + a)
    ut = (1.0 + a * r**-1.5) / math.sqrt(1.0 - 3.0 / r + 2.0 * a * r**-1.5)
    gpp = r * r + a * a + 2 * a * a / r
    ell = (gpp * om - 2 * a / r) * ut
    return dr, om, ut, ell, math.sqrt(gpp + ell * ell)


@njit(inline="always")
def dot(x, y):
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]


@njit(inline="always")
def norm(x):
    length = math.sqrt(max(1.0e-40, dot(x, x)))
    return x[0] / length, x[1] / length, x[2] / length


@njit(inline="always")
def perp(x, n):
    y = dot(x, n)
    return norm((x[0] - y * n[0], x[1] - y * n[1], x[2] - y * n[2]))


@njit
def wp(r, a, e, lz, v, w):
    # Local orthonormal triad (r, phi, north). The two WP rows act on
    # transverse vectors. Remove components parallel to n before transposing.
    dr, om, ut, ell, B = frame(r, a)
    ec = ut * (e - om * lz)
    nr = v * r / dr / ec
    nf = (lz / ec - ell) / B
    nz = -w / r / ec
    n = norm((nr, nf, nz))
    kt = ((r * r + a * a) * e - a * lz) / (dr * dr)  # p^t - a p^phi
    kp = lz - a * e  # (r^2+a^2) p^phi-a p^t
    ft = ell * ut / B
    fp = (1 + om * ell * ut) / B
    m = perp((kt * dr, r * v * (a * fp - ft), 0.0), n)
    k = perp((0.0, w / r * ((r * r + a * a) * fp - a * ft), kp), n)
    return ec, n, m, k, nr * nr + nf * nf + nz * nz


@njit(inline="always")
def emit(n, m, k):
    # Source electric vector parallel to the disk and normal to n.
    den = math.sqrt(max(1.0e-40, n[0] * n[0] + n[1] * n[1]))
    return (m[0] * n[1] - m[1] * n[0]) / den, (k[0] * n[1] - k[1] * n[0]) / den


@njit
def crossing(a, rin, x, v, y, w, e, lz, Q, ds, nstep):
    """Find a disk hit (1), capture (-1), escape (0) or step limit (-2)."""
    c = a * a * e * e - Q - lz * lz
    t = Q + (lz - a * e) ** 2
    hor = 1.0 / (1.0 + math.sqrt(1.0 - a * a))
    for i in range(nstep):
        x1, v1 = step(x, v, ds, c, 3 * t, -2 * a * a * Q)
        y1, w1 = step(y, w, ds, c, 0.0, -2 * a * a * e * e)
        if y1 * y < 0.0:
            h = ds * y / (y - y1)
            for _ in range(3):
                yt, wt = step(y, w, h, c, 0.0, -2 * a * a * e * e)
                h -= yt / wt
            xt, vt = step(x, v, h, c, 3 * t, -2 * a * a * Q)
            _, wt = step(y, w, h, c, 0.0, -2 * a * a * e * e)
            if 1.0 / 60.0 <= xt <= 1.0 / rin:
                return 1.0 / xt, vt, wt, 1
        if x1 >= hor:
            return 0.0, 0.0, 0.0, -1
        if x1 <= 0.0:
            return 0.0, 0.0, 0.0, 0
        x, v, y, w = x1, v1, y1, w1
    return 0.0, 0.0, 0.0, -2


@njit
def back(a, rin, r, mu, phi, dt):
    """Trace an incoming direction at the disk to its first emitting annulus.

    The local photon energy at the receiver is normalized to unity.
    """
    dr, om, ut, ell, B = frame(r, a)
    nr = math.sqrt(1.0 - mu * mu) * math.cos(phi)
    nf = math.sqrt(1.0 - mu * mu) * math.sin(phi)
    lz = ell + B * nf
    e = 1.0 / ut + om * lz
    v = nr * dr / r
    w = r * mu
    Q = w * w
    ds = dt / max(1.0, math.sqrt(lz * lz + Q), abs(e) * 2)
    re, ve, we, kind = crossing(a, rin, 1.0 / r, v, 0.0, w, e, lz, Q, ds, int(32 / dt))
    null = (0.0, 0.0, 0.0)
    if kind != 1:
        return kind, e, 0.0, 0.0, 0.0, null, null, 0.0
    ee, ne, me, ke, err = wp(re, a, e, lz, ve, we)
    ec, n, m, k, err0 = wp(r, a, e, lz, v, w)
    b1, b2 = emit(ne, me, ke)
    f = norm((b1 * m[0] + b2 * k[0], b1 * m[1] + b2 * k[1], b1 * m[2] + b2 * k[2]))
    return (
        kind,
        e,
        re,
        1.0 / ee,
        abs(ne[2]),
        n,
        f,
        max(
            abs(err - 1.0),
            abs(err0 - 1.0),
            abs(dot(n, f)),
            abs(dot(me, ke)),
            abs(ec - 1.0),
        ),
    )


@njit
def observe(a, rin, b, s, sx, sy, r0, dt):
    """Trace a pixel to the disk and return its two sky analyzers.

    On the lower face reflect north to the outward disk normal.
    """
    lz = -sx * s
    Q = sy * sy + (sx * sx - a * a) * b * b
    null = (0.0, 0.0, 0.0)
    if Q <= 0:
        return 0.0, 0.0, null, null, null, 0.0
    c = a * a - Q - lz * lz
    t = Q + (lz - a) ** 2
    x = 1.0 / r0
    v = math.sqrt(1.0 + x * x * (c + x * (2 * t - a * a * Q * x)))
    ds = dt / max(2.0, math.sqrt(sx * sx + sy * sy))
    r, vr, wr, kind = crossing(a, rin, x, v, b, s * sy, 1.0, lz, Q, ds, int(32.0 / dt))
    if kind != 1:
        return 0.0, 0.0, null, null, null, 0.0
    ee, n, m, k, err = wp(r, a, 1.0, lz, vr, wr)
    az = sx + a * s
    z = 1.0 if n[2] >= 0 else -1.0
    U = norm((sy * m[0] - az * k[0], sy * m[1] - az * k[1], z * (sy * m[2] - az * k[2])))
    V = norm((-az * m[0] - sy * k[0], -az * m[1] - sy * k[1], -z * (az * m[2] + sy * k[2])))
    return (
        r,
        1.0 / ee,
        (n[0], n[1], abs(n[2])),
        U,
        V,
        max(abs(err - 1.0), abs(dot(U, V))),
    )


@njit(inline="always")
def tensor(x, y):
    # Contraction x^T X y. Stored real symmetric moments are
    # (a,b,xz,yz,d,xy), a=(xx+yy)/2, b=zz, d=(xx-yy)/2.
    return (
        x[0] * y[0] + x[1] * y[1],
        x[2] * y[2],
        x[0] * y[2] + x[2] * y[0],
        x[1] * y[2] + x[2] * y[1],
        x[0] * y[0] - x[1] * y[1],
        x[0] * y[1] + x[1] * y[0],
    )


@njit(inline="always")
def coh(n, f, p):
    """Six components of the unit-trace incident coherency matrix."""
    return (
        (1.0 - p) * 0.25 * (1.0 + n[2] * n[2]) + p * 0.5 * (1.0 - f[2] * f[2]),
        (1.0 - p) * 0.5 * (1.0 - n[2] * n[2]) + p * f[2] * f[2],
        -(1.0 - p) * 0.5 * n[0] * n[2] + p * f[0] * f[2],
        -(1.0 - p) * 0.5 * n[1] * n[2] + p * f[1] * f[2],
        -(1.0 - p) * 0.25 * (n[0] * n[0] - n[1] * n[1]) + p * 0.5 * (f[0] * f[0] - f[1] * f[1]),
        -(1.0 - p) * 0.5 * n[0] * n[1] + p * f[0] * f[1],
    )


def disk_profile(a, n=16001):
    """ISCO radius and relative temperature on a squared radial grid."""
    rin = isco_radius(a)
    r = rin + (60.0 - rin) * np.linspace(0, 1, n) ** 2
    return rin, (nt_flux_profile(r, a) / _peak_flux(a)) ** 0.25
