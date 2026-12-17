"""Polarized Compton scattering and reverse evaluation of photon energies.

Energies and electron temperatures kT are in keV. Stokes spectra carry
photon number per keV. A negative kT selects elastic Thomson scattering.
At zero kT electrons are at rest and recoil is still included.

The linear polarization matrix follows Krawczynski (2012), equations
14-16, https://arxiv.org/abs/1109.2186. The lab-frame weights include the
photon-number Jacobian when tracing energies back along a sampled path.
"""

import math

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.special import roots_genlaguerre

from .transport import R, attenuation, integ, pars, profile

__all__ = [
    "MAX",
    "R",
    "attenuation",
    "basis",
    "continuation",
    "dot",
    "electron",
    "integ",
    "inverse",
    "lift",
    "matrix",
    "me",
    "move",
    "pars",
    "profile",
    "record",
    "sigma",
    "thermal",
    "transition",
    "val",
]

me = 511.0  # Electron rest energy in keV.
MAX = 120  # Maximum number of recorded collisions per path.


def thermal(te):
    """Return the Maxwell-Juttner proposal normalization and opacity table.

    The opacity is the thermally averaged Klein-Nishina cross section in
    Thomson units, including relative electron flux. The energy grid spans
    0 through 128 keV with a 0.04 keV step.
    """
    # MJ in electron kinetic energy; use Gamma(3/2) as the proposal density.
    x, w = roots_genlaguerre(16, 0.5)
    t = max(te, 0.0) / me
    y = x * t
    w = w / w.sum() * (1 + y) * np.sqrt(1 + y / 2)
    norm = w.sum()
    gamma = 1.0 + y
    mu, wm = np.polynomial.legendre.leggauss(16)
    D = gamma[:, None] - np.sqrt(y * (2 + y))[:, None] * mu
    wf = w[:, None] / norm * (wm / 2.0) * D / gamma[:, None]
    # Total electron-frame KN cross section from integrated angular kernel.
    xs = np.arange(3201) * 0.04
    if te < 0:
        return norm, np.ones_like(xs)
    ax = np.arange(9001) * 0.04
    r = 1.0 / (1 + ax[:, None] / me * (1 - mu))
    sig = 0.375 * ((r * r * (r + 1 / r - 1 + mu * mu)) @ wm)
    if not np.isfinite(D.max()) or D.max() * xs.max() >= ax[-1]:
        raise ValueError("electron temperature exceeds the opacity integration grid")
    return norm, CubicSpline(ax, sig)((xs[:, None] * D.ravel())) @ wf.ravel()


@njit(inline="always")
def sigma(E, s):
    """Interpolate the opacity table from thermal for 0 <= E < 128 keV."""
    p = E * 25.0
    j = int(p)
    return s[j] + (p - j) * (s[j + 1] - s[j])


@njit(inline="always")
def dot(a, b):
    """Scalar product of two Cartesian triples."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(inline="always")
def basis(u, phi):
    """Return the ray direction and the transverse axes for polar cosine u.

    phi is the azimuth in radians. The first transverse axis is the
    projected disk axis and the second is minus the azimuthal unit vector.
    """
    s = math.sqrt(1.0 - u * u)
    c, p = math.cos(phi), math.sin(phi)
    return (s * c, s * p, u), (-u * c, -u * p, s), (p, -c, 0.0)


@njit(inline="always")
def lift(f, n, p, g, D):
    """Transform a transverse basis vector to the electron rest frame.

    p is the electron momentum in units of m_e c, g its Lorentz factor,
    and D = g - dot(n, p) the Doppler factor for photon direction n.
    """
    a = dot(f, p) / D
    b = a / (g + 1.0)
    return (
        f[0] + a * n[0] - b * p[0],
        f[1] + a * n[1] - b * p[1],
        f[2] + a * n[2] - b * p[2],
    )


@njit(inline="always")
def electron(temp, norm):
    """Draw dimensionless electron momentum, Lorentz factor and proposal weight.

    Pass the normalization returned by thermal at the same temperature.
    """
    v1, v2, v3 = np.random.randn(), np.random.randn(), np.random.randn()
    t = max(0.0, temp) / me
    y = 0.5 * t * (v1 * v1 + v2 * v2 + v3 * v3)
    gamma = 1.0 + y
    k = math.sqrt(t * (1.0 + y / 2))
    return (v1 * k, v2 * k, v3 * k), gamma, gamma * math.sqrt(1.0 + y / 2.0) / norm


@njit(inline="always")
def matrix(a, b, c, d):
    """Return twice the linear Stokes map of a real 2 by 2 Jones matrix.

    The nine entries are in row-major order, with Stokes order I, Q, U.
    """
    # Twice the real Jones coherency map in the projected-axis basis.
    return (
        a * a + b * b + c * c + d * d,
        a * a - b * b + c * c - d * d,
        2.0 * (a * b + c * d),
        a * a + b * b - c * c - d * d,
        a * a - b * b - c * c + d * d,
        2.0 * (a * b - c * d),
        2.0 * (a * c + b * d),
        2.0 * (a * c - b * d),
        2.0 * (a * d + b * c),
    )


@njit(inline="always")
def transition(inc, out, p, g, wm, te):
    """Return the projected matrix, inverse energy coefficients and weight.

    inc and out are ray frames from basis. p, g and wm come from electron.
    The scalar angular sampling factor is applied separately in record.
    """
    n, x, y = inc
    m, h, k = out
    di = g - dot(n, p)
    do = g - dot(m, p)
    xi, yi = lift(x, n, p, g, di), lift(y, n, p, g, di)
    xo, yo = lift(h, m, p, g, do), lift(k, m, p, g, do)
    M = matrix(dot(xo, xi), dot(xo, yi), dot(yo, xi), dot(yo, yi))
    # E_in = E_out * a / (1-b*E_out). The remaining prefactor contains
    # relative electron flux, dOmega'/dOmega, dEin/dEout and the Fano r^2.
    a = do / di
    b = (1.0 - dot(n, m)) / (me * di) if te >= 0.0 else 0.0
    mult = 0.75 * wm / (g * do)
    return M, a, b, mult


@njit(inline="always")
def continuation(inc, q, u):
    """Draw the next ray frame using incident fractional Stokes q and u.

    Return the frame, updated proposal polarization q and u, and proposal
    density relative to uniform solid angle. The actual Mueller weights are
    evaluated separately by inverse.
    """
    n, e, f = inc
    while True:
        nxt = basis(2.0 * np.random.random() - 1.0, 2.0 * math.pi * np.random.random())
        m, h, k = nxt
        M = matrix(dot(h, e), dot(h, f), dot(k, e), dot(k, f))
        ii = M[0] + M[1] * q + M[2] * u
        # 12 percent isotropic contribution bounds the importance ratio.
        density = 0.12 + 0.88 * 0.75 * ii
        if 1.5 * np.random.random() < density:
            z = max(1.0e-25, ii)
            return (
                nxt,
                (M[3] + M[4] * q + M[5] * u) / z,
                (M[6] + M[7] * q + M[8] * u) / z,
                density,
            )


@njit(inline="always")
def record(row, inc, out, p, g, wm, te, tau, angular):
    """Write a collision to one 13-element history row in place.

    Entries 0-8 hold the matrix. Entries 9-12 hold the inverse energy
    coefficients, scalar weight, and incident segment Thomson depth tau.
    Use angular = 0.5 for a hemispheric observer contribution or the
    reciprocal of the proposal density for an intermediate scatter.
    """
    M, a, b, w = transition(inc, out, p, g, wm, te)
    for j in range(9):
        row[j] = M[j]
    row[9] = a
    row[10] = b
    row[11] = w * angular
    row[12] = tau


@njit
def inverse(hist, last, E, esc, xs, limit):
    """Trace observed E backward through rows last to 0 of a path history.

    esc is the Thomson depth to the observer and xs the opacity table.
    Use 0 <= E < limit <= 128 keV. Return incident energy and the II, IQ,
    QI, QQ, UU weights, with the output component first. An invalid recoil
    denominator or an incident energy at or above limit gives energy -1
    and zero weights.
    """
    # Row vectors of the identity at observer, multiplied on the right from
    # last event to first. I-only recoil correction is in electron rest frame.
    a, b, c, d, e, f, g, h, i = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0
    logw = -esc * sigma(E, xs)
    fac = 1.0
    for j in range(last, -1, -1):
        k = hist[j]
        r = 1.0 - k[10] * E
        if r <= 0.0:
            return -1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        E = E * k[9] / r
        if E >= limit:
            return -1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        logw += (1.0 - sigma(E, xs)) * k[12]
        fac *= k[11]
        z = k[0] + (1.0 - r) ** 2 / r
        a, b, c = (
            a * z + b * k[3] + c * k[6],
            a * k[1] + b * k[4] + c * k[7],
            a * k[2] + b * k[5] + c * k[8],
        )
        d, e, f = (
            d * z + e * k[3] + f * k[6],
            d * k[1] + e * k[4] + f * k[7],
            d * k[2] + e * k[5] + f * k[8],
        )
        g, h, i = (
            g * z + h * k[3] + i * k[6],
            g * k[1] + h * k[4] + i * k[7],
            g * k[2] + h * k[5] + i * k[8],
        )
    w = fac * math.exp(logw)
    return E, w * a, w * b, w * d, w * e, w * i


@njit(inline="always")
def val(arr, j, x):
    """Interpolate four uniform nodes at fractional index j + x.

    The caller must ensure that indices j - 1 through j + 2 are valid.
    """
    # Third-order Lagrange interpolation on equispaced E/T nodes.
    left = arr[j - 1]
    a = arr[j]
    b = arr[j + 1]
    r = arr[j + 2]
    return a + x * (
        (-2 * left - 3 * a + 6 * b - r) / 6.0
        + x * ((left - 2 * a + b) / 2.0 + x * (-left + 3 * a - 3 * b + r) / 6.0)
    )


@njit
def move(x, y, z, n, g, k, nod, w):
    """Sample the next collision along n by thinning the Thomson opacity.

    k = tau_eq / (1 - 1/R) must be positive. Return the new position and
    the actual Thomson depth traversed, excluding any empty cavity. Escape
    or interception by the equator returns the original position and -1.
    """
    dx, dy, dz = n
    b = x * dx + y * dy + z * dz
    r2 = x * x + y * y + z * z
    edge = -b + math.sqrt(max(0.0, b * b + R * R - r2))
    end = min(edge, -z / dz if dz < 0 else 1e30)
    t = 0.0
    while True:
        t -= math.log(1.0 - np.random.random()) / k
        if t >= end:
            return x, y, z, -1.0
        xx, yy, zz = x + t * dx, y + t * dy, z + t * dz
        rnew = xx * xx + yy * yy + zz * zz
        if rnew < 1.0:
            continue
        if np.random.random() < profile(zz / math.sqrt(rnew), g) / rnew:
            h = math.sqrt(max(0.0, r2 - b * b))
            if b < 0.0 and h < 1.0 and t > -b:
                c = math.sqrt(1.0 - h * h)
                tau = k * (
                    integ(0.0, -b - c, b, h, z, dz, g, nod, w)
                    + integ(-b + c, t, b, h, z, dz, g, nod, w)
                )
            else:
                tau = k * integ(0.0, t, b, h, z, dz, g, nod, w)
            return xx, yy, zz, tau
