"""Geometry and elastic Thomson transport for an upper-hemisphere wind.

Lengths are in inner shell radii. The electron density scales as r**(-2)
between 1 and R, with an absorbing equatorial plane. The Monte Carlo kernel
contains scattered photons only. Add the attenuated direct beam separately.
Positive Stokes Q is along the projection of the disk axis on the sky.

The elastic estimator is independent of the polarized Compton path weights.
Both use the same wind profile and line-of-sight optical depth integral.
"""

import math

import numpy as np
from numba import njit, prange

R = 10.0
_COS_75 = np.cos(np.deg2rad(75.0))


def pars(W, t75):
    """Return (shape parameter, equatorial depth) for radial depth t75 at 75 deg.

    W is the Gaussian width in degrees. W = 0 selects the alternative
    exponential profile 10**(-2.4 * u), where u is the polar cosine.
    """
    g = 0.5 / np.sin(np.deg2rad(W)) ** 2 if W else -2.4 * np.log(10.0)
    return g, t75 / shape(_COS_75, g)


def shape(u, g):
    """Evaluate the angular density relative to the equator for scalar or array u."""
    return np.exp(-g * u * u if g > 0 else g * u)


@njit(inline="always")
def profile(u, g):
    """Scalar version of shape for use inside compiled path integrators."""
    return math.exp(-g * u * u if g > 0 else g * u)


@njit
def integ(lo, hi, b, h, z, cz, g, q, w):
    """Integrate profile(u, g) / r**2 along a ray segment outside the cavity.

    b is the starting position projected along the unit ray, h the impact
    parameter, z the starting height and cz the vertical direction cosine.
    Since r**2 = h**2 + (b + t)**2, integration in atan2(b + t, h) removes
    the inverse-square factor. q and w are Gauss-Legendre nodes and weights.
    """
    if hi <= lo:
        return 0.0
    if h < 1.0e-7:
        # nearly radial, boundaries are outside inner cavity
        return profile(abs(cz), g) * (1.0 / (lo + b) - 1.0 / (hi + b))
    a = (z - b * cz) / h
    t1 = math.atan2(lo + b, h)
    t2 = math.atan2(hi + b, h)
    m = 1 + int((t2 - t1) / 0.72)
    step = (t2 - t1) / (2 * m)
    val = 0.0
    for segment in range(m):
        mid = t1 + (2 * segment + 1) * step
        for j in range(len(q)):
            t = mid + q[j] * step
            val += w[j] * profile(a * math.cos(t) + cz * math.sin(t), g)
    return val * step / h


@njit
def attenuation(x, y, z, si, ci, g, k, q, w):
    """Return Thomson optical depth to escape along (si, 0, ci).

    k = tau_eq / (1 - 1/R). An inward ray may cross the empty cavity and
    re-enter the shell. This returns optical depth, not its exponential.
    """
    b = x * si + z * ci
    h = math.sqrt(y * y + (x * ci - z * si) ** 2)
    end = math.sqrt(max(0.0, R * R - h * h)) - b
    if b < 0.0 and h < 1.0:
        c = math.sqrt(1.0 - h * h)
        return k * (
            integ(0.0, -b - c, b, h, z, ci, g, q, w) + integ(-b + c, end, b, h, z, ci, g, q, w)
        )
    return k * integ(0.0, end, b, h, z, ci, g, q, w)


@njit
def batch(g, t0, si, ci, seed, n, q, w, nu):
    """Estimate a scattered Mueller kernel with n paths in nu launch bins.

    Pass arrays si, ci of sines and cosines of observer inclinations, the
    equatorial optical depth t0, and a positive multiple of nu for n.
    The return values are the kernel and the largest scattering order visited.
    A peak of 384 indicates the order cap was reached.

    K[observer, launch_bin] holds II, QI, IQ, QQ, UU, UI and the free-escape
    first-order II, QI. The first letter is the output Stokes component.
    The normalization includes the bin weights. Sum over launch bins after
    multiplying by the incident spectrum in each bin.
    """
    np.random.seed(seed)
    k = t0 / (1.0 - 1.0 / R)
    # II,QI,IQ,QQ,UU, diagnostic UI, and unattenuated 1st-order II,QI
    out = np.zeros((len(si), nu, 8))
    peak = 0
    for it in range(n):
        m = it % nu
        u = (m + 0.5) / nu
        line = t0 * profile(u, g)
        arg = -math.log(1.0 - np.random.random())
        if arg >= line:
            continue
        r = 1.0 / (1.0 - arg / line * (1.0 - 1.0 / R))
        p = 2 * math.pi * np.random.random()
        s = math.sqrt(1.0 - u * u)
        cp = math.cos(p)
        sp = math.sin(p)
        dx = s * cp
        dy = s * sp
        dz = u
        x, y, z = r * dx, r * dy, r * dz
        pol = 2 * math.pi * np.random.random()
        cc, ss = math.cos(pol), math.sin(pol)
        ex, ey, ez = -u * cp * cc + sp * ss, -u * sp * cc - cp * ss, s * cc
        # Uniform polarization sampling. Weight 1 + 2q cos(2pol) + 2u sin(2pol)
        # exactly reproduces a given input coherency matrix in expectation.
        wq, wu = 2.0 * (cc * cc - ss * ss), 4.0 * cc * ss
        for order in range(1, 385):
            peak = max(peak, order)
            for j in range(len(ci)):
                st, ct = si[j], ci[j]
                f = math.exp(-attenuation(x, y, z, st, ct, g, k, q, w))
                if order == 1:
                    # Project incident (e_theta reversed, -e_phi) onto the two sky axes.
                    a, b = u * cp * ct + s * st, -sp * ct
                    c, d = u * sp, cp
                    ii = 0.375 * (a * a + b * b + c * c + d * d)
                    qi = 0.375 * (a * a + b * b - c * c - d * d)
                    ui = 0.75 * (a * c + b * d)
                    iq = 0.375 * (a * a - b * b + c * c - d * d)
                    qq = 0.375 * (a * a - b * b - c * c + d * d)
                    uu = 0.75 * (a * d + b * c)
                    out[j, m, 6] += ii
                    out[j, m, 7] += qi
                else:
                    a = -ex * ct + ez * st
                    c = -ey
                    ii = 0.75 * (a * a + c * c)
                    qi = 0.75 * (a * a - c * c)
                    ui = 1.5 * a * c
                    iq, qq, uu = ii * wq, qi * wq, ui * wu
                out[j, m, 0] += f * ii
                out[j, m, 1] += f * qi
                out[j, m, 2] += f * iq
                out[j, m, 3] += f * qq
                out[j, m, 4] += f * uu
                out[j, m, 5] += f * ui
            if order == 384:
                break
            while True:
                dz = 2 * np.random.random() - 1
                p = 2 * math.pi * np.random.random()
                s = math.sqrt(1.0 - dz * dz)
                dx, dy = s * math.cos(p), s * math.sin(p)
                dot = ex * dx + ey * dy + ez * dz
                if np.random.random() < 1.0 - dot * dot:
                    break
            ex -= dot * dx
            ey -= dot * dy
            ez -= dot * dz
            norm = math.sqrt(ex * ex + ey * ey + ez * ez)
            ex /= norm
            ey /= norm
            ez /= norm
            b = x * dx + y * dy + z * dz
            edge = -b + math.sqrt(max(0.0, b * b + R * R - x * x - y * y - z * z))
            end = min(edge, -z / dz if dz < 0 else 1e30)
            t = 0.0
            collision = False
            while True:
                t -= math.log(1.0 - np.random.random()) / k
                if t >= end:
                    break
                xx, yy, zz = x + t * dx, y + t * dy, z + t * dz
                r2 = xx * xx + yy * yy + zz * zz
                if r2 < 1.0:
                    continue
                if np.random.random() < profile(zz / math.sqrt(r2), g) / r2:
                    x, y, z = xx, yy, zz
                    collision = True
                    break
            if not collision:
                break
    return out / n, peak


@njit(parallel=True)
def simulate(g, t0, si, ci, seed, n, q, w, nb, nu):
    """Run nb independent elastic batches using seeds seed through seed + nb - 1.

    Return the stacked kernels and one peak scattering order per batch.
    """
    table = np.zeros((nb, len(si), nu, 8))
    peaks = np.zeros(nb)
    for j in prange(nb):
        table[j], peaks[j] = batch(g, t0, si, ci, seed + j, n, q, w, nu)
    return table, peaks
