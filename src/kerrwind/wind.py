"""Monte Carlo transport from a distant unresolved disk through an electron wind."""

from dataclasses import dataclass
import math
import warnings

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline

from .compton import (
    MAX,
    R,
    attenuation,
    basis,
    continuation,
    electron,
    inverse,
    move,
    pars,
    profile,
    record,
    thermal,
    val,
)
from .transport import shape


@njit
def _batch(
    seed,
    n,
    g,
    t0,
    te,
    xs,
    norm,
    temperature,
    energies,
    nodes,
    weights,
    source,
    derivative,
    dz,
    z0,
    si,
    ci,
    frequencies,
):
    """Accumulate a single stratified batch of common histories for all views."""
    np.random.seed(seed)
    k = t0 / (1.0 - 1.0 / R)
    nu = source.shape[0] - 1  # the last entry is a separate 75 degree ray
    hist = np.zeros((MAX, 13))
    stokes = np.zeros((len(ci), nu, 3, len(energies)))
    echoes = np.zeros((len(ci), 2, len(energies), len(frequencies)), np.complex128)
    counters = np.zeros(5, np.int64)
    for it in range(n):
        m = it % nu
        mu = (m + 0.5) / nu
        line = t0 * profile(mu, g)
        tau = -math.log(1.0 - np.random.random())
        if tau >= line:
            continue
        # Analytic first collision in an r^-2 shell. Track positions in r_in.
        r = 1.0 / (1.0 - tau / line * (1.0 - 1.0 / R))
        inc = basis(mu, np.random.random() * 2.0 * math.pi)
        x, y, z = r * inc[0][0], r * inc[0][1], r * mu
        distance = r
        q, u = 0.0, 0.0
        for j in range(MAX):
            counters[0] += 1
            counters[1] = max(counters[1], j + 1)
            p, gamma, weight = electron(te, norm)
            for a in range(len(ci)):
                # Next-event estimator. The last collision is aimed at this observer.
                obs = basis(ci[a], 0.0)
                record(hist[j], inc, obs, p, gamma, weight, te, tau, 0.5)
                esc = attenuation(x, y, z, si[a], ci[a], g, k, nodes, weights)
                delay = distance - x * si[a] - z * ci[a]
                for channel in range(len(energies)):
                    es, ii, iq, qi, qq, uu = inverse(hist, j, energies[channel], esc, xs, 127.0)
                    if es < 0.0:
                        counters[2] += 1
                        continue
                    s = (es / temperature - z0) / dz
                    b = int(s)
                    if b < 1 or b + 2 >= source.shape[-1]:
                        counters[3] += 1
                        continue
                    # Axial symmetry lets us average mirror-related histories.
                    h = es * es
                    y0 = h * val(source[m, 0], b, s - b)
                    y1 = h * val(source[m, 1], b, s - b)
                    y2 = h * val(source[m, 2], b, s - b)
                    flux = ii * y0 + iq * y1
                    stokes[a, m, 0, channel] += flux
                    stokes[a, m, 1, channel] += qi * y0 + qq * y1
                    stokes[a, m, 2, channel] += uu * y2
                    if len(frequencies):
                        deriv = h * (
                            ii * val(derivative[m, 0], b, s - b)
                            + iq * val(derivative[m, 1], b, s - b)
                        )
                        for d in range(len(frequencies)):
                            phase = -2.0 * math.pi * frequencies[d] * delay
                            wave = complex(math.cos(phase), math.sin(phase))
                            echoes[a, 0, channel, d] += flux * wave
                            echoes[a, 1, channel, d] += deriv * wave
            # Replace the trial final event by the sampled continuation.
            nxt, q, u, proposal = continuation(inc, q, u)
            record(hist[j], inc, nxt, p, gamma, weight, te, tau, 1.0 / proposal)
            inc = nxt
            xx, yy, zz, tau = move(x, y, z, inc[0], g, k, nodes, weights)
            if tau < 0.0:
                break
            distance += math.sqrt((xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2)
            x, y, z = xx, yy, zz
            if j == MAX - 1:
                counters[4] += 1
    return stokes / n, echoes / n, counters


@njit(parallel=True)
def _run(
    batches,
    seed,
    n,
    geometry,
    t0,
    te,
    xs,
    norm,
    temperature,
    energies,
    nodes,
    weights,
    source,
    derivative,
    dz,
    z0,
    si,
    ci,
    frequencies,
):
    stokes = np.empty((batches, len(ci), source.shape[0] - 1, 3, len(energies)))
    echoes = np.empty((batches, len(ci), 2, len(energies), len(frequencies)), np.complex128)
    stats = np.empty((batches, 5), np.int64)
    for i in prange(batches):
        stokes[i], echoes[i], stats[i] = _batch(
            seed + i,
            n,
            geometry,
            t0,
            te,
            xs,
            norm,
            temperature,
            energies,
            nodes,
            weights,
            source,
            derivative,
            dz,
            z0,
            si,
            ci,
            frequencies,
        )
    return stokes, echoes, stats


@dataclass(frozen=True)
class WindResult:
    """Output in a common photon-number normalization.

    direct, scattered and total have axes (view, IQU, energy). The batch
    array has two extra axes, (batch, view, launch bin, IQU, energy).
    response holds the total complex intensity derivative with axes
    (view, driver, energy, frequency) for log normalization and log kT.
    The frequency unit is c/r_in. Each row of diagnostics contains total
    collisions, peak order, energy rejections, source-table misses and
    paths truncated at the collision limit, in that order.
    """

    energies: np.ndarray
    inclinations: np.ndarray
    frequencies: np.ndarray
    direct: np.ndarray
    batches: np.ndarray
    intercepted: np.ndarray
    response: np.ndarray
    diagnostics: np.ndarray

    def launch_stokes(self, groups=None):
        """Return scattered fluxes by launch direction, shaped (view, group, IQU, energy).

        Average over batches and optionally combine adjacent equal-width bins in
        the launch cosine. The requested number of groups must divide the native
        bin count. Each bin already includes its weight. Summing groups recovers
        the full scattered beam. Combine Stokes vectors before taking magnitudes.
        """
        bins = self.batches.shape[2]
        if groups is None:
            return self.batches.mean(axis=0)
        if (
            isinstance(groups, (bool, np.bool_))
            or not isinstance(groups, (int, np.integer))
            or groups <= 0
            or bins % int(groups)
        ):
            raise ValueError(f"groups must be a positive integer divisor of {bins}")
        groups = int(groups)
        flux = self.batches.mean(axis=0)
        shape = (flux.shape[0], groups, bins // groups, *flux.shape[2:])
        return flux.reshape(shape).sum(axis=2)

    @property
    def scattered(self):
        """Photon Stokes flux from all wind scattering orders."""
        return self.launch_stokes().sum(axis=1)

    @property
    def total(self):
        return self.direct + self.scattered

    @property
    def scattered_fraction(self):
        """Fraction of received intensity scattered in the wind."""
        s = self.scattered[:, 0]
        return s / (s + self.direct[:, 0])

    @property
    def polarization(self):
        """Linear polarization degree after summing Stokes vectors."""
        i, q, u = self.total.transpose(1, 0, 2)
        return np.hypot(q, u) / i

    def band_response(self, weights):
        """Return fractional complex responses with shape (view, driver, band, frequency).

        Supply nonnegative count weights with shape (band, energy) including
        integration widths and any desired response or foreground transmission.
        """
        w = np.asarray(weights, dtype=float)
        if self.frequencies.size == 0:
            raise ValueError("pass frequencies to simulate before using band_response")
        if (
            w.ndim != 2
            or w.shape[1] != self.energies.size
            or not np.isfinite(w).all()
            or w.shape[0] == 0
            or np.any(w < 0)
            or np.any(w.sum(axis=1) <= 0)
        ):
            raise ValueError("each band requires nonnegative weights with a positive sum")
        counts = self.total[:, 0, :] @ w.T
        return np.einsum("be,vdef->vdbf", w, self.response) / counts[:, None, :, None]

    def endpoint_errors(self):
        """Delete-one-batch errors on last minus first f_sc and P, by view.

        The same paths contribute at both energies. These are numerical
        sampling errors only. They do not include discretization or modeling errors.
        """
        if self.energies.size < 2:
            raise ValueError("two or more energies are required")
        s = self.batches.sum(axis=2)
        nb = len(s)
        leave = (s.sum(axis=0) - s) / (nb - 1)
        total = leave + self.direct[None, ...]
        frac = leave[:, :, 0] / total[:, :, 0]
        pol = np.hypot(total[:, :, 1], total[:, :, 2]) / total[:, :, 0]

        def error(a):
            return (a[..., -1] - a[..., 0]).std(axis=0) * np.sqrt(nb - 1)

        return error(frac), error(pol)


def _vector(x, name, allow_empty=False):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or (not allow_empty and not x.size):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return np.ascontiguousarray(x)


def _views(u, spectra, cosines):
    interp = CubicSpline(u[:-1], spectra[:-1], axis=0, extrapolate=False)
    views = []
    for c in cosines:
        if abs(c - u[-1]) < 1.0e-10:
            views.append(spectra[-1])
        elif u[0] <= c <= u[-2]:
            views.append(interp(c))
        else:
            raise ValueError("view outside angular midpoints; increase nu or change inclination")
    return np.array(views)


def simulate(
    source,
    energies,
    inclinations,
    *,
    temperature=1.0,
    electron_temperature=1.0,
    width=30.0,
    tau75=0.5,
    paths_per_batch=10000,
    batches=4,
    seed=42,
    frequencies=(),
    depth_order=12,
):
    """Propagate an axisymmetric photon Stokes field through a distant wind.

    source is the (z, u, Y) tuple from direct_source. To include a single
    disk return add returned_source(z, u, spin) to Y before calling.
    energies, the peak color temperature and the electron temperature are
    in keV. Set electron_temperature=None for elastic Thomson scattering.
    Zero temperature retains recoil. Width and inclinations are degrees
    measured as specified in README.md. Width zero selects the exponential
    profile. tau75 is the radial Thomson depth at 75 degrees from the axis.
    Use a multiple of the angular bin count for paths_per_batch.
    depth_order sets the Gauss-Legendre order per segment for optical depths
    along both escape rays and paths between collisions.

    The optional frequencies are dimensionless Fourier frequencies in
    cycles per inner-radius light-crossing time. The disk and returned
    emission vary together at the origin, with no intrinsic lag.
    """
    z, u, Y = source
    z = _vector(z, "z")
    u = _vector(u, "u")
    Y = np.ascontiguousarray(Y, dtype=np.float64)
    nu = len(u) - 1
    if nu < 2 or not np.allclose(u[:-1], (np.arange(nu) + 0.5) / nu, rtol=0, atol=1.0e-12):
        raise ValueError("u must contain uniform midpoints plus one extra viewing direction")
    if (
        len(z) < 4
        or z[0] <= 0
        or z[1] <= z[0]
        or not np.allclose(np.diff(z), z[1] - z[0], rtol=1.0e-9, atol=0)
    ):
        raise ValueError("z must be positive, increasing and uniformly spaced")
    if Y.shape != (nu + 1, 3, len(z)) or not np.isfinite(Y).all():
        raise ValueError("expected a finite Stokes array (len(u), 3, len(z))")
    if np.any(np.hypot(Y[:, 1], Y[:, 2]) > Y[:, 0] * (1 + 1.0e-10)):
        raise ValueError("invalid input Stokes vector")
    for name, value, lower in (
        ("batches", batches, 2),
        ("paths_per_batch", paths_per_batch, nu),
        ("seed", seed, 0),
        ("depth_order", depth_order, 1),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < lower
        ):
            raise ValueError(f"{name} must be an integer >= {lower}")
    if int(seed) + int(batches) > 2**32 or paths_per_batch % nu:
        raise ValueError("use distinct uint32 seeds and a whole number of angular cycles")
    E = _vector(energies, "energies")
    inc = _vector(inclinations, "inclinations")
    freq = _vector(frequencies, "frequencies", allow_empty=True)
    if E[0] <= 0 or E[-1] >= 127 or np.any(np.diff(E) <= 0):
        raise ValueError("energies must increase strictly inside (0, 127) keV")
    if np.any(inc < 0) or np.any(inc > 90) or np.any(freq < 0):
        raise ValueError("use inclinations from 0 to 90 degrees and nonnegative frequencies")
    if (
        not np.isfinite([temperature, width, tau75]).all()
        or temperature <= 0
        or not 0 <= width <= 90
        or tau75 < 0
    ):
        raise ValueError("require positive disk temperature, width in [0,90] and nonnegative tau75")
    if E[0] / temperature < z[1] or E[-1] / temperature > z[-2]:
        raise ValueError("energies / temperature must lie inside the source interpolation grid")
    te = -1.0 if electron_temperature is None else float(electron_temperature)
    if electron_temperature is not None and (not np.isfinite(te) or te < 0):
        raise ValueError("use nonnegative electron_temperature in keV, or None")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g, t0 = pars(float(width), float(tau75))
    if not np.isfinite(t0):
        raise ValueError("the chosen width makes the equatorial depth unrepresentable")
    ci = np.cos(np.deg2rad(inc))
    si = np.sin(np.deg2rad(inc))
    norm, xs = thermal(te)
    opacity = np.interp(E, np.arange(len(xs)) * 0.04, xs)
    tau = t0 * shape(ci, g)
    spectrum = CubicSpline(z, Y, axis=-1, extrapolate=False)
    flux = spectrum(E / temperature) * E**2
    if (flux[:, 0] < 0).any() or (flux[:-1, 0].sum(axis=0) <= 0).any():
        raise ValueError("invalid interpolated flux; refine the source grid")
    direct = _views(u, flux, ci) * np.exp(-tau[:, None, None] * opacity)
    if (direct[:, 0] < 0).any():
        raise ValueError("invalid direct spectrum; increase angular resolution")
    prob = -np.expm1(-t0 * shape(u[:-1], g)[:, None] * opacity)
    intercepted = (flux[:-1, 0] * prob).sum(0) / flux[:-1, 0].sum(0)
    # Derivative with respect to ln(kT_max) at fixed energy, evaluated on
    # the source grid. A scalar change in normalization uses Y itself.
    dY = np.ascontiguousarray(-z * spectrum(z, 1)) if freq.size else np.empty((0, 0, 0))
    nodes, weights = np.polynomial.legendre.leggauss(int(depth_order))
    S, echo, stats = _run(
        int(batches),
        int(seed),
        int(paths_per_batch),
        g,
        t0,
        te,
        xs,
        norm,
        float(temperature),
        E,
        nodes,
        weights,
        Y,
        dY,
        z[1] - z[0],
        z[0],
        si,
        ci,
        freq,
    )
    if stats[:, 4].any():
        raise RuntimeError("collision limit reached; inspect the wind depth before using results")
    bad = stats[:, 2:4].sum(0)
    if bad.any():
        warnings.warn(
            f"Discarded energy evaluations: {bad[0]} inverse-energy rejections, "
            f"{bad[1]} outside the source grid. Check the diagnostics.",
            RuntimeWarning,
            stacklevel=2,
        )
    response = echo.mean(0)
    if freq.size:
        derivative = CubicSpline(z, _views(u, dY, ci)[:, 0, :], axis=-1)(E / temperature) * E**2
        response[:, 0] += direct[:, 0, :, None]
        response[:, 1] += (derivative * np.exp(-tau[:, None] * opacity))[:, :, None]
    if not np.isfinite(S).all() or not np.isfinite(response).all():
        raise RuntimeError("nonfinite wind result")
    if np.any(direct[:, 0] + S.mean(0)[:, :, 0].sum(axis=1) <= 0):
        raise RuntimeError("no positive observed intensity; check source and sampling")
    return WindResult(E, inc, freq, direct, S, intercepted, response, stats)
