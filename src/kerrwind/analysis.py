"""Hardness crossings and linear polarization in true energy or detector bands."""

from dataclasses import dataclass

import numpy as np


def _array(value, name, ndim):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    x = np.asarray(value, dtype=float)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite, nonempty {ndim}D array")
    return x


def critical_inclinations(inclinations, direct, scattered):
    """Find inclinations at which the beams have the same endpoint hardness.

    Supply strictly increasing angles in degrees and two intensity arrays
    (view, energy) on the same increasing energy grid. Only the first and
    last energies enter the ratio. Interpolate log(H_scattered/H_direct)
    linearly between adjacent views. Return all isolated zeros in degrees,
    including zeros at sampled angles. An empty array means no sampled or
    bracketed zero. Consecutive zeros define a nonunique interval and raise
    ValueError.
    """
    x = _array(inclinations, "inclinations", 1)
    d = _array(direct, "direct", 2)
    s = _array(scattered, "scattered", 2)
    if x.size < 2 or x[0] < 0 or x[-1] > 90 or np.any(np.diff(x) <= 0):
        raise ValueError("require at least two increasing inclinations in [0, 90]")
    if d.shape != s.shape or d.shape[0] != len(x) or d.shape[1] < 2:
        raise ValueError("expected matching (view, energy) arrays with at least two energies")
    if np.any(d < 0) or np.any(s < 0) or np.any(d[:, [0, -1]] == 0) or np.any(s[:, [0, -1]] == 0):
        raise ValueError("intensities must be nonnegative with positive endpoints")

    # Differences of logs avoid overflow when the endpoints differ by many decades.
    ld = np.log(d[:, [0, -1]])
    ls = np.log(s[:, [0, -1]])
    h = (ls[:, 1] - ls[:, 0]) - (ld[:, 1] - ld[:, 0])
    tol = 4 * np.finfo(float).eps * (np.abs(ls) + np.abs(ld)).sum(axis=1)
    zero = np.abs(h) <= tol
    if np.any(zero[:-1] & zero[1:]):
        raise ValueError("equal hardness throughout an interval has no isolated crossing")
    changes = (h[:-1] < 0) != (h[1:] < 0)
    i = np.flatnonzero(changes & ~zero[:-1] & ~zero[1:])
    roots = x[i] + (x[i + 1] - x[i]) * h[i] / (h[i] - h[i + 1])
    return np.sort(np.concatenate((x[zero], roots)))


@dataclass(frozen=True)
class PolarizationBudget:
    """Hard minus soft differences, in fractions of total intensity."""

    delta_polarization: float
    delta_amplitude: float
    release: float
    delta_direct: float
    delta_beam_loss: float

    @property
    def total(self):
        """Reconstruct the change in polarization from the four signed terms."""
        return self.delta_amplitude + self.release + self.delta_direct - self.delta_beam_loss


@dataclass(frozen=True)
class PolarizationComponents:
    """Normalized Stokes vectors for a single view.

    z_direct and scattered_fraction have shape (energy,) or (band,).
    z_launch has an extra leading axis for launch intervals. All z values
    use Q + i U divided by the same total intensity. If supplied, observed
    contains the measured complex polarization in each band.
    """

    z_direct: np.ndarray
    z_launch: np.ndarray
    scattered_fraction: np.ndarray
    observed: np.ndarray | None = None

    @property
    def z_scattered(self):
        """Complex contribution from the scattered beam after vector addition."""
        return self.z_launch.sum(axis=0)

    @property
    def polarization(self):
        """Net model polarization degree, as a fraction."""
        return np.abs(self.z_direct + self.z_scattered)

    @property
    def scattered_amplitude(self):
        """Sum of magnitudes before cancellation among launch intervals."""
        return np.abs(self.z_launch).sum(axis=0)

    @property
    def launch_loss(self):
        """Polarization lost when the launch intervals are combined."""
        return self.scattered_amplitude - np.abs(self.z_scattered)

    @property
    def beam_loss(self):
        """Polarization lost when the direct and scattered beams are combined."""
        return np.abs(self.z_direct) + np.abs(self.z_scattered) - self.polarization

    def budget(self, soft=0, hard=1):
        """Compare two energy or band indices. Positive release means less cancellation."""
        for index in (soft, hard):
            if (
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer))
                or not 0 <= index < len(self.z_direct)
            ):
                raise ValueError("invalid energy or band index")
        if soft == hard:
            raise ValueError("choose distinct soft and hard indices")

        def delta(values):
            return float(values[hard] - values[soft])

        return PolarizationBudget(
            delta_polarization=delta(self.polarization),
            delta_amplitude=delta(self.scattered_amplitude),
            release=-delta(self.launch_loss),
            delta_direct=delta(np.abs(self.z_direct)),
            delta_beam_loss=delta(self.beam_loss),
        )


def polarization_components(direct, scattered):
    """Resolve polarization by launch interval at a single inclination.

    Pass direct Stokes fluxes (3, E) and scattered fluxes (J, 3, E)
    averaged over batches. E counts true energies and J launch intervals.
    The three components are I, Q, U in a common basis and normalization.
    """
    d = _array(direct, "direct", 2)
    s = _array(scattered, "scattered", 3)
    if d.shape[0] != 3 or s.shape[1:] != d.shape:
        raise ValueError("expected (3, E) and (J, 3, E) Stokes arrays")
    for beam in (d, s):
        i, q, u = np.moveaxis(beam, -2, 0)
        if np.any(np.hypot(q, u) > i * (1 + 1e-10)):
            raise ValueError("require nonnegative intensity and physical Stokes vectors")
    scattered_i = s[:, 0].sum(axis=0)
    total = d[0] + scattered_i
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("total intensity must be positive and finite at every energy")
    return PolarizationComponents(
        z_direct=(d[1] + 1j * d[2]) / total,
        z_launch=(s[:, 1] + 1j * s[:, 2]) / total,
        scattered_fraction=scattered_i / total,
    )


def fold_bands(
    direct,
    scattered,
    *,
    response,
    spectrum,
    modulation,
    counts,
    bands,
    rotation=0.0,
    observed_qu=None,
):
    """Fold Stokes contributions for one view through detector responses.

    direct and scattered have the same format as in polarization_components.
    All detectors must share the true-energy grid and channel definitions.

    * response (detector, channel, energy) includes effective area and
      redistribution. Include cell widths here if spectrum is per unit energy.
    * spectrum (energy,) is the absorbed photon spectrum for energy mixing.
    * modulation (detector, energy) contains factors in [0, 1].
    * counts (detector, channel) contains nonnegative net counts.
    * bands (band, channel) is a Boolean mask for each output band.
    * rotation rotates model position angles on the sky, in radians.
    * observed_qu (2, detector, channel) optionally supplies background-
      subtracted Q and U sums before modulation correction, in the sky basis.

    The scattered count fraction uses only count weights. Polarization
    also includes modulation. Both model and observation use the same
    measured counts in the band denominator.
    """
    parts = polarization_components(direct, scattered)
    r = _array(response, "response", 3)
    f = _array(spectrum, "spectrum", 1)
    mu = _array(modulation, "modulation", 2)
    n = _array(counts, "counts", 2)
    mask = _array(bands, "bands", 2)
    detectors, channels, energies = r.shape
    if energies != len(parts.z_direct) or f.size != energies:
        raise ValueError("energy grids must match")
    if mu.shape != (detectors, energies) or n.shape != (detectors, channels):
        raise ValueError("modulation or count dimensions do not match response")
    if mask.shape[1] != channels or not np.isin(mask, [0, 1]).all():
        raise ValueError("bands must be binary channel masks")
    if np.any(r < 0) or np.any(f < 0) or np.any(n < 0):
        raise ValueError("response, spectrum and counts must be nonnegative")
    if np.any((mu < 0) | (mu > 1)):
        raise ValueError("modulation factors must lie in [0, 1]")
    if np.ndim(rotation) != 0 or not np.isrealobj(rotation) or not np.isfinite(rotation):
        raise ValueError("rotation must be a finite real scalar in radians")

    # Conditional distribution of true energy given detector and channel.
    mix = r * f
    norm = mix.sum(axis=2)
    used = (n > 0) & mask.any(axis=0)
    if np.any(used & (norm == 0)) or not np.isfinite(norm).all():
        raise ValueError("each populated channel in a band needs a finite positive prediction")
    np.divide(mix, norm[..., None], out=mix, where=norm[..., None] > 0)
    weights = np.einsum("bc,dc,dce->bde", mask, n, mix)
    photons = weights.sum(axis=1)
    exposure = (weights * mu).sum(axis=1)
    denom = exposure.sum(axis=1)
    if np.any(denom <= 0) or not np.isfinite(denom).all():
        raise ValueError("each band needs positive modulation-weighted counts")

    observed = None
    if observed_qu is not None:
        qu = _array(observed_qu, "observed_qu", 3)
        if qu.shape != (2, detectors, channels):
            raise ValueError("expected observed_qu with shape (2, detector, channel)")
        q, u = qu.sum(axis=1)
        observed = (mask @ (q + 1j * u)) / denom

    # Fold each vector before taking any magnitudes or assessing cancellation.
    pol_weights = np.exp(2j * rotation) * (exposure / denom[:, None])
    return PolarizationComponents(
        z_direct=pol_weights @ parts.z_direct,
        z_launch=parts.z_launch @ pol_weights.T,
        scattered_fraction=(photons @ parts.scattered_fraction) / photons.sum(axis=1),
        observed=observed,
    )
