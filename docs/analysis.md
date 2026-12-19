# Polarization analysis

Run `python examples/band_polarization.py` for a synthetic detector example. All
fractions and polarization degrees in this module are dimensionless. Multiply a
difference by 100 to express it in percentage points.

## From the simulated beams to a polarization spectrum

For a `WindResult` called `result`, select a single view after averaging the
Monte Carlo batches. Keep the launch intervals separate.

```python
from kerrwind.analysis import critical_inclinations, fold_bands, polarization_components

view = 0
direct = result.direct[view]
scattered = result.launch_stokes()[view]
parts = polarization_components(direct, scattered)
change = parts.budget(soft=0, hard=len(result.energies) - 1)
```

Use at least two energies for a difference. The direct array has shape
`(3, energy)` and the scattered array has shape `(launch, 3, energy)`. The
Stokes axis is ordered I, Q, U. Each Q + iU vector is divided by total
intensity, including both beams. The magnitude of `parts.z_scattered` thus
measures the scattered polarized flux per unit total intensity. Divide it
by `parts.scattered_fraction` where positive to get the polarization degree
of the scattered beam alone.

The length of a sum of vectors can be smaller than the sum of their lengths.
There are two places where this happens.

* `launch_loss` is the sum of the scattered magnitudes (`scattered_amplitude`)
  minus the magnitude of the combined scattered vector.
* `beam_loss` is the sum of the direct and combined scattered magnitudes
  minus the net polarization degree (`polarization`).

Regrouping launch intervals can change the first loss. Use the same grouping
for both energies and check sensitivity to the grouping when interpreting it.

`budget` takes indices into the last array axis. Its `release` is the soft
minus hard launch loss, so it is positive when less polarization cancels in
the hard band. The other differences are hard minus soft. The identity

```python
change.total == (change.delta_amplitude + change.release
                 + change.delta_direct - change.delta_beam_loss)
```

reconstructs `change.delta_polarization` up to rounding. Individual terms can
have either sign.

## Folding through a detector

Use the same model inputs for `fold_bands`. Provide detector responses, an
absorbed continuum, modulation factors, net counts, and channel masks using
the shapes in the function docstring. All detectors must use the same true
energy and channel grids. The continuum may be supplied independently of
the simulated intensities. Include energy bin widths exactly once, either
in the response or in the continuum.

For each detector and channel, the response times the continuum is normalized
over true energies. Multiplication by the net count in that channel gives an
estimated number of photons per true energy bin. Those counts weight the
scattered fraction. For polarization, each count is additionally weighted by
its modulation factor. Sum each complex contribution over the selected channels
and detectors before taking magnitudes. A common sky rotation by an angle
`rotation` in radians multiplies model vectors by `exp(2j * rotation)`.

Optional `observed_qu` contains net Q and U sums in the observed sky basis.
Use the convention in which their expectation per event is modulation times
fractional Stokes polarization. The code divides the summed vectors by the
same total modulation-weighted count as the model. The resulting complex
polarization is available as `observed`. Magnitudes are direct estimates,
without a statistical bias correction.

## Equal hardness

For strictly increasing inclinations, positive endpoint intensities and
at least two energies, find all sampled or bracketed equal-hardness angles:

```python
angles = critical_inclinations(
    result.inclinations, result.direct[:, 0], result.scattered[:, 0]
)
```

Hardness is the last divided by the first intensity on the energy grid.
The function interpolates the log ratio of scattered to direct hardness
in inclination, in degrees. It returns an empty array if no root is detected.
Adjacent sampled zeros identify a degenerate interval and raise an error.
Refining the inclination grid can resolve additional crossings.
