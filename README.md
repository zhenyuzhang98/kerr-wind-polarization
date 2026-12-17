# Kerr Wind Polarization

Trace polarized light from a thin disk around a Kerr black hole, follow an optional return to the disk, and transport the radiation through an axisymmetric electron wind. The Python package `kerrwind` computes direct and scattered Stokes spectra, estimates Monte Carlo errors, and follows the time delays of scattered light.

The code generates its own source tables. The examples run on a CPU with Python, NumPy, SciPy and Numba. They require no telescope data, calibration files or external ray-tracing software.

## Quick start

Use Python 3.10 or newer in a virtual environment. From a terminal, run

```bash
git clone https://github.com/zhenyuzhang98/kerr-wind-polarization.git
cd kerr-wind-polarization
python -m pip install .
python examples/two_views.py
```

Numba compiles numerical functions on their first call. The example prints the emitted fraction that encounters the wind, the Stokes spectra received along two sight lines, and the hard-to-soft variability ratio for two illustrative bands. It writes no files.

| Command | Calculation |
| --- | --- |
| `python examples/two_views.py` | Direct disk image and a thermal wind |
| `python examples/two_views.py --returning` | Add one disk return with local multiple scattering |
| `python examples/two_views.py --elastic` | Use elastic Thomson scattering in the wind |
| `python examples/two_views.py --returning --full` | Use finer image and reflection grids and more photon histories |

The small grids make the example convenient for a first run. For scientific work, check convergence in angular, spectral and image resolution and in the number of histories.

## Python interface

```python
from kerrwind import direct_source, returned_source, simulate

spin = 0.95
z, u, Y = direct_source(spin=spin, nu=24, nr=56, nphi=112, nt=1500, nz=1401)
Y += returned_source(z, u, spin=spin, resolution="quick")

result = simulate(
    (z, u, Y),
    energies=[2., 4., 6., 8.],       # keV
    inclinations=[50., 72.],          # degrees from the disk axis
    temperature=1.3,                  # peak local disk color temperature in keV
    electron_temperature=1.0,         # wind electron kT in keV
    width=28., tau75=0.6,
    paths_per_batch=2400, batches=4, seed=12345,
    frequencies=[0., 0.1, 1.],        # cycles per inner-radius light-crossing time
)

print(result.intercepted)              # (emission energy,)
print(result.total)                    # (view, IQU, received energy)
print(result.scattered_fraction)       # (view, received energy)
print(result.polarization)             # degree as a fraction
print(result.endpoint_errors())        # paired errors on changes across the energy range
```

### Reading the output

- `intercepted` averages over the disk's emission directions at a given initial energy. `scattered_fraction` selects photons received by one observer at their final energy. Thermal electrons can shift photon energies along the path.
- `direct` contains every photon reaching the observer without a wind collision. This includes disk-reflected photons when the return calculation is enabled. `scattered` includes all wind collision orders. `total` adds their Stokes vectors before computing the polarization degree.
- The Stokes spectra are photon number per unit energy in a common arbitrary normalization. Positive Q lies along the projected disk axis. The angle in radians is `0.5 * numpy.arctan2(U, Q)` modulo π whenever the linear polarization is nonzero.
- `batches` retains launch-direction information. Its axes are batch, view, launch bin, Stokes component and energy. Use the same batches to compare energies or sight lines.
- `response` and `band_response(weights)` describe the response to small changes in the logarithm of disk normalization or temperature. The [example](examples/two_views.py) uses simple channel sums. For detector predictions, supply weights that include integration widths, transmission and the instrument response.

## Model and numerical checks

The disk extends from the innermost stable circular orbit to 60 gravitational radii. The calculation uses Kerr geodesics, a zero-torque thermal flux profile, and parallel transport of linear polarization. One disk encounter can include multiple elastic scatterings in a semi-infinite electron atmosphere.

The outer wind sees the disk as an unresolved angular source. It occupies the upper half of a spherical shell from one to ten inner wind radii. Between wind collisions photons travel on straight lines. The electron density varies as the inverse square of radius and has zero bulk velocity. The equatorial plane absorbs photons. The model treats wind scattering separately from strong-field propagation and omits atomic line transfer and dynamical feedback.

See [Numerical methods](METHODS.md) for conventions, physical assumptions, references and diagnostics.

```bash
python -m unittest discover -s tests -v
```

The tests compare selected Kerr rays with an adaptive integrator, check reflected flux conservation, exercise the polarized scattering matrix, and verify the zero-depth, elastic and zero-frequency limits. You can control parallelism by setting `NUMBA_NUM_THREADS` before starting Python.

## Reuse

[MIT license](LICENSE) · [Citation metadata](CITATION.cff)

For a reproducible calculation, record the commit, dependency versions, source grid, wind parameters, number of paths and random seed. Please cite the physical methods relevant to your work.

AI assistance was used in developing, testing and documenting this software.
