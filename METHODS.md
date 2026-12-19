# Numerical methods

## From the disk to a distant direction

The disk uses geometrized units with G = M = c = 1. Spin is signed relative to the disk's angular momentum and lies strictly between −1 and 1. [disk.py](src/kerrwind/disk.py) evaluates the zero-torque flux and the scattering-atmosphere prescription. [rays.py](src/kerrwind/rays.py) traces null geodesics backward from an image plane at radius 1000 using asymptotic screen constants. It integrates the separated equations in inverse radius and polar cosine, finds equatorial intersections, and transports the polarization direction with the Walker–Penrose constant. The first physical intersection on the disk supplies the direct thermal emission. A separate [adaptive solver](src/kerrwind/reference.py) provides a cross-check.

The tabulation variable is $z=E/(kT_{\max})$. At a fixed direction the emergent photon Stokes spectrum is proportional to $E^2Y(z)$. The first `nu` entries of $u=\cos\theta$ are midpoints of equal-width bins on the upper hemisphere. The extra sample at 75 degrees is used for that particular line of sight and carries no weight in angular integrals. Other observer directions use interpolation between the midpoints. Increase the number of bins for sight lines close to the axis or disk plane.

[geodesic.py](src/kerrwind/geodesic.py) and [reflection.py](src/kerrwind/reflection.py) compute the incident radiation that returns to the disk. [slab.py](src/kerrwind/slab.py) solves the local Rayleigh half-space problem. The outgoing contribution is tabulated in the same basis as the direct spectrum. Add the two arrays once, using identical spin and grids. The reflection calculation excludes repeated disk encounters, absorption edges and recoil at the disk surface.

## Polarized wind scattering

The reference depth is radial at 75 degrees. For a Gaussian wind of angular width $W$ the radial Thomson depth is

$$
\tau(u)=\tau_{75}\exp\left[\frac{\cos^2 75^\circ-u^2}{2\sin^2 W}\right].
$$

The public interface takes $W$ in degrees. A width of zero selects the separate exponential law proportional to $10^{-2.4u}$ normalized at the same angle. For a narrow Gaussian, even a moderate reference depth can correspond to a large equatorial depth. Inspect the profile before running a large sample.

[wind.py](src/kerrwind/wind.py) samples the geometry of a history in its forward direction. At each collision the next-event estimator evaluates the contribution toward every requested observer, including optical depth along the escape ray. It then samples one continuation. The geometry accounts for rays that cross the empty cavity and reenter the shell. The thermal kernel in [compton.py](src/kerrwind/compton.py) draws electron momenta by importance sampling a Maxwell–Jüttner distribution. It transforms polarization bases, evaluates the Klein–Nishina matrix and reconstructs photon energies backward from each requested output energy. Weights include the photon-number Jacobian and the change from Thomson sampling to the energy-dependent opacity.

Use `electron_temperature=None` for elastic scattering. At zero temperature the electrons are at rest and recoil is retained. [transport.py](src/kerrwind/transport.py) also contains a separate elastic Monte Carlo estimator for cross-checks.

For a given view, the total intensity is $I=D+S$, the sum of the direct and scattered intensities. The received scattered fraction is $S/I$. The degree of polarization is $\sqrt{Q^2+U^2}/I$ with both beams included in each Stokes parameter.

## Variability

For a path of length $\ell$ to the final wind collision at position $\boldsymbol r$, the delay relative to a direct photon is $(\ell-\boldsymbol r\cdot\boldsymbol n)/c$ for sight line $\boldsymbol n$. The Fourier convention is $\exp(-2\pi i \nu t)$. Input frequency is $\nu r_{\rm in}/c$ in dimensionless units. Disk emission and the reflected component vary together at the wind origin. Internal disk delays are neglected.

The response has axes (view, driver, energy, frequency). Driver 0 changes the log normalization. Driver 1 changes the log temperature at fixed normalization, using $-z\,dY/dz$ at the source. The wind stays fixed. The band method divides the weighted complex response by the mean counts, after summing over energy. At zero frequency the normalization response must be unity. For mixtures of drivers an additional driver cross spectrum is needed to predict the power.

## Convergence and domain

- Each independent batch uses a whole number of cycles through the angular grid. Batch seeds start at the requested seed and increment by one. Endpoint uncertainties are delete-one-batch jackknife standard errors of paired differences. They capture Monte Carlo noise only.
- The tabulated source covers $0.001\le z\le42$ and interpolation requires interior points. The thermal opacity table covers 0–128 keV. Inverse histories with a nonphysical energy or intermediate energy at least 127 keV are discarded, as are evaluations outside the source interpolation grid. Inspect any warnings and verify that truncation is negligible for your setup. The thermal solver rejects temperatures outside its opacity quadrature support.
- Diagnostics per batch list total collisions, peak order, inverse-energy rejections, source-grid misses and histories hitting the order cap. The high-level solver raises an error if a path reaches the 120-collision limit and still needs another scattering.
- Check grid dependence separately from Monte Carlo uncertainty. Refine the image pixels, spectral grids, angular samples and disk-return quadrature before interpreting small differences. The quick return grid is intended for demonstration.
- The keyword `depth_order` in `simulate` controls the Gauss–Legendre quadrature on each ray segment, for both intercollision and escape depths. Its default is unchanged. Keep the source, sampling and random seeds fixed when comparing quadrature orders.

## Combining Stokes fluxes

Each launch bin includes its angular weight. `WindResult.launch_stokes` averages
the independent batches and optionally adds neighboring bins. Changing the
grouping preserves the total scattered Stokes vector, but can change the amount
of cancellation resolved between groups. Check this dependence before using
the individual terms in a polarization budget. The [analysis guide](docs/analysis.md)
gives the detector weighting and sign conventions.

## Physical references

- [Gralla & Lupsasca, Kerr null geodesics](https://arxiv.org/abs/1910.12881) and [Gelles et al., polarized equatorial emission](https://arxiv.org/abs/2105.09440) for the spacetime and screen conventions.
- [Bambi, thermal thin disks](https://arxiv.org/abs/1210.5679) and [Loktev et al., disk polarization](https://doi.org/10.1051/0004-6361/202347821) for the thermal emission and local atmosphere prescriptions.
- [Schnittman & Krolik, thermal state](https://arxiv.org/abs/0902.3982) and [Taverna et al., returning radiation](https://arxiv.org/abs/2002.11788) for disk return and polarized reflection.
- [Krawczynski, polarized Compton scattering](https://arxiv.org/abs/1109.2186) for the scattering matrix. [Tomaru et al., thermal-radiative winds](https://arxiv.org/abs/2308.07237) and [Nitindala et al., disk wind polarization](https://arxiv.org/abs/2411.18299) for wind geometry and angular illumination.
