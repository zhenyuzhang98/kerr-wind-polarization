"""Trace a small disk image and compare two sight lines through one wind."""

import argparse

import numpy as np

from kerrwind import direct_source, returned_source, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returning", action="store_true", help="include a single disk return")
    parser.add_argument("--elastic", action="store_true", help="use the Thomson limit in the wind")
    parser.add_argument(
        "--full", action="store_true", help="use finer disk grids and more histories"
    )
    args = parser.parse_args()

    spin = 0.95
    options = {} if args.full else dict(nu=24, nr=56, nphi=112, nt=1500, nz=1401)
    z, u, Y = direct_source(spin=spin, **options)
    if args.returning:
        Y += returned_source(z, u, spin, resolution="main" if args.full else "quick")
    result = simulate(
        (z, u, Y),
        energies=[2.0, 4.0, 6.0, 8.0],
        inclinations=[50.0, 72.0],
        temperature=1.3,
        width=28.0,
        tau75=0.6,
        electron_temperature=None if args.elastic else 1.0,
        paths_per_batch=50000 if args.full else 2400,
        batches=12 if args.full else 4,
        seed=12345,
        frequencies=[0.0, 0.1, 1.0],
    )
    print("Emission energy (keV)  ", result.energies)
    print("Intercepted fraction   ", result.intercepted.round(4))
    print("    i     E       I             Q             U          f_sc       P")
    total = result.total
    pol = result.polarization
    frac = result.scattered_fraction
    df, dp = result.endpoint_errors()
    for j, i in enumerate(result.inclinations):
        for k, e in enumerate(result.energies):
            flux = " ".join(f"{v:13.5e}" for v in total[j, :, k])
            print(f"{i:5.1f} {e:5.1f} {flux}  {frac[j, k]:7.4f} {pol[j, k]:7.4f}")
        print(f"  MC errors on endpoint differences: f_sc {df[j]:.2g}, P {dp[j]:.2g}")
    # The two rows are toy channel weights, with no detector calibration.
    response = result.band_response([[1, 1, 0, 0], [0, 0, 1, 1]])
    gain = np.abs(response[:, 0, 1] / response[:, 0, 0])
    print("Dimensionless frequency", result.frequencies)
    print("Hard/soft rms for normalization changes, one row per view")
    print(gain.round(4))
    print("Total energy rejections, grid misses, capped paths:", result.diagnostics[:, 2:].sum(0))


if __name__ == "__main__":
    main()
