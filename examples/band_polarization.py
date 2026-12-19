"""Exercise a toy polarimeter with dimensionless, synthetic inputs."""

import numpy as np

from kerrwind.analysis import fold_bands


def main():
    # Columns are abstract energy bins. Each block contains I, Q and U.
    direct = np.array([[9, 6, 3], [1, 1, 0], [0, 0, 1]])
    launch = np.array(
        [
            [[5, 3, 2], [1, 1, 0], [2, 0, 1]],
            [[4, 3, 1], [-1, 0, 0], [-1, 1, 0]],
        ]
    )
    # One detector, two measured channels. The middle energy bin feeds both.
    bands = fold_bands(
        direct,
        launch,
        spectrum=direct[0] + launch[:, 0].sum(axis=0),
        response=[[[1, 0.6, 0], [0, 0.4, 1]]],
        modulation=[[0.3, 0.4, 0.5]],
        counts=[[43, 17]],
        bands=[[True, False], [False, True]],
    )
    print("Synthetic polarimeter (fractions)")
    print("Scattered counts / total counts", bands.scattered_fraction)
    print("Linear polarization degree     ", bands.polarization)
    print("Loss among launch intervals    ", bands.launch_loss)
    print("Loss between beams             ", bands.beam_loss)
    change = bands.budget()
    print("Hard minus soft polarization   ", change.delta_polarization)
    print("Sum of signed contributions    ", change.total)
    np.testing.assert_allclose(change.total, change.delta_polarization, atol=1e-14)


if __name__ == "__main__":
    main()
