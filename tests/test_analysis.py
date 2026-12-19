"""Analytic checks using synthetic Stokes vectors and detector responses."""

import unittest

import numpy as np

from kerrwind.analysis import critical_inclinations, fold_bands, polarization_components


class CrossingTests(unittest.TestCase):
    def test_log_interpolation_and_multiple_roots(self):
        angles = [13, 37, 61]
        direct = np.ones((3, 2))
        scattered = np.array([[1, 4], [2, 1], [1, 2]])
        roots = critical_inclinations(angles, direct, scattered)
        np.testing.assert_allclose(roots, [29, 49])
        # Each beam can have a different, angle-dependent normalization.
        scale = np.array([[1e-230], [1e120], [1e-150]])
        scaled = critical_inclinations(angles, direct / scale, scattered * scale)
        np.testing.assert_allclose(scaled, roots)

    def test_sampled_root_no_root_and_degenerate_interval(self):
        angles = [1, 3, 5]
        direct = np.ones((3, 2))
        scattered = np.array([[1, 3], [1, 1], [3, 1]])
        np.testing.assert_allclose(critical_inclinations(angles, direct, scattered), [3])
        np.testing.assert_allclose(critical_inclinations(angles, direct, scattered + [0, 2]), [5])
        self.assertEqual(critical_inclinations(angles, direct, scattered + [0, 3]).size, 0)
        with self.assertRaises(ValueError):
            critical_inclinations(angles, direct, direct)

    def test_invalid_endpoint_data(self):
        valid = np.array([[1, 3], [3, 1]])
        for angles, bad in [
            ([3, 1], valid),
            ([1, 1], valid),
            ([1, 3], [[1, 0], [3, 1]]),
            ([1, 3], [[np.nan, 3], [3, 1]]),
            ([1, 3], valid[:, :1]),
        ]:
            with self.subTest(angles=angles, data=bad), self.assertRaises(ValueError):
                critical_inclinations(angles, valid, bad)


class PolarizationTests(unittest.TestCase):
    def setUp(self):
        # Total intensity is ten in each cell. The first cell cancels within
        # the scattered beam, the second between the direct and scattered beams.
        self.direct = np.array([[5, 7], [0, -1], [1, 0]])
        self.launch = np.array([[[3, 2], [1, 1], [0, 0]], [[2, 1], [-1, 1], [0, 0]]])
        self.instrument = dict(
            response=np.eye(2)[None],
            spectrum=[1, 1],
            modulation=[[1, 1]],
            counts=[[1, 1]],
            bands=np.eye(2, dtype=bool),
        )

    def fold(self, **changes):
        return fold_bands(self.direct, self.launch, **(self.instrument | changes))

    def test_signed_losses_and_closure(self):
        p = polarization_components(self.direct, self.launch)
        np.testing.assert_allclose(p.scattered_fraction, [0.5, 0.3])
        np.testing.assert_allclose(p.launch_loss, [0.2, 0])
        np.testing.assert_allclose(p.beam_loss, [0, 0.2])
        np.testing.assert_allclose(p.polarization, [0.1, 0.1])
        change = p.budget()
        self.assertAlmostEqual(change.release, 0.2)
        self.assertAlmostEqual(change.delta_beam_loss, 0.2)
        self.assertAlmostEqual(change.delta_polarization, change.total)
        self.assertAlmostEqual(p.budget(1, 0).release, -0.2)
        np.testing.assert_allclose(self.fold().z_launch, p.z_launch)
        for indices in [(0, 0), (0, 2), (-1, 0), (False, 1)]:
            with self.assertRaises(ValueError):
                p.budget(*indices)

    def test_zero_scattering_and_invalid_stokes(self):
        p = polarization_components(self.direct, np.zeros_like(self.launch))
        np.testing.assert_array_equal(p.scattered_fraction, 0)
        np.testing.assert_allclose(p.polarization, [1 / 5, 1 / 7])
        np.testing.assert_array_equal(p.launch_loss, 0)
        np.testing.assert_array_equal(p.beam_loss, 0)
        for d, s in [
            (self.direct, self.launch[0]),
            (self.direct, self.launch[:, :, :1]),
            (self.direct, -self.launch),
            (self.direct, self.launch * np.nan),
            (self.direct * 0, self.launch * 0),
            (self.direct, self.launch * np.array([1, 7, 1])[:, None]),
        ]:
            with self.assertRaises(ValueError):
                polarization_components(d, s)

    def test_channel_mixing_and_measured_counts(self):
        # The two channels mix energies as (1/2,1/2) and (0,1).
        # Their net counts give (3,5) photons and (3,1) modulated photons.
        p = self.fold(
            response=[[[3, 1], [0, 1]]],
            spectrum=[1, 3],
            modulation=[[1, 0.2]],
            counts=[[6, 2]],
            bands=[[1, 1]],
            observed_qu=[[[1, -1]], [[0.4, 0.1]]],
        )
        np.testing.assert_allclose(p.scattered_fraction, [(3 * 0.5 + 5 * 0.3) / 8])
        np.testing.assert_allclose(p.z_direct, [(3j - 1) / 40])
        np.testing.assert_allclose(p.observed, [0.125j])
        np.testing.assert_allclose(p.polarization, [abs(3j + 1) / 40])
        # One launch bin changes sign between energies: sum before taking magnitudes.
        np.testing.assert_allclose(p.z_launch[:, 0], [0.1, -0.05])
        np.testing.assert_allclose(p.scattered_amplitude, [0.15])

    def test_multiple_detectors_and_rotation(self):
        args = dict(
            response=[np.eye(2), np.fliplr(np.eye(2))],
            modulation=[[1, 0.5], [0.5, 1]],
            counts=[[9, 6], [3, 6]],
            observed_qu=[[[1, 0], [0, -1]], [[2, 1], [-1, 0]]],
        )
        p = self.fold(**args)
        np.testing.assert_allclose(p.observed, [(1 + 1j) / 12, (-1 + 1j) / 6])
        np.testing.assert_allclose(p.z_direct, [(9j - 3) / 120, (3j - 3) / 60])
        np.testing.assert_allclose(p.budget().total, np.diff(p.polarization)[0])
        rotated = self.fold(rotation=np.pi / 4, **args)
        np.testing.assert_allclose(rotated.z_launch, 1j * p.z_launch, atol=1e-14)
        np.testing.assert_allclose(rotated.polarization, p.polarization)
        np.testing.assert_allclose(rotated.observed, p.observed)

    def test_empty_channels_and_invalid_response(self):
        dormant = dict(response=[[[1, 0], [0, 0]]], bands=[[1, 1]])
        np.testing.assert_allclose(self.fold(**dormant, counts=[[1, 0]]).polarization, [0.1])
        for bad in [
            dormant,
            dict(spectrum=[1]),
            dict(response=[[1, 0], [0, 1]]),
            dict(modulation=[[0, 0]]),
            dict(modulation=[[1, 3]]),
            dict(modulation=[1, 1]),
            dict(rotation=np.inf),
            dict(spectrum=[1, -1]),
            dict(counts=[[1, 0]]),
            dict(bands=[[0, 0]]),
            dict(bands=[[2, 1]]),
            dict(observed_qu=np.zeros((2, 2))),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.fold(**bad)


if __name__ == "__main__":
    unittest.main()
