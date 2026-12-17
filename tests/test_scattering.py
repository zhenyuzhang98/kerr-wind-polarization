"""Analytic checks for the shell geometry and polarized scattering kernels."""

import math
import unittest

import numpy as np

from kerrwind import compton, transport


class ShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes, cls.weights = np.polynomial.legendre.leggauss(10)

    def test_radial_depth_at_reference_angle(self):
        mu = math.cos(math.radians(75.0))
        sine = math.sin(math.radians(75.0))
        for width in (0.0, 27.0):
            with self.subTest(width=width):
                g, depth = transport.pars(width, 0.7)
                self.assertAlmostEqual(depth * transport.profile(mu, g), 0.7)
                self.assertAlmostEqual(transport.shape(0.0, g), 1.0)
                k = depth / (1.0 - 1.0 / transport.R)
                tau = transport.attenuation(sine, 0.0, mu, sine, mu, g, k, self.nodes, self.weights)
                self.assertAlmostEqual(tau, 0.7)

    def test_shell_reentry_excludes_empty_cavity(self):
        # A horizontal ray at height h crosses both sides of a spherical shell.
        # With a constant angular profile its integrand is 1 / (x**2 + h**2).
        h = 0.5
        inner = math.sqrt(1.0 - h**2)
        outer = math.sqrt(transport.R**2 - h**2)
        expected = (math.atan(2.0 / h) + math.atan(outer / h) - 2.0 * math.atan(inner / h)) / h
        tau = transport.attenuation(-2.0, 0.0, h, 1.0, 0.0, 0.0, 1.0, self.nodes, self.weights)
        self.assertAlmostEqual(tau, expected)

    def test_elastic_batch_normalization_and_signs(self):
        # Use a single equatorial viewing direction and uniform angular density.
        # All unattenuated first-order intensities must dominate their Q values.
        depth, paths = 0.8, 2048
        args = (0.0, depth, np.array([1.0]), np.array([0.0]), 719, paths)
        kernel, peak = transport.batch(*args, self.nodes, self.weights, 8)
        self.assertEqual(kernel.shape, (1, 8, 8))
        self.assertTrue(0 < peak < 384)
        self.assertTrue(np.all(np.isfinite(kernel)))
        self.assertTrue(np.all(kernel[..., 0] >= np.abs(kernel[..., 1])))
        self.assertTrue(np.all(kernel[..., 6] >= np.abs(kernel[..., 7])))
        self.assertGreater(kernel[0, 0, 7], 0)
        self.assertLess(kernel[0, -1, 7], 0)
        # Azimuthal mean of the unattenuated edge-on Thomson kernel.
        u = (np.arange(8) + 0.5) / 8
        expected = (1 - math.exp(-depth)) * (3 / 16) * np.mean(3 - u**2)
        # Each independent intensity weight is between zero and 3/4.
        max_standard_error = 0.375 / math.sqrt(paths)
        self.assertAlmostEqual(kernel[0, :, 6].sum(), expected, delta=6 * max_standard_error)

    def test_move_stops_at_boundary(self):
        for start, direction in (
            ((0.0, 0.0, transport.R), (0.0, 0.0, 1.0)),
            ((2.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ):
            with self.subTest(start=start):
                result = compton.move(*start, direction, 0.0, 1.0, self.nodes, self.weights)
                self.assertEqual(result, (*start, -1.0))


class ScatteringTests(unittest.TestCase):
    def test_ray_frame_and_electron_rest_frame(self):
        n, x, y = compton.basis(0.4, 0.7)
        frame = np.array([n, x, y])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(np.cross(n, x), y, atol=1e-14)
        p = (0.15, -0.1, 0.3)
        gamma = math.sqrt(1.0 + np.dot(p, p))
        doppler = gamma - np.dot(n, p)
        axes = np.array([compton.lift(f, n, p, gamma, doppler) for f in (x, y)])
        np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-14)

    def test_thermal_opacity(self):
        norm, elastic = compton.thermal(-1.0)
        self.assertAlmostEqual(norm, 1.0)
        np.testing.assert_array_equal(elastic, np.ones_like(elastic))
        norm, opacity = compton.thermal(1.0)
        self.assertGreater(norm, 1.0)
        self.assertAlmostEqual(compton.sigma(0.0, opacity), 1.0)
        self.assertTrue(np.all(np.diff(opacity) < 0.0))
        self.assertAlmostEqual(compton.sigma(0.02, opacity), np.mean(opacity[:2]))

    def test_sampled_electron_and_angular_proposal(self):
        norm, _ = compton.thermal(1.0)
        p, gamma, weight = compton.electron(1.0, norm)
        self.assertAlmostEqual(gamma**2 - np.dot(p, p), 1.0)
        self.assertAlmostEqual(weight * norm, gamma * math.sqrt((gamma + 1.0) / 2.0))
        inc = compton.basis(0.5, 1.0)
        out, q, u, density = compton.continuation(inc, 0.0, 0.0)
        cosine = np.dot(inc[0], out[0])
        self.assertAlmostEqual(density, 0.12 + 0.88 * 0.75 * (1.0 + cosine**2))
        self.assertAlmostEqual(math.hypot(q, u), (1 - cosine**2) / (1 + cosine**2))

    @staticmethod
    def right_angle_history(temperature):
        # Propagation along x followed by escape along z. The electric vector
        # perpendicular to this plane is the second sky axis, hence negative Q.
        history = np.empty((1, 13))
        compton.record(
            history[0],
            compton.basis(0.0, 0.0),
            compton.basis(1.0, 0.0),
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            temperature,
            0.4,
            0.5,
        )
        return history

    def test_right_angle_thomson_scattering(self):
        history = self.right_angle_history(-1.0)
        _, xs = compton.thermal(-1.0)
        energy, *weights = compton.inverse(history, 0, 9.0, 0.6, xs, 127.0)
        self.assertEqual(energy, 9.0)
        expected = 0.375 * math.exp(-0.6) * np.array([1, -1, -1, 1, 0])
        np.testing.assert_allclose(weights, expected, atol=1e-14)

    def test_two_scatter_chain_preserves_matrix_order(self):
        # Project the input coherency matrix successively onto the two
        # transverse planes, independently of the reverse Mueller product.
        frames = [compton.basis(*a) for a in [(0.3, 0.1), (-0.2, 0.6), (0.7, 2.1)]]
        history = np.empty((2, 13))
        for j in range(2):
            compton.record(
                history[j],
                frames[j],
                frames[j + 1],
                (0.0, 0.0, 0.0),
                1.0,
                1.0,
                -1.0,
                0.4,
                1.0 if j == 0 else 0.5,
            )
        _, xs = compton.thermal(-1.0)
        _, ii, iq, qi, qq, uu = compton.inverse(history, 1, 6.0, 0.0, xs, 127.0)
        x, y, z = (np.asarray(frame[1:]) for frame in frames)
        jones = z @ y.T @ y @ x.T
        stokes = [np.eye(2), np.diag([1.0, -1.0]), np.array([[0, 1], [1, 0]])]
        expected = np.empty((3, 3))
        for a, out in enumerate(stokes):
            for b, inc in enumerate(stokes):
                expected[a, b] = 0.5 * np.trace(out @ jones @ inc @ jones.T)
        expected *= 1.5 * 0.75
        np.testing.assert_allclose([ii, iq, qi, qq, uu], expected.flat[[0, 1, 3, 4, 8]])

    def test_cold_compton_recoil_and_cutoff(self):
        # At zero temperature electrons are stationary but recoil is finite.
        history = self.right_angle_history(0.0)
        _, xs = compton.thermal(0.0)
        energy, ii, iq, qi, qq, uu = compton.inverse(history, 0, 9.0, 0.6, xs, 127.0)
        self.assertAlmostEqual(1.0 / 9.0 - 1.0 / energy, 1.0 / compton.me)
        r = 9.0 / energy
        self.assertAlmostEqual(-qi / ii, 1.0 / (r + 1.0 / r - 1.0))
        self.assertAlmostEqual(iq, qi)
        self.assertAlmostEqual(qq, -qi)
        self.assertEqual(uu, 0.0)
        rejected = compton.inverse(history, 0, 110.0, 0.6, xs, 127.0)
        self.assertEqual(rejected, (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_cubic_interpolation(self):
        grid = np.arange(8, dtype=float) ** 3
        self.assertAlmostEqual(compton.val(grid, 3, 0.2), 3.2**3)


if __name__ == "__main__":
    unittest.main()
