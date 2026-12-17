"""Checks of local elastic reflection and its coupling to Kerr rays."""

import unittest

import numpy as np

from kerrwind.geodesic import observe
from kerrwind.rays import direct_source, isco_radius, ray
from kerrwind.reflection import returned_source
from kerrwind.slab import response


def _outgoing_tensor(matrix, kernel):
    """Apply the six transfer coefficients to an incident Cartesian tensor."""
    a = (matrix[0, 0] + matrix[1, 1]) / 2
    b = matrix[2, 2]
    t = kernel[..., 0] * a + kernel[..., 1] * b
    z = kernel[..., 2] * a + kernel[..., 3] * b
    m1, m2 = kernel[..., 4], kernel[..., 5]
    h = m2 * (matrix[0, 0] - matrix[1, 1]) / 2
    xy, xz, yz = m2 * matrix[0, 1], m1 * matrix[0, 2], m1 * matrix[1, 2]
    return np.stack((t + h, xy, xz, xy, t - h, yz, xz, yz, z), axis=-1).reshape(
        *kernel.shape[:-1], 3, 3
    )


class SlabTests(unittest.TestCase):
    def setUp(self):
        x, weights = np.polynomial.legendre.leggauss(16)
        self.mu = (x + 1.0) / 2
        self.weights = weights / 2

    def test_unpolarized_isotropic_radiance(self):
        mu = self.mu
        kernel = response(mu, self.weights, mu)
        # Azimuth integral of (1 - nn^T)/2 for unit incident radiance.
        a = np.pi * (1 + mu**2) / 2
        b = np.pi * (1 - mu**2)
        for j in (0, 2):
            out = kernel[:, :, j] @ a + kernel[:, :, j + 1] @ b
            np.testing.assert_allclose(out, 0.5, atol=1e-12, rtol=0)

    def test_polarized_beams_conserve_local_energy(self):
        mu, w = self.mu, self.weights
        kernel = response(mu, w, mu, omega=1.0)
        phi = 2 * np.pi * np.arange(8) / 8
        sine = np.sqrt(1 - mu**2)
        n = np.stack(
            np.broadcast_arrays(
                sine[:, None] * np.cos(phi), sine[:, None] * np.sin(phi), mu[:, None]
            ),
            axis=-1,
        )
        transverse = np.eye(3) - n[..., None] * n[..., None, :]
        for i in (0, 5, 10, 15):
            for angle in (0.0, 0.37, np.pi / 2):
                with self.subTest(index=i, angle=angle):
                    # Electric vector normal to the incident ray (sin, 0, -mu).
                    e = np.array([mu[i] * np.cos(angle), np.sin(angle), sine[i] * np.cos(angle)])
                    reflected = _outgoing_tensor(np.outer(e, e), kernel[:, i])
                    projected = transverse @ reflected[:, None] @ transverse
                    self.assertGreaterEqual(np.linalg.eigvalsh(projected).min(), -1e-12)
                    radiance = np.trace(projected, axis1=-2, axis2=-1).mean(axis=1)
                    outgoing = 2 * np.pi * ((w * mu) @ radiance)
                    self.assertAlmostEqual(outgoing / (mu[i] * w[i]), 1.0, places=10)

                    # Exchange incident and outgoing rays and analyzers.
                    j = len(mu) // 2
                    h = np.cross(n[j, 1], [0.2, 0.9, -0.16])
                    h /= np.linalg.norm(h)
                    reverse = _outgoing_tensor(np.outer(h, h), kernel[i, j])
                    self.assertAlmostEqual(
                        h @ reflected[j] @ h / (w[i] * mu[i]),
                        e @ reverse @ e / (w[j] * mu[j]),
                        places=10,
                    )

    def test_absorbing_and_single_interaction_limits(self):
        mu, w = self.mu, self.weights
        out = np.array([0.0, 0.014, 0.27, 0.67, 1.0])
        np.testing.assert_array_equal(response(mu, w, out, omega=0), 0)
        omega = 1e-7
        kernel = response(mu, w, out, omega=omega) / omega
        leading = (3 / (8 * np.pi)) * w * mu / (out[:, None] + mu)
        expected = leading[..., None] * [1, 0, 0, 1, 1, 1]
        self.assertLess(np.max(abs(kernel - expected)) / leading.max(), 2e-7)


class ReturnTests(unittest.TestCase):
    def test_sky_stokes_convention(self):
        spin = 0.99
        cosine = 0.4
        sine = np.sqrt(1 - cosine**2)
        for x, y in [(4.0, 4.0), (-8.0, 3.0), (-10.0, -3.0)]:
            args = (spin, isco_radius(spin), cosine, sine, x, y, 1000.0, 0.04)
            r, g, n, first, second, residual = observe(*args)
            radius, shift, mu, q, u, _ = ray(*args)
            self.assertGreater(r, 0)
            self.assertAlmostEqual(r, radius, places=9)
            self.assertAlmostEqual(g, shift, places=9)
            self.assertLess(residual, 1e-6)
            e = np.array([n[1], -n[0], 0.0])
            e /= np.linalg.norm(e)
            p = 0.1171 * (1 - mu) / (1 + 3.582 * mu)
            projected = p * (e @ first + 1j * (e @ second)) ** 2
            self.assertLess(abs(projected - complex(q, u)), 1e-7)

    def test_additive_source_on_custom_grid(self):
        z, u, direct = direct_source(nu=8, nr=32, nphi=64, nt=128, nz=65)
        returned = returned_source(z, u, resolution="quick")
        self.assertEqual(returned.shape, direct.shape)
        self.assertEqual(returned.shape, (9, 3, 65))
        self.assertTrue(np.any(returned[:, 1:] != 0))
        for source in (returned, direct + returned):
            self.assertTrue(np.all(np.isfinite(source)))
            self.assertTrue(np.all(source[:, 0] > 0))
            self.assertTrue(np.all(np.hypot(source[:, 1], source[:, 2]) <= source[:, 0]))

    def test_invalid_inputs(self):
        for z, u in [([0.0], [0.5]), ([1.0], [1.1]), ([], [0.5]), ([np.nan], [0.5])]:
            with self.assertRaises(ValueError):
                returned_source(z, u)
        with self.assertRaises(ValueError):
            returned_source([1.0], [0.5], resolution="invalid")


if __name__ == "__main__":
    unittest.main()
