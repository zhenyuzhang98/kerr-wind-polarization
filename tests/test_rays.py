"""Disk limits, independent ray checks and a small photon spectrum."""

import unittest

import numpy as np

from kerrwind.disk import isco_radius, nt_flux_profile, scattering_atmosphere
from kerrwind.rays import direct_source, ray
from kerrwind.reference import trace_ray


class DiskTests(unittest.TestCase):
    def test_isco_and_flux(self):
        self.assertAlmostEqual(isco_radius(0.0), 6.0)
        self.assertLess(isco_radius(0.9), 6.0)
        self.assertGreater(isco_radius(-0.9), 6.0)
        flux = nt_flux_profile([4.0, 6.0, 9.0, 1e8], 0.0)
        np.testing.assert_array_equal(flux[:2], [0.0, 0.0])
        self.assertGreater(flux[2], 0.0)
        self.assertAlmostEqual(flux[3] * 1e24, 1.5, delta=1e-3)

    def test_atmosphere_normalization(self):
        mu, weights = np.polynomial.legendre.leggauss(8)
        mu = 0.5 * (1.0 + mu)
        _, limb = scattering_atmosphere(mu)
        self.assertAlmostEqual(weights @ (mu * limb), 1.0)
        p, _ = scattering_atmosphere([0.0, 1.0])
        np.testing.assert_allclose(p, [0.1171, 0.0])

    def test_bad_inputs(self):
        for args in ({"spin": 1.0}, {"nu": 0}, {"nphi": 4}, {"nt": 1.5}, {"nz": 0}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                direct_source(**args)


class RayTests(unittest.TestCase):
    def test_rays_against_adaptive_integrator(self):
        # The adaptive solution reconstructs a normalized local tetrad.
        # It reports the polarization phase in the horizontal screen basis.
        hits = 0
        misses = 0
        for spin in (0.9, 0.99):
            for angle in (47.5, 75.0, 86.0):
                b = np.cos(np.deg2rad(angle))
                s = np.sin(np.deg2rad(angle))
                for x, y in ((-5.0, 2.0), (7.0, -3.0), (-3.0, -0.4), (1.0, -1.0)):
                    with self.subTest(spin=spin, angle=angle, x=x, y=y):
                        ref = trace_ray(spin, angle, x, y, rtol=1e-10)
                        r, g, mu, q, u, count = ray(
                            spin, isco_radius(spin), b, s, x, y, 1000.0, 0.06
                        )
                        self.assertEqual(bool(r), ref is not None)
                        if ref is None:
                            misses += 1
                            continue
                        hits += 1
                        self.assertEqual(count, ref["crossings_before_hit"])
                        np.testing.assert_allclose((r, g), (ref["r"], ref["redshift"]), rtol=1e-4)
                        self.assertAlmostEqual(mu, ref["mu_em"], delta=1e-4)
                        degree, _ = scattering_atmosphere(ref["mu_em"])
                        self.assertLess(abs(complex(q, u) + degree * ref["pol_phase"]), 1e-4)
        self.assertGreater(hits, 0)
        self.assertGreater(misses, 0)

    def test_direct_source(self):
        z, u, Y = direct_source(nu=8, nr=16, nphi=32, nt=128, nz=101)
        np.testing.assert_allclose(z, np.linspace(0.001, 42.0, 101))
        np.testing.assert_allclose(u[:-1], (np.arange(8) + 0.5) / 8)
        self.assertAlmostEqual(u[-1], np.cos(np.deg2rad(75.0)))
        self.assertEqual(Y.shape, (9, 3, 101))
        self.assertTrue(np.isfinite(Y).all())
        intensity, q, v = Y.transpose(1, 0, 2)
        self.assertTrue((intensity > 0).all())
        self.assertTrue((np.diff(intensity, axis=-1) < 0).all())
        degree = np.hypot(q, v) / intensity
        self.assertGreater(degree.max(), 0.0)
        self.assertLessEqual(degree.max(), 0.1171 + 1e-12)


if __name__ == "__main__":
    unittest.main()
