"""Integration checks on analytic angular and spectral distributions."""

import unittest
import numpy as np

from kerrwind import simulate
from kerrwind.transport import pars, shape


def field():
    z = np.linspace(0.001, 18.0, 1801)
    u = np.r_[(np.arange(10) + 0.5) / 10, np.cos(np.deg2rad(75.0))]
    stokes = np.zeros((len(u), 3, len(z)))
    stokes[:, 0] = (1 + u[:, None]) * np.exp(-z)
    stokes[:, 1] = -0.03 * stokes[:, 0]
    stokes[:, 2] = 0.02 * stokes[:, 0]
    return z, u, stokes


class WindTests(unittest.TestCase):
    def run_case(self, **kwargs):
        opts = dict(
            paths_per_batch=300, batches=3, width=32.0, tau75=0.45, frequencies=[0.0, 0.25, 0.8]
        )
        opts.update(kwargs)
        return simulate(field(), [1.0, 3.0, 5.0], [45.0, 75.0], **opts)

    def test_vacuum(self):
        s = self.run_case(tau75=0)
        np.testing.assert_array_equal(s.batches, 0)
        np.testing.assert_array_equal(s.intercepted, 0)
        np.testing.assert_allclose(s.polarization, np.hypot(0.03, 0.02))
        np.testing.assert_allclose(s.response[:, 0], np.repeat(s.direct[:, 0, :, None], 3, axis=-1))
        for se in s.endpoint_errors():
            np.testing.assert_allclose(se, 0.0)

    def test_elastic_limit(self):
        s = self.run_case(electron_temperature=None)
        g, t0 = pars(32.0, 0.45)
        z, u, Y = field()
        expected = np.average(-np.expm1(-t0 * shape(u[:-1], g)), weights=1 + u[:-1])
        np.testing.assert_allclose(s.intercepted, expected)
        # All angular bins share the same energy dependence.
        for a in (s.polarization, s.scattered_fraction):
            np.testing.assert_allclose(a[:, 0], a[:, -1], rtol=2.0e-8)
        for se in s.endpoint_errors():
            self.assertLess(se.max(), 1.0e-9)

    def test_timing_and_repeatability(self):
        s = self.run_case()
        no_timing = self.run_case(frequencies=())
        np.testing.assert_array_equal(s.batches, no_timing.batches)
        np.testing.assert_array_equal(s.diagnostics[:, 2:], 0)
        self.assertEqual(s.response.shape, (2, 2, 3, 3))
        np.testing.assert_allclose(s.response[:, 0, :, 0], s.total[:, 0], rtol=1.0e-12)
        self.assertTrue(
            np.all(np.abs(s.response[:, 0, :, 1:]) <= s.total[:, 0, :, None] * (1 + 1e-12))
        )
        np.testing.assert_allclose(s.band_response([[2, 1, 0], [0, 1, 2]])[:, 0, :, 0], 1)
        eps = 1.0e-4
        hi = self.run_case(temperature=np.exp(eps))
        lo = self.run_case(temperature=np.exp(-eps))
        fd = (hi.total[:, 0] - lo.total[:, 0]) / (2 * eps)
        np.testing.assert_allclose(s.response[:, 1, :, 0].real, fd, rtol=1.0e-5)
        for q in (s.scattered_fraction, s.polarization):
            self.assertTrue(np.all((q >= 0) & (q <= 1)))

    def test_invalid_parameters(self):
        for opts in [
            dict(paths_per_batch=303),
            dict(batches=1),
            dict(seed=-1),
            dict(temperature=-1),
            dict(tau75=-1),
            dict(electron_temperature=-1),
            dict(electron_temperature=40),
            dict(frequencies=[-1]),
        ]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.run_case(**opts)
        with self.assertRaises(ValueError):
            simulate(field(), [15.0, 2.0], [45.0])
        with self.assertRaises(ValueError):
            simulate(field(), [2.0, 4.0], [0.0])


if __name__ == "__main__":
    unittest.main()
