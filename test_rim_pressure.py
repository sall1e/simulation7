import unittest

import numpy as np

from rim_pressure import FacePressure


class FacePressureTests(unittest.TestCase):
    def test_uniform_accelerating_stream_has_zero_disturbance_pressure(self):
        model = FacePressure(10)
        for t in (0., .2, .4):
            def flow(x, r):
                return t + np.zeros_like(x + r), np.zeros_like(x + r)

            radii, front, back, cd = model.update(flow, t, .2, t)
            self.assertEqual(radii.shape, (10,))
            np.testing.assert_allclose(front, 0, atol=1e-12)
            np.testing.assert_allclose(back, 0, atol=1e-12)
            self.assertAlmostEqual(cd, 0, places=12)

    def test_potential_pressure_on_both_traces_and_area_force(self):
        # Harmonic axisymmetric potential phi=U*x + q/|x-source|,
        # with the singularity downstream of every integration path.
        model = FacePressure(20, trace_offset=.04)
        source, strength = 2., .8
        rho = 1.225
        def flow(x, r):
            dx = x-source
            cube = (dx**2 + r**2)**1.5
            return 1-strength*dx/cube, -strength*r/cube

        radii, front, back, cd = model.update(flow, 0., .1, 1.)
        for station, pressure in ((-.04, front), (.04, back)):
            u, v = flow(station, radii)
            expected = .5*rho*(1-u*u-v*v)
            np.testing.assert_allclose(pressure, expected, atol=3e-5)
        area = np.pi*np.diff(np.linspace(0, .5, 21)**2)
        self.assertAlmostEqual(cd, ((front-back) @ area)/(.5*rho*np.pi/4), places=12)

    def test_unsteady_axisymmetric_potential_recovers_time_derivative(self):
        model = FacePressure(20, trace_offset=.04)
        # An accelerating disturbance potential with a dipole at x=2.
        # The far-upstream unsteady truncation is O(1/R^2).
        for t in (0., .05):
            def flow(x, r):
                dx=x-2.
                d=dx*dx+r*r
                return 1+t*(d-3*dx*dx)/d**2.5, -3*t*dx*r/d**2.5

            radii, front, back, _ = model.update(flow, t, .05, 1.)
        for station, pressure in ((-.04, front), (.04, back)):
            u, v = flow(station, radii)
            phi_t=(station-2.)/((station-2.)**2+radii**2)**1.5
            expected=1.225*(.5*(1-u*u-v*v)-phi_t)
            np.testing.assert_allclose(pressure, expected, atol=.014)


if __name__ == "__main__":
    unittest.main()
