import unittest

import numpy as np

from rim_pressure import FacePressure


class FacePressureTests(unittest.TestCase):
    def test_3d_gust_acceleration_is_removed_from_both_faces(self):
        model = FacePressure(8, nphi=15)
        for t in (0., .1, .2):
            stream = [t, -.3*t, .1*t]
            _, pf, pb, cd = model.update(lambda p: np.zeros_like(p)+stream,
                                          t, .1, t, transverse=stream[1:])
            np.testing.assert_allclose([pf, pb], 0., atol=1e-12)
            self.assertAlmostEqual(cd, 0.)

    def test_solid_rotation_raises_pressure_outward(self):
        model = FacePressure(12, nphi=16)
        omega = .75
        def swirl(points):
            x, y, z = points.T
            return np.column_stack((np.ones_like(x), -omega*z, omega*y))

        r, pf, pb, cd = model.update(swirl, 0., .1, 1.)
        expected = .5*model.density*(omega*r[:, None])**2
        np.testing.assert_allclose(pf, np.broadcast_to(expected, pf.shape), atol=1e-12)
        np.testing.assert_allclose(pb, pf, atol=1e-12)
        self.assertAlmostEqual(cd, 0.)

    def test_three_dimensional_strain_recovers_sector_pressures(self):
        model = FacePressure(8, nphi=17)
        # Potential flow phi = x + a*y + b*y*z. Its transverse velocity
        # changes direction around the disk and is nonzero on the axis.
        a, b = .2, .6
        def strain(points):
            x, y, z = points.T
            return np.column_stack((np.ones_like(x), a+b*z, b*y))

        r, pf, pb, cd = model.update(strain, 0., .1, 1.)
        z = r[:, None]*np.sin(model.phi)
        expected = -.5*model.density*(2*a*b*z+(b*r[:, None])**2)
        np.testing.assert_allclose(pf, expected, atol=1e-12)
        np.testing.assert_allclose(pb, expected, atol=1e-12)
        self.assertAlmostEqual(cd, 0.)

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
