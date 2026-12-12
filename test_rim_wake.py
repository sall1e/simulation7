import unittest

import numpy as np

from rim_wake import RimWake, RingKernel


class RimTests(unittest.TestCase):
    def test_uniform_release_and_no_penetration(self):
        wake = RimWake(nphi=24)
        self.assertEqual(wake.particles().shape, (0, 24, 3))
        theta = 2*np.pi*np.arange(24)/24
        expected = np.column_stack((np.zeros(24), .5*np.cos(theta), .5*np.sin(theta)))
        for step in range(1, 9):
            wake.advance()
            particles = wake.particles()
            self.assertEqual(len(particles), step)
            np.testing.assert_allclose(particles[-1], expected, atol=1e-14)
            self.assertLess(wake.gamma[-1], 0)
            ux, _ = wake.flow(np.zeros_like(wake.collocation), wake.collocation)
            np.testing.assert_allclose(ux, 0, atol=1e-11)
            force = np.dot(wake.pressure_front-wake.pressure_back, wake.pressure.areas)
            self.assertAlmostEqual(force/(.6125*np.pi/4), wake.cd, places=12)
        self.assertGreater(np.linalg.norm(particles[0]-expected), .01)

    def test_kernel_matches_individual_3d_vortons(self):
        count = 24
        theta = 2*np.pi*np.arange(count)/count
        radius, core = .5, .08
        zero = np.zeros_like(theta)
        pos = radius*np.column_stack((zero, np.cos(theta), np.sin(theta)))
        dl = radius*(2*np.pi/count)*np.column_stack((zero, -np.sin(theta), np.cos(theta)))
        targets = np.array([[.2, .45, 0], [-.32, .1, 0], [.3, 0, 0]])
        d = targets[:,None,:]-pos
        direct = (np.cross(dl, d)/(4*np.pi*(np.sum(d*d, axis=2)+core**2)**1.5)[:,:,None]).sum(axis=1)
        ux, ur = RingKernel(count).influence(targets[:,0], targets[:,1], 0., np.array([radius]), core)
        np.testing.assert_allclose(np.column_stack((ux, ur)), direct[:,:2], rtol=1e-5, atol=1e-7)
