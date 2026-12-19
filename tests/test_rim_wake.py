import unittest

import numpy as np

from disk_wake import area_vectors, velocity
from rim_induction import select_velocity
from rim_wake import RimWake, RingKernel


class RimTests(unittest.TestCase):
    def test_tilted_disk_release_and_no_penetration(self):
        wake = RimWake(4, 12, perturbation=0, backend="numpy", tilt_deg=15)
        angle = np.deg2rad(15)
        sine, cosine = np.sin(angle), np.cos(angle)
        normal = np.array([cosine, 0, -sine])
        np.testing.assert_array_equal(wake.stream(2.), [1., 0., 0.])
        for _ in range(5):
            wake.advance()
        newest = wake.particles()[-1]
        np.testing.assert_allclose(newest[3], .5*np.array([sine, 0, cosine]), atol=1e-14)
        np.testing.assert_allclose(newest[9], -.5*np.array([sine, 0, cosine]), atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(newest, axis=-1), .5, atol=1e-14)
        self.assertGreater((wake.particles()[:-1] @ normal).max(), 1e-5)
        self.assertGreaterEqual((wake.particles() @ normal).min(), -1e-14)
        targets = wake.to_world(wake.disk.targets)
        np.testing.assert_allclose(wake.flow3d(targets) @ normal, 0., atol=1e-11)
        self.assertGreater(np.ptp(wake.front_map, axis=1).max(), 1e-5)
        jump = (wake.pressure_front-wake.pressure_back) @ wake.pressure.areas
        self.assertAlmostEqual(wake.force_n, jump*cosine)
        self.assertAlmostEqual(wake.cd, wake.force_n/(.6125*np.pi/4))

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
            self.assertAlmostEqual(wake.gamma[-1], -wake.dt*wake.shed_head)
            ux, _ = wake.flow(np.zeros_like(wake.collocation), wake.collocation)
            np.testing.assert_allclose(ux, 0, atol=1e-11)
            force = np.dot(wake.pressure_front-wake.pressure_back, wake.pressure.areas)
            self.assertAlmostEqual(force/(.6125*np.pi/4), wake.cd, places=12)
        self.assertGreater(np.linalg.norm(particles[0]-expected), .01)

    def test_unperturbed_axial_flow_preserves_symmetry(self):
        wake = RimWake(4, 12, backend="numpy")
        self.assertEqual(wake.perturbation, 0.)
        for _ in range(5):
            wake.advance()
        np.testing.assert_allclose(np.exp(1j*(wake.theta-wake.phi)), 1., atol=1e-12)
        np.testing.assert_allclose(np.ptp(wake.nodes[..., 0], axis=1), 0., atol=1e-12)
        np.testing.assert_allclose(np.ptp(wake.front_map, axis=1), 0., atol=1e-12)

    def test_wake_itself_advects_particles_in_azimuth_after_startup(self):
        wake = RimWake(5, 12, perturbation=.002)
        for _ in range(20):
            wake.advance()
        np.testing.assert_array_equal(wake.stream(2.), [1., 0., 0.])
        old = wake.theta
        gamma = wake.gamma.copy()
        wake.advance()
        self.assertEqual(wake.remesh_count, 0)
        turn = np.angle(np.exp(1j*(wake.theta[:-1]-old)))
        self.assertGreater(np.ptp(turn[4]), 1e-4)
        self.assertGreater(np.ptp(wake.nodes[4, :, 0]), .001)
        self.assertGreater(np.ptp(wake.front_map, axis=1).max(), 1e-5)
        np.testing.assert_array_equal(wake.gamma[:-1], gamma)
        np.testing.assert_allclose(wake.flow3d(wake.disk.targets)[..., 0], 0., atol=1e-11)
        u, v = wake.flow_plane([.2, .6], [-.4, .4])
        self.assertGreater(np.max(abs(u[0]-u[1])), 1e-5)
        self.assertGreater(np.max(abs(v[0]+v[1])), 1e-5)

    def test_tilting_stretching_and_conservative_remeshing(self):
        wake = RimWake(4, 16, backend="numpy")
        wake.advance()
        wake.gamma[:] = -.2
        np.testing.assert_allclose(wake.moments(wake.nodes)[0, :, 0], 0.)
        self.assertAlmostEqual(wake._impulse(wake.nodes, wake.moments(wake.nodes)),
                               -.2*np.pi*.5**2)
        wake.nodes[0, 2] += [.4, .12, .02]
        moments = wake.moments(wake.nodes)
        self.assertGreater(abs(moments[..., 0]).max(), .03)
        np.testing.assert_allclose(moments.sum(axis=1), 0., atol=1e-14)
        p, m, c = wake.free_sources(wake.nodes, wake.dt)
        self.assertGreater(len(p), wake.nphi)
        self.assertEqual(len(c), len(p))
        np.testing.assert_allclose(m.sum(axis=0), 0., atol=1e-14)
        self.assertAlmostEqual(wake._impulse(p, m), wake._impulse(wake.nodes, moments))
        area = area_vectors(wake.nodes)
        wake._remesh(wake.dt)
        self.assertTrue(wake.remeshed[0])
        self.assertEqual(wake.nodes.shape, (1, 16, 3))
        np.testing.assert_allclose(area_vectors(wake.nodes), area, atol=1e-11)

    def test_induction_matches_vector_biot_savart(self):
        rng = np.random.default_rng(7)
        p, m, q = rng.normal(size=(3, 37, 3))
        core = np.linspace(.01, .18, len(p))
        d = q[:, None]-p
        expected = np.sum(np.cross(m, d)/(np.sum(d*d, axis=-1)+core**2)[..., None]**1.5,
                          axis=1)/(4*np.pi)
        for induce in (velocity, select_velocity("auto")[1]):
            np.testing.assert_allclose(induce(q, p, m, core), expected, atol=2e-13)

    def test_wall_correction_is_local_to_intersecting_lines_and_preserves_area(self):
        wake = RimWake(4, 8, backend="numpy")
        nodes = np.stack((wake.rim*.8, wake.rim*1.4))
        nodes[:, :, 0] = .01
        nodes[:, 0, 0] = -.01
        before = nodes.copy()
        wake._enforce_wall(nodes)
        self.assertEqual(wake.wall_shifts, 1)
        self.assertAlmostEqual(wake.max_wall_shift, .01)
        self.assertAlmostEqual(nodes[0, :, 0].min(), 0.)
        np.testing.assert_array_equal(nodes[1], before[1])
        np.testing.assert_allclose(area_vectors(nodes), area_vectors(before), atol=1e-14)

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
