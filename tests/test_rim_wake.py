import unittest

import numpy as np

from disk_wake import velocity
from rim_induction import select_velocity
from rim_wake import RimWake, RingKernel


class RimTests(unittest.TestCase):
    def test_tilted_disk_release_and_no_penetration(self):
        wake = RimWake(4, 12, dt=.1, perturbation=0, backend="numpy", tilt_deg=15)
        angle = np.deg2rad(15)
        sine, cosine = np.sin(angle), np.cos(angle)
        normal = np.array([cosine, 0, -sine])
        np.testing.assert_array_equal(wake.stream(2.), [1., 0., 0.])
        for _ in range(5):
            wake.advance()
        newest = wake.particles()[-wake.nphi:]
        np.testing.assert_allclose(newest[3], .5*np.array([sine, 0, cosine]), atol=1e-14)
        np.testing.assert_allclose(newest[9], -.5*np.array([sine, 0, cosine]), atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(newest, axis=-1), .5, atol=1e-14)
        self.assertGreater((wake.particles()[:-wake.nphi] @ normal).max(), 1e-5)
        self.assertGreaterEqual((wake.particles() @ normal).min(), -1e-14)
        targets = wake.to_world(wake.disk.targets)
        np.testing.assert_allclose(wake.flow3d(targets) @ normal, 0., atol=1e-11)
        self.assertGreater(np.ptp(wake.front_map, axis=1).max(), 1e-5)
        jump = (wake.pressure_front-wake.pressure_back) @ wake.pressure.areas
        self.assertAlmostEqual(wake.force_n, jump*cosine)
        self.assertAlmostEqual(wake.cd, wake.force_n/(.6125*np.pi/4))

    def test_uniform_release_and_no_penetration(self):
        wake = RimWake(nphi=24, dt=.1)
        self.assertEqual(wake.particles().shape, (0, 3))
        theta = 2*np.pi*np.arange(24)/24
        expected = np.column_stack((np.zeros(24), .5*np.cos(theta), .5*np.sin(theta)))
        for step in range(1, 9):
            wake.advance()
            particles = wake.particles()
            self.assertEqual(len(particles), step*24)
            np.testing.assert_allclose(particles[-24:], expected, atol=1e-14)
            self.assertLess(wake.gamma[-1], 0)
            self.assertAlmostEqual(wake.gamma[-1], -wake.dt*wake.shed_head)
            ux, _ = wake.flow(np.zeros_like(wake.collocation), wake.collocation)
            np.testing.assert_allclose(ux, 0, atol=1e-11)
            force = np.dot(wake.pressure_front-wake.pressure_back, wake.pressure.areas)
            self.assertAlmostEqual(force/(.6125*np.pi/4), wake.cd, places=12)
        self.assertGreater(np.linalg.norm(particles[:24]-expected), .01)

    def test_unperturbed_axial_flow_preserves_symmetry(self):
        wake = RimWake(4, 12, backend="numpy")
        self.assertEqual(wake.perturbation, 0.)
        for _ in range(5):
            wake.advance()
        np.testing.assert_allclose(np.exp(1j*(wake.theta-wake.phi[wake.rim_index])), 1., atol=1e-12)
        np.testing.assert_allclose(np.ptp(wake.nodes[:, 0].reshape(-1, wake.nphi), axis=1), 0., atol=1e-12)
        np.testing.assert_allclose(np.ptp(wake.front_map, axis=1), 0., atol=1e-12)

    def test_wake_itself_advects_particles_in_azimuth_after_startup(self):
        wake = RimWake(5, 12, dt=.1, perturbation=.002)
        for _ in range(20):
            wake.advance()
        np.testing.assert_array_equal(wake.stream(2.), [1., 0., 0.])
        old = wake.theta
        gamma = wake.gamma.copy()
        wake.advance()
        turn = np.angle(np.exp(1j*(wake.theta[:-wake.nphi]-old)))
        self.assertGreater(np.ptp(turn[48:60]), 1e-4)
        self.assertGreater(np.ptp(wake.nodes[48:60, 0]), .001)
        self.assertGreater(np.ptp(wake.front_map, axis=1).max(), 1e-5)
        np.testing.assert_array_equal(wake.gamma[:-wake.nphi], gamma)
        np.testing.assert_allclose(wake.flow3d(wake.disk.targets)[..., 0], 0., atol=1e-11)
        u, v = wake.flow_plane([.2, .6], [-.4, .4])
        self.assertGreater(np.max(abs(u[0]-u[1])), 1e-5)
        self.assertGreater(np.max(abs(v[0]+v[1])), 1e-5)

    def test_local_shedding_and_independent_moments(self):
        wake = RimWake(4, 16, backend="numpy", tilt_deg=15)
        t = wake.dt
        edge = wake.velocity(wake.rim, wake.sources(wake.bound_solution(t), t),
                             t, probe_core=wake.core)
        radial = (edge*2*wake.rim).sum(axis=1)
        expected = -2*t*(edge[:, 0]**2+radial**2)
        wake.advance()
        self.assertGreater(np.ptp(wake.gamma), 0.)
        np.testing.assert_allclose(wake.gamma, expected)
        self.assertAlmostEqual(wake.gamma.mean(), -t*wake.shed_head)
        wake.gamma[:] = -.2
        moment = wake.moments()
        self.assertAlmostEqual(wake._impulse(wake.nodes, moment), -.2*np.pi*.5**2)
        wake.nodes[2] += [.4, .12, .02]
        p, m, c = wake.free_sources(t)
        self.assertEqual(len(p), wake.nphi)
        self.assertEqual(len(c), len(p))
        np.testing.assert_array_equal(m, moment)

    def test_forward_euler_uses_start_of_step_velocity(self):
        wake = RimWake(4, 8, backend="numpy", perturbation=.002)
        wake.advance()
        velocity = wake.convection(wake.nodes, wake._sources, wake.dt)
        expected = wake.nodes + wake.dt*velocity
        wake.advance()
        np.testing.assert_allclose(wake.nodes[:8], expected, atol=1e-14, rtol=0)

    def test_stretching_matches_derivative_of_full_transport_velocity(self):
        wake = RimWake(4, 12, dt=.05, distance=1., tilt_deg=15, backend="numpy")
        for _ in range(4):
            wake.advance()
        rng = np.random.default_rng(42)
        # Probe both inside the corrected rim layer and out in the wake.
        points = wake.nodes + rng.normal(size=wake.nodes.shape)*.06
        points[::3, 0] += .5
        dl = rng.normal(size=points.shape)
        t = wake.step*wake.dt
        h = 1.e-6
        plus = wake.convection(points+h*dl, wake._sources, t)
        minus = wake.convection(points-h*dl, wake._sources, t)
        u, rate = wake.convection(points, wake._sources, t, dl)
        np.testing.assert_allclose(u, wake.convection(points, wake._sources, t), atol=1e-13)
        np.testing.assert_allclose(rate, (plus-minus)/(2*h), atol=2e-8, rtol=2e-7)

    def test_moment_and_position_use_same_euler_step(self):
        for stretching in (True, False):
            wake = RimWake(4, 12, dt=.05, tilt_deg=15, backend="numpy", stretching=stretching)
            for _ in range(5):
                wake.advance()
            t = wake.step*wake.dt
            u, rate = wake.convection(wake.nodes, wake._sources, t, wake.dl)
            expected = wake.moments()
            if stretching:
                expected += wake.dt*wake.gamma[:, None]*rate
                self.assertGreater(np.max(abs(expected[:, 0])), 1e-14)
            positions = wake.nodes+wake.dt*u
            wake.advance()
            np.testing.assert_allclose(wake.nodes[:-12], positions, atol=1e-14)
            np.testing.assert_allclose(wake.moments()[:-12], expected, atol=1e-16)
            np.testing.assert_allclose(wake.dl[-12:], wake.rim_dl)
            if not stretching:
                self.assertAlmostEqual(wake.max_stretch_ratio(), 1.)

    def test_directional_derivative_matches_finite_differences(self):
        rng = np.random.default_rng(23)
        p, m, q, dl = rng.normal(size=(4, 37, 3))
        core = np.linspace(.01, .18, len(p))
        h = 1.e-6
        expected = (velocity(q+h*dl, p, m, core)-velocity(q-h*dl, p, m, core))/(2*h)
        for backend in ("numpy", "auto"):
            induce = select_velocity(backend)[1]
            u, rate = induce(q, p, m, core, directions=dl)
            np.testing.assert_allclose(u, velocity(q, p, m, core), atol=2e-13)
            np.testing.assert_allclose(rate, expected, atol=2e-8, rtol=2e-7)
            # A vorton cannot stretch itself along its own moment.
            _, self_rate = induce(p[:1], p[:1], m[:1], core[:1], directions=m[:1])
            np.testing.assert_allclose(self_rate, 0., atol=1e-10)

    def test_all_six_world_limits_remove_individual_vortons(self):
        wake = RimWake(4, 8, tilt_deg=15, bounds=(-1, 3, -2, 1, -1, 2), backend="numpy")
        wake.advance()
        points = wake.particles()
        for axis, (lo, hi) in enumerate(wake.bounds):
            points[2*axis:2*axis+2, axis] = [lo-.1, hi+.1]
        wake.nodes = wake.to_disk(points)
        wake.convection = lambda nodes, sources, t, dl: (np.zeros_like(nodes), np.zeros_like(dl))
        wake.advance()
        np.testing.assert_array_equal(wake.rim_index, np.r_[6, 7, np.arange(8)])
        np.testing.assert_allclose(wake.particles()[:2], points[6:], atol=1e-14)
        for field in (wake.nodes, wake.gamma, wake.dl, wake.birth, wake.rim_disk):
            self.assertEqual(len(field), 10)

    def test_invalid_view_bounds(self):
        for bounds in [(-1, 1, -2, 2, 1, -1), (-1, 1, -2, 2, -1, np.inf),
                       (-1, .9, -2, 2, -1, 1)]:
            with self.assertRaisesRegex(ValueError, "bounds"):
                RimWake(4, 8, distance=1., bounds=bounds, backend="numpy")

    def test_outlet_exports_one_vorton_in_world_coordinates(self):
        wake = RimWake(4, 8, backend="numpy", tilt_deg=15)
        wake.advance()
        points = wake.particles()
        points[2, 0] = wake.outlet+.1
        wake.nodes = wake.to_disk(points)
        wake.convection = lambda nodes, sources, t, dl: (np.zeros_like(nodes), .25*dl)
        impulse = wake._impulse(points[2], wake.to_world(wake.moments()[2]))*(1+.25*wake.dt)
        remaining = np.delete(wake.gamma, 2)
        wake.advance()
        self.assertEqual(len(wake.nodes), 15)
        np.testing.assert_allclose(wake.particles()[:7], np.delete(points, 2, axis=0), atol=1e-14)
        np.testing.assert_array_equal(wake.gamma[:7], remaining)
        np.testing.assert_array_equal(wake.rim_index[:7], [0, 1, 3, 4, 5, 6, 7])
        self.assertAlmostEqual(wake.exported_impulse, impulse)

    def test_induction_matches_vector_biot_savart(self):
        rng = np.random.default_rng(7)
        p, m, q = rng.normal(size=(3, 37, 3))
        core = np.linspace(.01, .18, len(p))
        d = q[:, None]-p
        expected = np.sum(np.cross(m, d)/(np.sum(d*d, axis=-1)+core**2)[..., None]**1.5,
                          axis=1)/(4*np.pi)
        for induce in (velocity, select_velocity("auto")[1]):
            np.testing.assert_allclose(induce(q, p, m, core), expected, atol=2e-13)

    def test_wall_correction_only_affects_crossing_particle(self):
        wake = RimWake(4, 8, backend="numpy")
        before = np.array([[.01, .4, 0], [.01, -.4, 0], [.01, .6, 0]])
        nodes = before.copy()
        nodes[[0, 2], 0] = -.01
        wake._enforce_wall(nodes, before)
        self.assertEqual(wake.wall_shifts, 1)
        self.assertAlmostEqual(wake.max_wall_shift, .01)
        np.testing.assert_allclose(nodes[:, 0], [0., .01, -.01])
        np.testing.assert_array_equal(nodes[:, 1:], before[:, 1:])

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
