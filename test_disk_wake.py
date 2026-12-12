import unittest

import numpy as np

from disk_wake import (Config, Wake, area_vectors, induction, loop_impulse,
                       match_area, redistribute, ring_nodes, velocity, wall_clearance)
from wake_metrics import dimensional_load, measurements


class VortonTests(unittest.TestCase):
    def test_reference_load_in_si(self):
        # If the force coefficient equals the benchmark, F/A must equal q C_D.
        load = dimensional_load(1.17*np.pi/8, 1.17)
        self.assertAlmostEqual(load["projected_area_m2"], np.pi/4)
        self.assertAlmostEqual(load["dynamic_pressure_pa"], 0.6125)
        self.assertAlmostEqual(load["mean_drag_n"], 0.716625*np.pi/4)
        self.assertAlmostEqual(load["mean_pressure_jump_pa"], 0.716625)
        self.assertAlmostEqual(load["pressure_jump_difference_pa"], 0)

    def test_ring_velocity_and_impulse(self):
        # A unit-circulation loop with its normal pointing downstream.
        loop = ring_nodes(0.5, 256)[None]
        targets = np.array([[0.0, 0., 0.], [1.0, 0., 0.]])
        model = Wake(Config(nphi=16))
        points, strengths = model.free_sources(loop, np.ones(1))
        u = velocity(targets, points, strengths, 0.08)
        expected = 0.5**2 / (2 * (0.5**2 + targets[:, 0]**2 + 0.08**2)**1.5)
        np.testing.assert_allclose(u[:, 0], expected, rtol=2e-4)
        np.testing.assert_allclose(u[:, 1:], 0, atol=1e-13)
        polygon_area = 256*0.5**2*np.sin(2*np.pi/256)/2
        self.assertAlmostEqual(loop_impulse(loop, np.ones(1)), polygon_area, places=13)

    def test_disk_boundary_and_rim_after_advection(self):
        wake = Wake(Config())
        wake.advance()
        u = wake.flow(wake.disk.targets)
        self.assertLess(np.max(np.abs(u[:, 0])), 1e-10)
        self.assertEqual(len(wake.gamma), 2)
        self.assertLess(wake.gamma[-1], 0)
        self.assertGreater(wake.nodes[0, :, 0].mean(), 0)

    def test_interpolated_width_and_closure(self):
        x = np.linspace(0, 4, 41)
        y = np.linspace(-2, 2, 81)
        u = 1 - (2 - 0.4 * x[None, :]) * np.maximum(0, 1-abs(y[:, None]))
        stats = measurements(x, y, u)
        self.assertAlmostEqual(stats["recirculation_length_D"], 2.5)
        self.assertAlmostEqual(stats["stations"]["3"]["half_deficit_full_width_D"], 1)

    def test_free_loops_exchange_equal_and_opposite_impulse(self):
        first = ring_nodes(0.5, 20)
        second = first[:, [1, 2, 0]] * 0.7 + [0.2, 0.05, 0.1]
        loops = np.array([first, second])
        gamma = np.array([-0.2, 0.1])
        points, moments = Wake.free_sources(loops, gamma)
        edges = (np.roll(loops, -1, axis=1)-loops).reshape(-1, 3)
        _, rates = induction(points, points, moments, 0.08, edges)
        impulses = rates.reshape(loops.shape).sum(axis=1)*gamma[:, None]
        self.assertGreater(np.linalg.norm(impulses[0]), 1e-3)
        np.testing.assert_allclose(impulses.sum(axis=0), 0, atol=1e-14)
        desired = area_vectors(loops) + 0.1*rates.reshape(loops.shape).sum(axis=1)
        updated = match_area(redistribute(loops), desired)
        np.testing.assert_allclose(area_vectors(updated), desired, atol=1e-11)

    def test_wake_without_a_resolved_closure(self):
        x = np.arange(5)/4
        y = np.linspace(-1, 1, 5)
        for speed in (-0.2, 1.0):
            stats = measurements(x, y, np.full((5, 5), speed))
            self.assertIsNone(stats["recirculation_length_D"])
            self.assertIsNone(stats["stations"]["1"]["half_deficit_full_width_D"])

    def test_wall_intersection_between_vertices(self):
        # Both endpoints of the first chord are outside the projected disk.
        a = np.array([[-0.3, -1., 0.], [0.3, 1., 0.], [0.3, 0., 1.]])
        loops = np.array([a, a + [0, 3, 0]])
        before = area_vectors(loops)
        shifts = wall_clearance(loops, 0.02)
        np.testing.assert_allclose(shifts, [0.17, 0], atol=1e-14)
        np.testing.assert_allclose(area_vectors(loops), before, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "increase nphi"):
            Config(radial=8, nphi=8)


if __name__ == "__main__":
    unittest.main()
