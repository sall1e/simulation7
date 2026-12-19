import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from rim_wake import RimWake
from rim_pressure import FacePressure


class TandemTests(unittest.TestCase):
    def test_two_rims_share_one_flow_and_satisfy_both_wall_conditions(self):
        for angle, distance in [(0, 1.), (15, 1.35)]:
            with self.subTest(angle=angle):
                wake = RimWake(4, 8, distance=distance, tilt_deg=angle, backend="numpy")
                for _ in range(3):
                    wake.advance()
                rings = wake.particles()
                self.assertEqual(rings.shape, (6, 8, 3))
                np.testing.assert_allclose(rings[-2:].mean(axis=1),
                                           [[0, 0, 0], [distance, 0, 0]], atol=1e-14)
                np.testing.assert_allclose(rings[-1] - [distance, 0, 0], rings[-2], atol=1e-14)
                np.testing.assert_allclose(np.linalg.norm(rings[-2], axis=1), .5)
                np.testing.assert_allclose(wake.birth, [.1, .1, .2, .2, .3, .3])
                np.testing.assert_array_equal(wake.rim_disk, [1, 2, 1, 2, 1, 2])
                np.testing.assert_allclose(wake.gamma[-2:], -.1*wake.shed_head)
                self.assertTrue((wake.gamma < 0).all())
                normal = np.array([np.cos(np.radians(angle)), 0, -np.sin(np.radians(angle))])
                self.assertEqual(wake.disk.targets.shape, (2, 4, 8, 3))
                velocity = wake.flow3d(wake.to_world(wake.disk.targets))
                np.testing.assert_allclose(velocity @ normal, 0., atol=1e-11)

    def test_distance_affects_both_disks(self):
        near = RimWake(4, 8, distance=.65, backend="numpy")
        far = RimWake(4, 8, distance=10., backend="numpy")
        for wake in (near, far):
            for _ in range(4):
                wake.advance()
            self.assertEqual(len(wake.gamma), 8)
            self.assertAlmostEqual(wake.cd, sum(wake.cd_by_disk))
            self.assertAlmostEqual(wake.force_n, sum(wake.force_n_by_disk))
        self.assertTrue((abs(near.cd_by_disk-far.cd_by_disk) > 1e-4).all())
        self.assertNotAlmostEqual(near.gamma[-2], near.gamma[-1], places=8)

    def test_invalid_distance(self):
        for distance in [0, -1, np.inf, np.nan]:
            with self.subTest(distance=distance), self.assertRaisesRegex(ValueError, "distance"):
                RimWake(distance=distance, backend="numpy")

    def test_second_disk_stops_crossings_but_lets_rings_pass_around_rim(self):
        wake = RimWake(4, 8, distance=1., backend="numpy")
        wake.advance()
        wake.nodes[..., 1:] *= .75
        wake.nodes[0, :, 0] = .99
        trial = wake.nodes.copy()
        trial[0, :, 0] = 1.01
        trial[1, :, 0] = .98
        wake._enforce_wall(trial, wake.nodes)
        np.testing.assert_allclose(trial[..., 0], 1.)
        trial[0, :, 1:] *= 2
        trial[0, :, 0] = 1.01
        wake._enforce_wall(trial, wake.nodes)
        np.testing.assert_allclose(trial[0, :, 0], 1.01)

    def test_downstream_pressure_path_starts_behind_first_disk(self):
        for distance in [.08, 1.]:
            wake = RimWake(4, 8, distance=distance, backend="numpy")
            first, second = wake.pressures
            self.assertGreater(second.axis[0]+distance, 0)
            self.assertAlmostEqual(second.axis[0]+distance, first.trace_offset)
            self.assertLess(first.trace_offset, second.axis[-1]+distance)

    def test_wrapped_loop_can_occupy_both_sides_of_rear_disk(self):
        wake = RimWake(4, 8, distance=1., backend="numpy")
        wake.advance()
        # Both crossings of x=1 are outside the physical disk.
        wake.nodes[0] = [[.8, 0, 0], [.8, .7, 0], [1., .8, 0], [1.2, .7, 0],
                         [1.2, 0, 0], [1.2, -.7, 0], [1., -.8, 0], [.8, -.7, 0]]
        trial = wake.nodes.copy()
        wake._enforce_wall(trial, wake.nodes)
        np.testing.assert_allclose(trial, wake.nodes, atol=1e-14)

    def test_gap_pressure_uses_upstream_rear_gauge(self):
        p = FacePressure(4, nphi=8, axis_start=-.9)
        _, front, back, _ = p.update(lambda x: np.zeros_like(x)+[.2, 0., 0.], 0., .1, 1.,
                                     reference_pressure=-.15, wake_head_defect=.1)
        np.testing.assert_allclose(front, -.15*1.225)
        np.testing.assert_allclose(back, -.25*1.225)

    def test_reverse_flow_at_rear_rim_reverses_new_circulation(self):
        # An intense vortex in the gap produces backflow at the rear rim.
        wake = RimWake(4, 8, dt=.01, distance=1., backend="numpy")
        wake.advance()
        wake.nodes[0, :, 0] = .95
        wake.nodes[0, :, 1:] *= 1.2
        wake.gamma[0] = -.25
        wake.bound = wake.bound_solution(wake.nodes, wake.dt)
        wake._sources = wake.sources(wake.nodes, wake.bound, wake.dt)
        edge = wake.velocity(wake.rims, wake._sources, wake.dt, probe_core=wake.core)
        self.assertLess(edge[1, :, 0].max(), 0.)
        wake.advance()
        self.assertGreater(wake.gamma[-1], 0.)

    def test_default_pair_command_saves_separate_and_total_loads(self):
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "simulate_pair.py")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            subprocess.run(command + ["run", "--backend", "numpy", "--resolution", "4",
                                      "--nphi", "8", "--duration", ".3", "--frame-stride", "1",
                                      "--output", tmp], check=True)
            summary = json.loads((out/"summary.json").read_text())
            self.assertEqual(summary["released_particles"], 48)
            self.assertEqual(summary["config"]["distance_D"], 1.)
            self.assertNotIn("benchmark_CD", summary)
            self.assertEqual(len(summary["disks"]), 2)
            with np.load(out/"wake.npz", allow_pickle=False) as data:
                np.testing.assert_allclose(data["disk_centers_D"], [[0, 0, 0], [1, 0, 0]])
                self.assertEqual(data["rim_disk"].shape, data["rim_birth"].shape)
                np.testing.assert_array_equal(data["rim_disk"][-1], [1, 2, 1, 2, 1, 2])
                np.testing.assert_allclose(data["rim_gamma"][-1], -.1*data["shed_head"][1:].ravel())
                jump = data["pressure_front_map_pa"] - data["pressure_back_map_pa"]
                self.assertEqual(jump.shape, (4, 2, 4, 8))
                forces = jump.mean(axis=-1) @ (np.pi*np.diff(np.linspace(0, .5, 5)**2))
                np.testing.assert_allclose(forces, data["force_n_by_disk"], atol=1e-13)
                np.testing.assert_allclose(forces.sum(axis=1), data["force_n"])
                np.testing.assert_allclose(data["cd_by_disk"].sum(axis=1), data["cd"])
                self.assertAlmostEqual(float(data["cd_mean"]), summary["mean_CD_p"])
                self.assertTrue(np.isfinite(data["mean_u"]).all())
            for name, length in [("pressure.csv", 8), ("pressure_map.csv", 64)]:
                table = np.genfromtxt(out/name, delimiter=",", names=True)
                self.assertEqual(len(table), length)
                np.testing.assert_array_equal(np.unique(table["disk"]), [1, 2])
            subprocess.run(command + ["gif", str(out/"wake.npz")], check=True)
            for name in ["wake.gif", "pressure.png", "mean_wake.png", "drag.csv"]:
                self.assertGreater((out/name).stat().st_size, 0)

    def test_live_view_draws_two_centers_and_both_new_rings(self):
        import matplotlib
        matplotlib.use("Agg")
        from wake_plot import live_mesh, plt
        try:
            live_mesh(4, .2, .1, nphi=8, backend="numpy", distance=1.75, tilt_deg=15.)
            wake, section = plt.gcf().axes[:2]
            centers = [line.get_xdata().mean() for line in section.lines]
            np.testing.assert_allclose(centers, [0., 1.75], atol=1e-12)
            self.assertGreaterEqual(wake.get_xlim()[1], 1.75+4.5)
            self.assertEqual(len(wake.collections[-1].get_offsets()), 16)
        finally:
            plt.close("all")
