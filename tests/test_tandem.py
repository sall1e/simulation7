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
                wake = RimWake(4, 8, dt=.1, distance=distance, tilt_deg=angle, backend="numpy")
                for _ in range(3):
                    wake.advance()
                points = wake.particles()
                self.assertEqual(points.shape, (48, 3))
                latest = points[-16:].reshape(2, 8, 3)
                np.testing.assert_allclose(latest.mean(axis=1),
                                           [[0, 0, 0], [distance, 0, 0]], atol=1e-14)
                np.testing.assert_allclose(latest[1] - [distance, 0, 0], latest[0], atol=1e-14)
                np.testing.assert_allclose(np.linalg.norm(latest[0], axis=1), .5)
                np.testing.assert_allclose(wake.birth, np.repeat([.1, .2, .3], 16))
                np.testing.assert_array_equal(wake.rim_disk, np.tile(np.repeat([1, 2], 8), 3))
                np.testing.assert_allclose(wake.gamma[-16:].reshape(2, 8).mean(axis=1),
                                           -.1*wake.shed_head)
                self.assertTrue((wake.gamma < 0).all())
                normal = np.array([np.cos(np.radians(angle)), 0, -np.sin(np.radians(angle))])
                self.assertEqual(wake.disk.targets.shape, (2, 4, 8, 3))
                velocity = wake.flow3d(wake.to_world(wake.disk.targets))
                np.testing.assert_allclose(velocity @ normal, 0., atol=1e-11)

    def test_distance_affects_both_disks(self):
        near = RimWake(4, 8, distance=.65, backend="numpy")
        far = RimWake(4, 8, distance=10., backend="numpy")
        for wake in (near, far):
            steps = round(.4/wake.dt)
            for _ in range(steps):
                wake.advance()
            self.assertEqual(len(wake.gamma), steps*2*wake.nphi)
            self.assertAlmostEqual(wake.cd, sum(wake.cd_by_disk))
            self.assertAlmostEqual(wake.force_n, sum(wake.force_n_by_disk))
        self.assertTrue((abs(near.cd_by_disk-far.cd_by_disk) > 1e-4).all())
        self.assertNotAlmostEqual(near.gamma[-9], near.gamma[-1], places=8)

    def test_invalid_distance(self):
        for distance in [0, -1, np.inf, np.nan]:
            with self.subTest(distance=distance), self.assertRaisesRegex(ValueError, "distance"):
                RimWake(distance=distance, backend="numpy")

    def test_second_disk_stops_crossings_but_lets_particles_pass_around_rim(self):
        wake = RimWake(4, 8, distance=1., backend="numpy")
        wake.advance()
        wake.nodes[..., 1:] *= .75
        wake.nodes[:8, 0] = .99
        trial = wake.nodes.copy()
        trial[:8, 0] = 1.01
        trial[8:, 0] = .98
        wake._enforce_wall(trial, wake.nodes)
        np.testing.assert_allclose(trial[..., 0], 1.)
        trial[:8, 1:] *= 2
        trial[:8, 0] = 1.01
        wake._enforce_wall(trial, wake.nodes)
        np.testing.assert_allclose(trial[:8, 0], 1.01)

    def test_downstream_pressure_path_starts_behind_first_disk(self):
        for distance in [.08, 1.]:
            wake = RimWake(4, 8, distance=distance, backend="numpy")
            first, second = wake.pressures
            self.assertGreater(second.axis[0]+distance, 0)
            self.assertAlmostEqual(second.axis[0]+distance, first.trace_offset)
            self.assertLess(first.trace_offset, second.axis[-1]+distance)

    def test_particles_can_occupy_both_sides_of_rear_disk(self):
        wake = RimWake(4, 8, distance=1., backend="numpy")
        wake.advance()
        wake.nodes[:2] = [[.8, 0, 0], [1.2, 0, 0]]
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
        wake.nodes[:8, 0] = .95
        wake.nodes[:8, 1:] *= 1.2
        wake.gamma[:8] = -.25
        wake.bound = wake.bound_solution(wake.dt)
        wake._sources = wake.sources(wake.bound, wake.dt)
        edge = wake.velocity(wake.rims, wake._sources, wake.dt, probe_core=wake.core)
        self.assertLess(edge[1, :, 0].max(), 0.)
        wake.advance()
        self.assertGreater(wake.gamma[-1], 0.)

    def test_default_pair_command_saves_separate_and_total_loads(self):
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "simulate_pair.py")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            subprocess.run(command + ["run", "--dt", ".1", "--backend", "numpy", "--resolution", "4",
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
                np.testing.assert_array_equal(data["rim_disk"][-1], np.tile(np.repeat([1, 2], 8), 3))
                np.testing.assert_allclose(data["rim_gamma"][-1],
                                           np.repeat(-.1*data["shed_head"][1:].ravel(), 8))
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

    def test_live_view_draws_two_centers_and_both_new_releases(self):
        import matplotlib
        matplotlib.use("Agg")
        from wake_plot import live_mesh, plt
        try:
            live_mesh(4, .2, .1, delta_tau=.1, nphi=8, backend="numpy", distance=1.75, tilt_deg=15.,
                      bounds=(-1, 7, -2, 3, -1, 1))
            wake, section = plt.gcf().axes[:2]
            labels = [text.get_text() for text in plt.gcf().texts]
            self.assertTrue(any(label.startswith("τ = 0.200 / 0.2") for label in labels))
            self.assertTrue(any(label.startswith("Mean since τ = 0.1") for label in labels))
            centers = [line.get_xdata().mean() for line in section.lines]
            np.testing.assert_allclose(centers, [0., 1.75], atol=1e-12)
            np.testing.assert_allclose([wake.get_xlim(), wake.get_ylim(), wake.get_zlim()],
                                       [[-1, 7], [-2, 3], [-1, 1]])
            self.assertFalse(wake.get_autoscale_on())
            self.assertEqual(len(wake.collections[-1].get_offsets()), 16)
        finally:
            plt.close("all")
