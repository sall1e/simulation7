import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


class RimRunTests(unittest.TestCase):
    def test_window_mean_interpolates_boundaries(self):
        from rim_run import window_mean
        times = np.array([0., .2, .7, 1.])
        values = np.stack((2 * times, 1 + 6 * times), axis=1)
        np.testing.assert_allclose(window_mean(times, values, .15, .85), [1, 4])

    def test_separate_reversed_intervals_include_unclosed_last_region(self):
        from wake_metrics import reversed_intervals
        x = np.arange(-1., 8.)
        axis = np.array([-1., 1., -1., 1., 1., -1., -1., 1., -1.])
        self.assertEqual(reversed_intervals(x, axis), [
            dict(start_D=.5, end_D=1.5, samples=1),
            dict(start_D=3.5, end_D=5.5, samples=2),
            dict(start_D=6.5, end_D=None, samples=1)])

    def test_run_archives_physical_particles_and_pressure(self):
        from rim_run import run_rim
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_rim(12, 16, .1, .3, .15, 2, out)
            summary = json.loads((out / "summary.json").read_text())
            with np.load(out / "wake.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(
                    np.isfinite(data["rim_points"][..., 0]).sum(axis=1),
                    np.rint(data["t"] / .1).astype(int) * 16)
                self.assertEqual(data["pressure_front_pa"].shape[0], 4)
                self.assertEqual(data["pressure_front_map_pa"].shape, (4, 12, 16))
                self.assertEqual(data["rim_birth"].shape, data["rim_gamma"].shape)
                self.assertEqual(data["rim_moments"].shape, data["rim_points"].shape)
                np.testing.assert_allclose(data["bounds_D"], [[-.75, 8], [-2, 2], [-2, 2]])
                np.testing.assert_allclose(data["bounds_D"], summary["config"]["bounds_D"])
                self.assertTrue(summary["config"]["stretching"])
                np.testing.assert_allclose(data["max_stretch_ratio"][:2], [0., 1.])
                self.assertAlmostEqual(float(data["max_stretch_ratio"].max()),
                                       summary["max_sampled_stretch_ratio"])
                magnitudes = np.linalg.norm(data["rim_moments"][-1], axis=1)
                np.testing.assert_allclose(magnitudes[-16:], abs(data["rim_gamma"][-1, -16:])*np.pi/16,
                                           rtol=1e-6)
                self.assertGreater(magnitudes[0], abs(data["rim_gamma"][-1, 0])*np.pi/16)
                np.testing.assert_allclose(data["rim_birth"][-1], np.repeat([.1, .2, .3], 16))
                np.testing.assert_allclose(data["rim_gamma"][-1], np.repeat(-.1*data["shed_head"][1:], 16))
                np.testing.assert_array_equal(data["rim_index"][-1], np.tile(np.arange(16), 3))
                areas = np.pi*np.diff(np.linspace(0, .5, 13)**2)/16
                jump = data["pressure_front_map_pa"]-data["pressure_back_map_pa"]
                np.testing.assert_allclose(jump.sum(axis=2) @ areas, data["force_n"], atol=1e-13)
                np.testing.assert_allclose(data["force_n"]/(.6125*np.pi/4), data["cd"], atol=1e-13)
                self.assertTrue(np.isfinite(data["mean_u"]).all())
                self.assertAlmostEqual(float(data["cd_mean"]), summary["mean_CD_p"])
            self.assertAlmostEqual(summary["mean_CD_p"] * .6125,
                                   summary["load_si"]["mean_pressure_jump_pa"])
            self.assertEqual(summary["released_particles"], 48)
            for filename in ("drag.csv", "pressure.csv", "pressure_map.csv", "pressure.png", "mean_wake.png"):
                self.assertGreater((out / filename).stat().st_size, 0)
