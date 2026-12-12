import unittest

import numpy as np

from vortex_mesh import MeshWake, deposit


class MeshTests(unittest.TestCase):
    def test_displaced_particle_conserves_strength_and_centroid(self):
        omega = np.zeros((3, 9, 2, 2), dtype=np.float32)
        omega[1, 4, 0, 0] = 2
        for distance in (-0.3, 0.25):
            c = np.full((9, 2, 2), distance, dtype=np.float32)
            new = deposit(omega, c, 0)
            weights = new[1, :, 0, 0]
            self.assertAlmostEqual(weights.sum(), 2, places=6)
            self.assertAlmostEqual(float(weights @ np.arange(9))/2, 4+distance, places=6)

    def test_disk_constraint_and_positive_reaction(self):
        sim = MeshWake(resolution=6)
        sim.omega.fill(0)
        velocity, omega, jump = sim.field(2.0)
        self.assertGreater(jump.sum(), 0)
        self.assertLess(np.max(abs(velocity[0, sim.disk_x][sim.mask])), 2e-5)
        self.assertGreater(np.linalg.norm(omega), 0.1)
        self.assertAlmostEqual(float(velocity[0].mean()), 1.0, places=5)

    def test_quiescent_flow(self):
        sim = MeshWake(resolution=6)
        sim.omega.fill(0)
        u, omega, jump = sim.field(0)
        np.testing.assert_array_equal(u, 0)
        np.testing.assert_array_equal(jump, 0)
        sim.transport(u, omega, 0)
        np.testing.assert_array_equal(sim.omega, 0)


if __name__ == "__main__":
    unittest.main()
