import unittest

import numpy as np

from av3.functions import PROBLEMS, grid_reference, rastrigin_pi


class TestFunctions(unittest.TestCase):
    def test_known_minima(self):
        for key in ("f1", "f3", "f4"):
            self.assertAlmostEqual(PROBLEMS[key](np.array([0.0, 0.0])), 0.0, places=12, msg=key)

    def test_f2_peak(self):
        expected = np.exp(-(1.7 ** 2 + 1.7 ** 2)) + 2.0
        self.assertAlmostEqual(PROBLEMS["f2"](np.array([1.7, 1.7])), expected, places=12)

    def test_f6_identity(self):
        # sin(4πx + π) = -sin(4πx)  =>  f6 = x1 sin(4πx1) + x2 sin(4πx2) + 1
        rng = np.random.default_rng(0)
        for x1, x2 in rng.uniform(-1, 3, size=(20, 2)):
            alt = x1 * np.sin(4 * np.pi * x1) + x2 * np.sin(4 * np.pi * x2) + 1
            self.assertAlmostEqual(PROBLEMS["f6"](np.array([x1, x2])), alt, places=10)

    def test_vectorized_matches_scalar(self):
        rng = np.random.default_rng(1)
        for p in PROBLEMS.values():
            X = rng.uniform(p.lb, p.ub, size=(10, 2))
            vec = p.func(X[:, 0], X[:, 1])
            scal = [p(x) for x in X]
            np.testing.assert_allclose(vec, scal)

    def test_grid_references(self):
        f2, _ = grid_reference("f2")
        f5, x5 = grid_reference("f5")
        f6, x6 = grid_reference("f6")
        self.assertAlmostEqual(f2, 2.0031, places=3)
        self.assertAlmostEqual(f5, 2.0005, places=3)
        self.assertAlmostEqual(f6, 6.2524, places=3)
        np.testing.assert_allclose(x5, [0.015, 1.0], atol=0.01)
        np.testing.assert_allclose(x6, [2.627, 2.627], atol=0.01)

    def test_rastrigin_pi(self):
        self.assertEqual(rastrigin_pi(np.zeros(50)), 0.0)
        pop = np.random.default_rng(2).uniform(-5.12, 5.12, size=(7, 50))
        out = rastrigin_pi(pop)
        self.assertEqual(out.shape, (7,))
        self.assertAlmostEqual(out[3], rastrigin_pi(pop[3]))
        self.assertTrue(np.all(out >= 0))


if __name__ == "__main__":
    unittest.main()
