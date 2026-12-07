import unittest

import numpy as np

from av3.continuous_sa import simulated_annealing_continuous
from av3.functions import rastrigin_pi
from av3.real_ga import RealGAConfig, gaussian_mutation, run_real_ga, sbx_crossover


class TestSBX(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.p1 = rng.uniform(-5, 5, size=(40, 50))
        self.p2 = rng.uniform(-5, 5, size=(40, 50))

    def test_preserves_parent_mean(self):
        c1, c2 = sbx_crossover(self.p1, self.p2, eta=1.0, rng=np.random.default_rng(1), gene_prob=1.0)
        np.testing.assert_allclose(c1 + c2, self.p1 + self.p2)
        self.assertFalse(np.allclose(c1, self.p1))

    def test_no_crossover_copies_parents(self):
        c1, c2 = sbx_crossover(self.p1, self.p2, 1.0, np.random.default_rng(1), gene_prob=0.0)
        np.testing.assert_array_equal(c1, self.p1)
        np.testing.assert_array_equal(c2, self.p2)
        mask = np.zeros(40, bool)
        c1, c2 = sbx_crossover(self.p1, self.p2, 1.0, np.random.default_rng(1), gene_prob=1.0, pair_mask=mask)
        np.testing.assert_array_equal(c1, self.p1)


class TestMutation(unittest.TestCase):
    def test_rates(self):
        pop = np.zeros((10, 50))
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(gaussian_mutation(pop, 0.0, 1.0, rng), pop)
        self.assertTrue(np.all(gaussian_mutation(pop, 1.0, 1.0, rng) != 0))


class TestRealGA(unittest.TestCase):
    def test_run(self):
        cfg = RealGAConfig(pop_size=20, max_generations=50, mutation_sigma=1.0)
        res = run_real_ga(rastrigin_pi, 50, -5.12, 5.12, cfg, np.random.default_rng(0))
        self.assertTrue(np.all(np.abs(res.best_x) <= 5.12))
        self.assertTrue(np.all(np.diff(res.history) <= 0))
        self.assertEqual(res.evaluations, 20 * 51)
        self.assertAlmostEqual(rastrigin_pi(res.best_x), res.best_f)
        self.assertLess(res.history[-1], res.history[0])


class TestContinuousSA(unittest.TestCase):
    def test_run(self):
        for nb in ("full", "coordinate"):
            res = simulated_annealing_continuous(rastrigin_pi, 50, -5.12, 5.12, 3000, np.random.default_rng(0),
                                                 sigma=0.5, neighborhood=nb)
            self.assertLessEqual(res.evaluations, 3000)
            self.assertTrue(np.all(np.abs(res.best_x) <= 5.12))
            self.assertTrue(np.all(np.diff(res.history) <= 0))
            self.assertAlmostEqual(rastrigin_pi(res.best_x), res.best_f)
            self.assertEqual(res.memory_bytes, 3 * 50 * 8)


if __name__ == "__main__":
    unittest.main()
