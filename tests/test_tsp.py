import math
import os
import unittest

import numpy as np

from av3.tsp_ga import (GAConfig, TSPData, load_points, mutate_offspring, population_cost, route_cost, run_ga,
                        tournament_selection, two_point_crossover_no_repeat)

CSV = os.path.join(os.path.dirname(__file__), os.pardir, "CaixeiroGruposGA.csv")


def square_data() -> TSPData:
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    diff = coords[:, None] - coords[None]
    return TSPData(coords, np.array([0, 1, 1, 1]), np.sqrt((diff ** 2).sum(-1)))


def is_perm(a, k):
    return sorted(a.tolist()) == list(range(1, k + 1))


class TestTSPData(unittest.TestCase):
    def test_load_csv(self):
        d = load_points(CSV)
        self.assertEqual(d.n_points, 160)
        self.assertEqual(d.points_per_group(), {1: 40, 2: 40, 3: 40, 4: 40})
        np.testing.assert_allclose(d.coords[0], [0, 0, 0])
        self.assertEqual(d.groups[0], 0)

    def test_subsample_and_limits(self):
        d = load_points(CSV, n_per_group=35, rng=np.random.default_rng(0))
        self.assertEqual(d.n_points, 140)
        with self.assertRaises(ValueError):
            load_points(CSV, n_per_group=30)
        with self.assertRaises(ValueError):
            load_points(CSV, n_per_group=45)   # o CSV só tem 40 por região


class TestCost(unittest.TestCase):
    def test_square_routes(self):
        d = square_data()
        self.assertAlmostEqual(route_cost(np.array([1, 2, 3]), d.dist), 4.0)
        self.assertAlmostEqual(route_cost(np.array([2, 1, 3]), d.dist), 2 + 2 * math.sqrt(2))

    def test_population_cost_matches(self):
        d = load_points(CSV)
        rng = np.random.default_rng(0)
        pop = np.array([rng.permutation(np.arange(1, 161)) for _ in range(5)])
        np.testing.assert_allclose(population_cost(pop, d.dist), [route_cost(r, d.dist) for r in pop])


class TestOperators(unittest.TestCase):
    def test_crossover_example(self):
        p1 = np.arange(1, 9)
        p2 = np.arange(8, 0, -1)
        c1, c2 = two_point_crossover_no_repeat(p1, p2, np.random.default_rng(0), cuts=(2, 5))
        np.testing.assert_array_equal(c1, [8, 7, 3, 4, 5, 6, 2, 1])
        np.testing.assert_array_equal(c2, [1, 2, 6, 5, 4, 3, 7, 8])

    def test_crossover_always_permutation(self):
        rng = np.random.default_rng(1)
        k = 30
        for _ in range(2000):
            p1, p2 = rng.permutation(np.arange(1, k + 1)), rng.permutation(np.arange(1, k + 1))
            c1, c2 = two_point_crossover_no_repeat(p1, p2, rng)
            self.assertTrue(is_perm(c1, k) and is_perm(c2, k))

    def test_mutation_keeps_permutation(self):
        rng = np.random.default_rng(2)
        k = 40
        for mode in ("gene", "individual"):
            pop = np.array([rng.permutation(np.arange(1, k + 1)) for _ in range(50)])
            before = pop.copy()
            swaps = mutate_offspring(pop, 1.0 if mode == "individual" else 0.2, mode, rng)
            self.assertGreater(swaps, 0)
            self.assertFalse(np.array_equal(pop, before))
            self.assertTrue(all(is_perm(r, k) for r in pop))

    def test_tournament_picks_lowest_cost(self):
        costs = np.array([5.0, 3.0, 9.0, 1.0, 7.0, 2.0, 8.0, 6.0, 4.0, 10.0])
        winners = tournament_selection(costs, 50, 200, np.random.default_rng(0))
        self.assertTrue(np.all(winners == 3))


class TestStopCriteria(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_points(CSV)

    def run_cfg(self, **kw):
        cfg = GAConfig(**{"pop_size": 20, "max_generations": 200, **kw})
        return run_ga(self.data, cfg, np.random.default_rng(0), verbose=False)

    def test_threshold(self):
        res = self.run_cfg(reference_cost=1e9)
        self.assertEqual(res.stop_generation, 1)
        self.assertIn("threshold", res.stop_code)
        self.assertIn("limiar de custo", res.stop_reason)

    def test_convergence(self):
        res = self.run_cfg(convergence_frac=0.0, use_stagnation=False)
        self.assertEqual(res.stop_code, "convergence")
        self.assertIn("convergência da população", res.stop_reason)

    def test_stagnation(self):
        res = self.run_cfg(stagnation_gens=1, use_convergence=False)
        self.assertEqual(res.stop_code, "stagnation")
        self.assertEqual(res.stop_generation - res.best_generation, 1)

    def test_max_generations(self):
        res = self.run_cfg(max_generations=3, use_stagnation=False, use_convergence=False)
        self.assertEqual((res.stop_code, res.stop_generation), ("max_generations", 3))
        self.assertIn("máximo de gerações", res.stop_reason)

    def test_result_consistency(self):
        res = self.run_cfg(elite_size=2, max_generations=30, use_stagnation=False, use_convergence=False)
        self.assertTrue(is_perm(res.best_route, self.data.n_points))
        self.assertAlmostEqual(route_cost(res.best_route, self.data.dist), res.best_cost)
        self.assertTrue(np.all(np.diff(res.best_history) <= 1e-9))
        # com elitismo, o melhor da população nunca piora
        self.assertTrue(np.all(np.diff(res.pop_best_history) <= 1e-9))


if __name__ == "__main__":
    unittest.main()
