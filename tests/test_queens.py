import unittest

import numpy as np

from av3.queens_sa import (attacking_pairs, enumerate_solutions_bruteforce, estimate_initial_temperature,
                           find_all_solutions, fitness, is_solution, perturb, simulated_annealing)


class TestQueens(unittest.TestCase):
    def test_example_from_assignment(self):
        x = [5, 1, 4, 2, 6, 1, 4, 7]           # Figura 1 do enunciado
        self.assertEqual(attacking_pairs(x), 7)
        self.assertEqual(fitness(x), 21.0)

    def test_known_solution(self):
        self.assertTrue(is_solution([1, 5, 8, 6, 3, 7, 2, 4]))
        self.assertEqual(fitness([1, 5, 8, 6, 3, 7, 2, 4]), 28.0)
        self.assertEqual(attacking_pairs([1] * 8), 28)

    def test_bruteforce_has_92(self):
        sols = enumerate_solutions_bruteforce()
        self.assertEqual(len(sols), 92)
        self.assertTrue(all(is_solution(s) for s in sols))

    def test_perturbation_neighborhood(self):
        x = [3, 3, 3, 3, 3, 3, 3, 3]
        neighbors = set()
        for col in range(8):
            for off in range(1, 8):
                y = perturb(x, col, off)
                diff = [i for i in range(8) if y[i] != x[i]]
                self.assertEqual(diff, [col])
                self.assertTrue(1 <= y[col] <= 8)
                neighbors.add(tuple(y))
        self.assertEqual(len(neighbors), 56)

    def test_initial_temperature_positive(self):
        self.assertGreater(estimate_initial_temperature(np.random.default_rng(0), samples=300), 0)

    def test_sa_solutions_are_valid(self):
        reference = enumerate_solutions_bruteforce()
        for seed in range(10):
            res = simulated_annealing(np.random.default_rng(seed), T0=8.0, alpha=0.99, max_it=5000)
            if res.f_best == 28:
                self.assertIn(res.x_best, reference)
            self.assertLessEqual(res.iterations, 5000)

    def test_find_all_92(self):
        report = find_all_solutions(T0=8.0, alpha=0.99, max_it=5000, seed=7, verbose=False)
        self.assertEqual(len(report.solutions), 92)
        self.assertEqual(set(report.solutions), enumerate_solutions_bruteforce())
        self.assertEqual(report.sa_runs, report.failed_runs + report.duplicate_runs + 92)


if __name__ == "__main__":
    unittest.main()
