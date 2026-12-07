import unittest

import numpy as np

from av3.continuous_search import global_random_search, hill_climbing, local_random_search
from av3.functions import PROBLEMS, Problem


def recording_problem(base: Problem):
    """Cópia do problema que registra todos os pontos avaliados."""
    seen = []

    def func(x1, x2):
        seen.append((float(x1), float(x2)))
        return base.func(x1, x2)

    p = Problem(base.key, base.name, func, base.lb, base.ub, base.sense, base.formula, base.f_ref, base.x_ref)
    return p, seen


class TestContinuousSearch(unittest.TestCase):
    def test_candidates_stay_in_box(self):
        for key in PROBLEMS:
            for algo, kw in [(hill_climbing, {"epsilon": 5.0}), (local_random_search, {"sigma": 0.99}),
                             (global_random_search, {})]:
                p, seen = recording_problem(PROBLEMS[key])
                algo(p, rng=np.random.default_rng(0), max_it=200, **kw)
                pts = np.array(seen)
                self.assertTrue(np.all(pts >= p.lb) and np.all(pts <= p.ub), f"{key} {algo.__name__}")

    def test_hc_starts_at_lower_bound(self):
        p, seen = recording_problem(PROBLEMS["f2"])
        hill_climbing(p, rng=np.random.default_rng(0), max_it=5)
        np.testing.assert_allclose(seen[0], p.lb)

    def test_hc_sphere_converges(self):
        res = hill_climbing(PROBLEMS["f1"], epsilon=1.0, rng=np.random.default_rng(3))
        self.assertLess(res.f_best, 0.01)

    def test_maximization_improves(self):
        p = PROBLEMS["f2"]
        res = hill_climbing(p, epsilon=1.5, rng=np.random.default_rng(4))
        self.assertGreater(res.f_best, p(p.lb))
        self.assertTrue(np.all(np.diff(res.history) >= 0))   # nunca piora (maximização)

    def test_early_stop(self):
        # (-1, -1) é um máximo local no canto do domínio de f6: com ε pequeno o HC não melhora
        res = hill_climbing(PROBLEMS["f6"], epsilon=0.1, rng=np.random.default_rng(0), patience=100)
        self.assertEqual(res.iterations, 100)
        self.assertIn("parada antecipada", res.stop_reason)

    def test_max_iterations(self):
        res = local_random_search(PROBLEMS["f1"], sigma=0.5, rng=np.random.default_rng(0), max_it=50, patience=10**6)
        self.assertEqual(res.iterations, 50)
        self.assertIn("máximo", res.stop_reason)

    def test_lrs_sigma_range(self):
        with self.assertRaises(ValueError):
            local_random_search(PROBLEMS["f1"], sigma=1.5)


if __name__ == "__main__":
    unittest.main()
