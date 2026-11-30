"""optimizer.py 单元测试：覆盖几何、路径合法性、各算法正确性与可复现性。"""

import itertools
import math
import unittest

import numpy as np

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optimizer import (  # noqa: E402
    Problem, route_length, is_valid_route, nearest_neighbour, two_opt,
    genetic_algorithm, simulated_annealing,
    make_bolt_circle, make_grid, make_random, build_problems,
)


def brute_force_best(D):
    """n 较小时暴力枚举全部闭合回路，返回精确最短长度（测试基准）。"""
    n = D.shape[0]
    best = float("inf")
    for perm in itertools.permutations(range(1, n)):
        order = (0,) + perm
        best = min(best, route_length(order, D))
    return best


class TestProblem(unittest.TestCase):
    def test_distance_symmetry_and_zero_diagonal(self):
        p = Problem.from_points("t", [(0, 0), (3, 4), (10, 0)])
        self.assertTrue(np.allclose(p.D, p.D.T))
        self.assertTrue(np.allclose(np.diag(p.D), 0))
        self.assertAlmostEqual(p.D[0, 1], 5.0)

    def test_reject_bad_shape(self):
        with self.assertRaises(ValueError):
            Problem.from_points("bad", [(0, 0, 0), (1, 2, 3)])
        with self.assertRaises(ValueError):
            Problem.from_points("one", [(0, 0)])

    def test_size(self):
        self.assertEqual(build_problems()[0].size, 9)


class TestRoute(unittest.TestCase):
    def setUp(self):
        self.pts = [(0, 0), (3, 0), (3, 4)]
        self.p = Problem.from_points("tri", self.pts)

    def test_length_closed_triangle(self):
        # 3-4-5 直角三角形，闭合周长 = 3 + 4 + 5
        self.assertAlmostEqual(route_length([0, 1, 2], self.p.D), 12.0)

    def test_length_independent_of_rotation(self):
        # 闭合回路从 home 出发，旋转起点（保持 home 首位）不可行，
        # 但顺序不同长度应不同
        self.assertAlmostEqual(route_length([0, 2, 1], self.p.D), 12.0)

    def test_valid_route_accepts_good(self):
        self.assertTrue(is_valid_route([0, 2, 1], 3))

    def test_valid_route_rejects_bad(self):
        for bad in ([1, 0, 2], [0, 1, 1], [0, 1], [0, 1, 2, 3]):
            self.assertFalse(is_valid_route(bad, 3))


class TestDatasets(unittest.TestCase):
    def test_bolt_circle_count_and_radius(self):
        pts = make_bolt_circle(8, radius=45, center=(60, 60))
        self.assertEqual(len(pts), 9)
        r = np.hypot(pts[1:, 0] - 60, pts[1:, 1] - 60)
        self.assertTrue(np.allclose(r, 45))

    def test_grid_count(self):
        self.assertEqual(len(make_grid(5, 4)), 21)

    def test_random_reproducible(self):
        a = make_random(30, seed=7)
        b = make_random(30, seed=7)
        c = make_random(30, seed=8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_build_problems_names(self):
        self.assertEqual([p.name for p in build_problems()],
                         ["bolt_circle_8", "grid_5x4", "random_30"])


class TestAlgorithms(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_points("rnd", make_random(8, seed=11))
        self.n = self.p.size
        self.D = self.p.D

    def test_nn_is_valid_and_deterministic(self):
        a = nearest_neighbour(self.D)
        b = nearest_neighbour(self.D)
        self.assertTrue(is_valid_route(a, self.n))
        self.assertEqual(a, b)

    def test_two_opt_never_worse(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            start = [0] + rng.permutation(np.arange(1, self.n)).tolist()
            before = route_length(start, self.D)
            after = route_length(two_opt(self.D, start), self.D)
            self.assertLessEqual(after, before + 1e-9)

    def test_two_opt_keeps_valid_route(self):
        out = two_opt(self.D, nearest_neighbour(self.D))
        self.assertTrue(is_valid_route(out, self.n))

    def test_two_opt_idempotent(self):
        once = two_opt(self.D, nearest_neighbour(self.D))
        twice = two_opt(self.D, once)
        self.assertEqual(once, twice)

    def test_ga_valid_and_elitism(self):
        seed = two_opt(self.D, nearest_neighbour(self.D))
        rng = np.random.default_rng(3)
        best, hist = genetic_algorithm(self.D, rng, generations=40,
                                       pop_size=40, seed_route=seed)
        self.assertTrue(is_valid_route(best, self.n))
        self.assertLessEqual(route_length(best, self.D),
                             route_length(seed, self.D) + 1e-9)
        self.assertEqual(len(hist), 40)

    def test_sa_valid_and_not_worse_than_warm_start(self):
        warm = two_opt(self.D, nearest_neighbour(self.D))
        rng = np.random.default_rng(4)
        best, hist = simulated_annealing(self.D, rng, steps=1500, warm_start=warm)
        self.assertTrue(is_valid_route(best, self.n))
        self.assertLessEqual(route_length(best, self.D),
                             route_length(warm, self.D) + 1e-9)
        self.assertGreater(len(hist), 2)

    def test_heuristics_near_global_optimum(self):
        """7 个孔位时用暴力枚举求精确最优，验证启发式能接近全局解。"""
        small = Problem.from_points("s", make_random(6, seed=5))
        exact = brute_force_best(small.D)
        nn = nearest_neighbour(small.D)
        opt = two_opt(small.D, nn)
        ga, _ = genetic_algorithm(small.D, np.random.default_rng(9),
                                  generations=120, pop_size=60, seed_route=opt)
        self.assertGreaterEqual(route_length(nn, small.D), exact - 1e-9)
        self.assertLessEqual(abs(route_length(ga, small.D) - exact), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
