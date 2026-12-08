from itertools import product
import unittest

import numpy as np
from scipy.special import softmax

from src.ame import fit_ame, truncated_probit
from src.data import Network, pairs, symmetric, make_mask, training_view
from src.ergm import change, simulate, statistics, weights
from src.evaluation import adjusted_rand, network_stats, scores
from src.sbm import fit_bayesian
from src.types import Budget, Spec


BUDGET = Budget(2, 20, 12, 2, 20, 12, 2, 3, 10, 20, 10)


def fixture():
    rng = np.random.default_rng(42)
    n = 18
    i, j = pairs(n)
    group = np.repeat(np.arange(3), 6)
    edge = rng.binomial(1, np.where(group[i] == group[j], .7, .12)).astype(np.int8)
    return Network(symmetric(edge, n), (np.arange(n) % 4 == 0).astype(np.int8), group)


class NetworkTests(unittest.TestCase):
    def test_mask_hides_both_directions(self):
        data = fixture()
        mask = make_mask(data.n, 4101)
        original = training_view(data, mask)
        changed = data.adjacency[original.dyads].copy()
        changed[~original.observed] = 1 - changed[~original.observed]
        modified = training_view(Network(symmetric(changed, data.n), data.leadership), mask)
        np.testing.assert_array_equal(original.adjacency, modified.adjacency)
        np.testing.assert_array_equal(original.outcomes, modified.outcomes)
        self.assertEqual((original.adjacency == -1).sum(), 2 * (~original.observed).sum())

    def test_reference_scores_and_statistics(self):
        result = scores(np.array([0, 1, 0, 1]), np.array([.1, .4, .4, .9]))
        self.assertAlmostEqual(result["roc_auc"], .875)
        self.assertAlmostEqual(result["ap"], 5 / 6)
        graph = np.ones((3, 3), dtype=np.int8) - np.eye(3, dtype=np.int8)
        row = network_stats(graph)
        self.assertEqual(row["triangles"], 1)
        self.assertEqual(row["transitivity"], 1.)
        self.assertEqual(adjusted_rand([1, 1, 2, 2], [4, 4, 9, 9]), 1.)

    def test_probit_truncation_and_finite_draws(self):
        rng = np.random.default_rng(42)
        p = truncated_probit(np.array([-40., 40., 0., 0.]), np.array([1., 0., 1., 0.]), rng)
        self.assertTrue(np.all(np.isfinite(p)))
        np.testing.assert_array_equal(p > 0, [True, False, True, False])
        data = fixture()
        training = training_view(data, make_mask(data.n, 10))
        fit = fit_ame(training, Spec("AME", role=True, rank=2, additive=True), BUDGET, 18)
        self.assertEqual(fit.probability_draws.shape, (24, len(training.outcomes)))
        self.assertEqual(fit.traces["leadership"].shape, (2, 12))
        self.assertTrue(np.all((fit.probability > 0) & (fit.probability < 1)))

    def test_block_invariants(self):
        data = fixture()
        training = training_view(data, make_mask(data.n, 10))
        for mode in ("finite", "crp"):
            fit = fit_bayesian(training, Spec("SBM", blocks=3, partition=mode), BUDGET, 29)
            np.testing.assert_allclose(fit.coassignment, fit.coassignment.T)
            np.testing.assert_allclose(np.diag(fit.coassignment), 1)
            self.assertTrue(np.all((fit.coassignment >= 0) & (fit.coassignment <= 1)))

    def test_every_change_statistic_on_four_nodes(self):
        n = 4
        i, j = pairs(n)
        role = symmetric(np.array([0, 1, 1, 1, 1, 2], dtype=np.int8), n)
        powers, geometric = weights(n)
        for mask in product((0, 1), repeat=len(i)):
            graph = symmetric(np.array(mask, dtype=np.int8), n)
            degree = graph.sum(axis=0)
            shared = graph.astype(np.int64) @ graph
            for first, second in zip(i, j):
                deg, esp = change.py_func(graph, degree, shared, first, second, powers, geometric, role, True)
                lower = graph.copy()
                upper = graph.copy()
                lower[first, second] = lower[second, first] = 0
                upper[first, second] = upper[second, first] = 1
                expected = statistics(upper, role, geometric) - statistics(lower, role, geometric)
                np.testing.assert_allclose([1, deg, esp, role[first, second]], expected, atol=1e-12)

    def test_conditional_ergm_matches_enumeration(self):
        n = 4
        i, j = pairs(n)
        known = np.array([1, 0, 0, 0, 0, 0], dtype=np.int8)
        free = np.array([False, False, True, True, True, True])
        role = symmetric(np.array([0, 1, 1, 1, 1, 2], dtype=np.int8), n)
        theta = np.array([-1.6, -.25, .48, .25])
        a = symmetric(known, n)
        stats, saved, _ = simulate(a, role, theta, free, np.random.default_rng(65),
                                   burn=120, every=2, draws=7500)
        self.assertTrue(np.all(saved[:, ~free] == known[~free]))
        _, w = weights(n)
        for k in (0, 149, 999, 7499):
            np.testing.assert_allclose(stats[k], statistics(symmetric(saved[k], n), role, w), atol=1e-9)
        states = np.broadcast_to(known, (2 ** free.sum(), len(i))).copy()
        states[:, free] = list(product((0, 1), repeat=int(free.sum())))
        exact = softmax([theta @ statistics(symmetric(state, n), role, w) for state in states]) @ states
        np.testing.assert_allclose(saved.mean(axis=0), exact, atol=.023, rtol=0)


if __name__ == "__main__":
    unittest.main()

