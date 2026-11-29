import unittest
import numpy as np
from methods import METHODS, make_selector, CoverageGreedySelector, RBCSFSelector


class SelectorTests(unittest.TestCase):
    def test_budget_availability_reproducibility(self):
        rng = np.random.RandomState(19)
        counts = rng.randint(0, 3, (10, 4))
        candidates = [np.flatnonzero(rng.rand(10) < p) for p in [0, .1, .3, 1, .8]*10]
        for method in ('random','rbcs_f','coverage_greedy'):
            a = make_selector(method, 10, 4, 2)
            b = make_selector(method, 10, 4, 2)
            for t, cand in enumerate(candidates):
                s = a.select(t, cand, 3)
                z = b.select(t, cand, 3)
                np.testing.assert_array_equal(s, z)
                self.assertEqual(s.dtype, np.int64)
                self.assertEqual(len(s), min(3, len(cand)))
                self.assertEqual(len(set(s)), len(s))
                self.assertTrue(set(s) <= set(cand))
                a.observe(t, s, counts[s]); b.observe(t, z, counts[z])

    def test_random_and_rbcs_ignore_histograms(self):
        for method in ['random', 'rbcs_f']:
            a = make_selector(method, 8, 3, 1)
            b = make_selector(method, 8, 3, 1)
            for t in range(25):
                s = a.select(t, np.arange(8), 2)
                z = b.select(t, np.arange(8), 2)
                np.testing.assert_array_equal(s, z)
                a.observe(t, s, np.zeros((2, 3)))
                b.observe(t, z, np.ones((2, 3))*99)

    def test_random_uniform_empirical(self):
        a = make_selector('random', 10, 2, 7)
        freq = np.zeros(10)
        for t in range(5000):
            freq[a.select(t, np.arange(10), 3)] += 1
        self.assertTrue(np.max(np.abs(freq/5000 - .3)) < .025)

    def test_rbcs_queue_offline_and_shortage(self):
        a = RBCSFSelector(4, 2, 0)
        s = a.select(0, [0], 2)
        np.testing.assert_array_equal(s, [0])
        a.observe(0, s, None)
        np.testing.assert_allclose(a.queue, [0, .5, .5, .5])
        s = a.select(1, [0, 1, 2], 2)
        self.assertEqual(set(s), {1, 2})
        a.observe(1, s, None)
        np.testing.assert_allclose(a.queue, [.5, 0, 0, 1])
        s = a.select(2, [], 2); a.observe(2, s, None)
        np.testing.assert_allclose(a.queue, [1, .5, .5, 1.5])
        with self.assertRaises(ValueError): a.observe(2, s, None)

    def test_rbcs_always_round_robin(self):
        a = RBCSFSelector(100, 10, 0)
        freq = np.zeros(100, dtype=int)
        for t in range(100):
            s = a.select(t, np.arange(100), 5)
            a.observe(t, s, None); freq[s] += 1
        np.testing.assert_array_equal(freq, np.full(100, 5))

    def test_coverage_warmup_and_random_fill(self):
        a = CoverageGreedySelector(5, 3, 0)
        s = a.select(0, [0, 1, 2], 2)
        a.observe(0, s, np.ones((2, 3)))
        unseen = next(i for i in [0, 1, 2] if i not in s)
        np.testing.assert_array_equal(a.known_mask[s], True)
        s2 = a.select(1, [0, 1, 2], 2)
        self.assertIn(unseen, s2)
        self.assertEqual(len(set(s2) & set(s)), 1)
        a.observe(1, s2, np.ones((2, 3)))
        # No online unknown clients: still choose uniformly during warmup.
        self.assertEqual(len(a.select(2, [0, 1, 2], 2)), 2)

    def test_coverage_marginal_gain_and_reset(self):
        a = CoverageGreedySelector(4, 4, 0, warmup_rounds=0)
        h = np.array([[5,5,0,0], [2,2,0,0], [0,0,1,1], [0,0,0,1]])
        a.observe(0, np.arange(4), h)
        for t in range(1, 20):
            s = a.select(t, np.arange(4), 2)
            self.assertEqual((h[s].sum(0)>0).sum(), 4)
            a.observe(t, s, h[s])

    def test_coverage_forced_exploration(self):
        a = CoverageGreedySelector(4, 2, 0, warmup_rounds=0)
        a.observe(0, [0, 1, 2], [[1,1],[1,0],[0,1]])
        s = a.select(1, np.arange(4), 2)
        np.testing.assert_array_equal(s, [3, 0])
        self.assertFalse(a.known_mask[3])
        a.observe(1, s, [[0,1],[1,1]])
        self.assertTrue(a.known_mask[3])

    def test_invalid_candidates_and_histograms(self):
        a = CoverageGreedySelector(4, 2, 0)
        for ids in [[1, 1], [-1], [4], [1.5]]:
            with self.assertRaises(ValueError): a.select(0, ids, 2)
        with self.assertRaises(ValueError): a.observe(0, [0], [[1]])
        self.assertFalse(a.known_mask[0])


if __name__ == '__main__':
    unittest.main()
