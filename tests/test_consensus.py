import unittest

import numpy as np

import local_robosac  # noqa: F401
from local_robosac import consensus as cons
from .synthetic import SUBSETS, make_frame, rect

EMPTY = (np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32))


def prediction(*objects):
    boxes = np.array([rect(*o) for o in objects], np.float32).reshape(-1, 4, 2)
    return boxes, np.full(len(boxes), .9, np.float32)


def same(a, b):
    return a[0].shape == b[0].shape and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


class GlobalRobosacTests(unittest.TestCase):
    def test_first_agreeing_candidate_is_accepted(self):
        ego = prediction((0, 0, 0), (10, 10, 0))
        far = prediction((20, -20, 0))
        pred, accepted = cons.global_robosac(ego, [far, ego, far])
        self.assertEqual(accepted, 1)
        self.assertTrue(same(pred, ego))

    def test_no_agreement_returns_the_ego_prediction(self):
        ego = prediction((0, 0, 0))
        pred, accepted = cons.global_robosac(ego, [prediction((20, 20, 0))] * 3)
        self.assertIsNone(accepted)
        self.assertTrue(same(pred, ego))

    def test_empty_reference_or_candidate_never_agrees(self):
        ego = prediction((0, 0, 0))
        self.assertEqual(cons.jaccard(EMPTY[0], ego[0]), 0.)
        self.assertEqual(cons.jaccard(ego[0], EMPTY[0]), 0.)
        self.assertIsNone(cons.global_robosac(EMPTY, [EMPTY, ego])[1])


class LocalRobosacTests(unittest.TestCase):
    def test_identical_predictions_are_returned_unchanged_for_every_grid(self):
        rng = np.random.default_rng(1)
        ego, _, _, _ = make_frame(rng)
        pred = make_frame(rng)[1][SUBSETS[0]]
        subsets = {s: pred for s in SUBSETS}
        for G in (1, 4, 16, 64):
            out = cons.local_robosac(subsets, G)["prediction"]
            self.assertTrue(same(out, cons.nms_predictions(pred)), G)

    def test_the_attacker_is_excluded_when_triples_without_it_agree(self):
        attacker = 5
        healthy = prediction((-20, -20, 0), (10, 10, 0), (-10, 20, 0))
        rng = np.random.default_rng(2)
        subsets = {}
        for s in SUBSETS:
            if attacker in s:   # every triple with the attacker has different false boxes
                extra = [(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(0, 3)) for _ in range(4)]
                subsets[s] = prediction((-20, -20, 0), (10, 10, 0), (-10, 20, 0), *extra)
            else:
                subsets[s] = healthy
        out = cons.local_robosac(subsets, 1, alpha=.05)
        self.assertTrue(out["region_excluded"][0])
        self.assertEqual(out["region_kstar"][0], attacker)
        self.assertTrue(same(out["prediction"], cons.nms_predictions(healthy)))

    def test_a_margin_above_one_never_excludes(self):
        ego, subsets, _, _ = make_frame(np.random.default_rng(4))
        out = cons.local_robosac(subsets, 4, alpha=1.1)
        self.assertFalse(out["region_excluded"].any())

    def test_with_all_triples_the_order_of_the_budget_does_not_matter(self):
        _, subsets, _, _ = make_frame(np.random.default_rng(5))
        a = cons.local_robosac(subsets, 4, .05)["prediction"]
        b = cons.local_robosac(subsets, 4, .05, available=list(reversed(range(10))))["prediction"]
        self.assertTrue(same(a, b))

    def test_with_two_triples_fewer_than_two_hypotheses_are_defined_and_nothing_is_excluded(self):
        _, subsets, _, _ = make_frame(np.random.default_rng(6))
        out = cons.local_robosac(subsets, 4, .05, available=[0, 1])
        self.assertFalse(out["region_excluded"].any())
        self.assertTrue((out["region_kstar"] == -1).all())

    def test_a_single_available_triple_is_selected_directly(self):
        _, subsets, _, _ = make_frame(np.random.default_rng(7))
        out = cons.local_robosac(subsets, 16, .05, available=[3])
        self.assertTrue((out["region_source"] == 3).all())
        self.assertTrue(same(out["prediction"], cons.nms_predictions(subsets[SUBSETS[3]])))

    def test_pair_agreement_conventions(self):
        a = prediction((0, 0, 0))[0]
        self.assertEqual(cons.pair_agreement(EMPTY[0], EMPTY[0]), 1.)
        self.assertEqual(cons.pair_agreement(a, EMPTY[0]), 0.)
        self.assertEqual(cons.pair_agreement(a, a), 1.)

    def test_consensus_score_uses_the_six_pairs_of_the_four_triples_without_each_teammate(self):
        _, subsets, _, _ = make_frame(np.random.default_rng(8))
        m = cons.regional_matrix(subsets, 1)
        scores = cons.consensus_scores(m)
        for col, k in enumerate(local_robosac.PEERS):
            t_k = cons.triples_without(k)
            self.assertEqual(len(t_k), 4)
            pairs = [m[0, a, b] for i, a in enumerate(t_k) for b in t_k[i + 1:]]
            self.assertAlmostEqual(scores[0, col], float(np.mean(pairs)))

    def test_sweep_method_ids_keep_the_stored_format(self):
        for G, alpha, name in ((1, 0., "local_G1_d0"), (16, .05, "local_G16_d0.05"), (64, .025, "local_G64_d0.025")):
            self.assertEqual(cons.local_method_id(G, alpha), name)
            self.assertEqual(cons.margin_of_method_id(name), alpha)


if __name__ == "__main__":
    unittest.main()
