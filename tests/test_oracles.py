import unittest

import numpy as np

import local_robosac  # noqa: F401
from local_robosac import oracles
from .synthetic import SUBSETS, make_frame


class OracleTests(unittest.TestCase):
    def test_the_global_oracle_picks_the_perfect_candidate(self):
        ego, subsets, gt, attacker = make_frame(np.random.default_rng(1), n_objects=8)
        perfect = SUBSETS[4]
        subsets[perfect] = (gt.astype(np.float32), np.full(len(gt), .9, np.float32))
        out = oracles.oracles(ego, subsets, attacker, gt)
        self.assertEqual(out["GO11"]["name"], "S" + "".join(map(str, perfect)))

    def test_without_ground_truth_the_oracles_pick_the_candidate_with_fewest_false_positives(self):
        ego, subsets, _, attacker = make_frame(np.random.default_rng(2))
        subsets[SUBSETS[0]] = (np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32))
        out = oracles.oracles(ego, subsets, attacker, np.zeros((0, 4, 2)))
        self.assertEqual(len(out["GO11"]["prediction"][0]), 0)

    def test_ties_prefer_candidates_without_the_attacker_then_fixed_order(self):
        ego, subsets, gt, attacker = make_frame(np.random.default_rng(3), n_objects=4)
        same_pred = (gt.astype(np.float32), np.full(len(gt), .9, np.float32))
        for s in SUBSETS:
            subsets[s] = same_pred
        cands = oracles.build_candidates(ego, subsets, attacker, gt)
        winner = oracles.global_oracle(cands)
        self.assertFalse(winner.has_attacker)
        self.assertEqual(winner.name, "S" + "".join(map(str, next(s for s in SUBSETS if attacker not in s))))

    def test_local_oracle_returns_one_source_per_region_and_is_deterministic(self):
        ego, subsets, gt, attacker = make_frame(np.random.default_rng(4))
        a = oracles.oracles(ego, subsets, attacker, gt)
        b = oracles.oracles(ego, subsets, attacker, gt)
        for G in (4, 16, 64):
            self.assertEqual(len(a["LO11"][G]["source"]), G)
            self.assertTrue(np.array_equal(a["LO11"][G]["prediction"][0], b["LO11"][G]["prediction"][0]))

    def test_utility_of_a_frame_without_ground_truth_is_minus_the_false_positives(self):
        ego, subsets, _, attacker = make_frame(np.random.default_rng(5))
        cand = oracles.Candidate("x", *subsets[SUBSETS[0]], has_attacker=False, order=1, gt=np.zeros((0, 4, 2)))
        self.assertEqual(cand.total()[0], -len(subsets[SUBSETS[0]][0]))


if __name__ == "__main__":
    unittest.main()
