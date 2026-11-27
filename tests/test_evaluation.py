import unittest

import numpy as np

import local_robosac  # noqa: F401
from local_robosac import evaluation as ev
from .synthetic import rect


def boxes(*objects):
    return np.array([rect(*o) for o in objects], np.float32).reshape(-1, 4, 2)


class EvaluationTests(unittest.TestCase):
    def test_perfect_detections_give_ap_one(self):
        gt = boxes((0, 0, 0), (10, 5, 1))
        rec = ev.record((gt, np.array([.9, .8], np.float32)), gt)
        self.assertAlmostEqual(ev.pooled_ap([rec + (2,)])[0], 1.0, places=6)

    def test_frames_without_detections_still_count_their_ground_truth(self):
        gt = boxes((0, 0, 0))
        hit = ev.record((gt, np.array([.9], np.float32)), gt) + (1,)
        miss = ev.record((np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)), gt) + (1,)
        ap = ev.pooled_ap([hit, miss])[0]
        self.assertAlmostEqual(ap, 0.5, places=6)

    def test_false_positive_ranked_first_lowers_ap(self):
        gt = boxes((0, 0, 0))
        pred = (np.concatenate([boxes((20, 20, 0)), gt]), np.array([.95, .9], np.float32))
        rec = ev.record(pred, gt) + (1,)
        self.assertAlmostEqual(ev.pooled_ap([rec])[0], 0.5, places=6)

    def test_inside_and_outside_populations_partition_the_ground_truth(self):
        gt = boxes((0, 0, 0), (20, 20, 0), (-20, 10, 0))
        pred = (gt, np.array([.9, .8, .7], np.float32))
        domain = ev.target_domain((0., 0.), 8)
        ious = ev.polygon_ious(pred[0], gt)
        inside = ev.selected_record(pred, gt, domain, "in", ious)
        outside = ev.selected_record(pred, gt, domain, "out", ious)
        self.assertEqual(inside[3] + outside[3], 3)
        self.assertEqual(inside[3], 1)
        self.assertEqual(int(inside[1].sum()) + int(outside[1].sum()), 3)

    def test_whole_population_equals_the_plain_record(self):
        gt = boxes((0, 0, 0), (10, 10, 0))
        pred = (boxes((0.2, 0, 0), (30, 30, 0)), np.array([.9, .8], np.float32))
        ious = ev.polygon_ious(pred[0], gt)
        whole = ev.selected_record(pred, gt, None, "in", ious)
        plain = ev.record(pred, gt)
        self.assertTrue(np.array_equal(whole[1], plain[1]) and np.array_equal(whole[2], plain[2]))

    def test_accumulator_pools_scenes_and_keeps_scene_scopes(self):
        gt = boxes((0, 0, 0))
        rec = ev.record((gt, np.array([.9], np.float32)), gt) + (1,)
        acc = ev.Accumulator()
        for scene in (8, 96):
            acc.add(dict(scene=scene, placement="A", size_m=4, zone="whole", part="in", method="m"), rec)
        rows = {r["scope"]: r for r in acc.rows()}
        self.assertEqual(set(rows), {"pooled", "8", "96"})
        self.assertEqual(rows["pooled"]["n_cases"], 2)
        self.assertEqual(rows["pooled"]["n_gt"], 2)


if __name__ == "__main__":
    unittest.main()
