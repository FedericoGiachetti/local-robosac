import unittest

import numpy as np

from local_robosac.error_locations import induced_error_points, summary_rows


def box(x, y):
    return np.array([[x - 1, y - 1], [x + 1, y - 1], [x + 1, y + 1], [x - 1, y + 1]], np.float64)


def prediction(*centres):
    boxes = np.asarray([box(*c) for c in centres], np.float32).reshape(-1, 4, 2)
    return boxes, np.linspace(.9, .8, len(centres)).astype(np.float32)


class InducedErrorTest(unittest.TestCase):
    def test_lost_object_and_new_false_positive(self):
        gt = np.stack([box(0, 0), box(10, 0)])
        clean = prediction((0, 0), (10, 0), (20, 20))
        attacked = prediction((0, 0), (20, 20), (-15, 5))
        points = induced_error_points(clean, attacked, gt)
        np.testing.assert_allclose(sorted(points.tolist()), [[-15, 5], [10, 0]])

    def test_identical_predictions_induce_nothing(self):
        gt = np.stack([box(0, 0)])
        same = prediction((0, 0), (8, 8))
        self.assertEqual(len(induced_error_points(same, same, gt)), 0)

    def test_summary_counts(self):
        data = {("A", 4): dict(cases=2, offsets=np.zeros((3, 2)), inside=np.array([True, True, False])),
                ("B", 4): dict(cases=1, offsets=np.zeros((1, 2)), inside=np.array([False]))}
        last = summary_rows(data)[-1]
        self.assertEqual((last["cases"], last["errors"], last["errors_inside"]), (3, 4, 2))


if __name__ == "__main__":
    unittest.main()
