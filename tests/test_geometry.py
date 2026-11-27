import unittest

import numpy as np

import local_robosac  # noqa: F401  (puts the authors' package on the path)
from local_robosac import geometry as geo


class RegionTests(unittest.TestCase):
    def test_every_centre_has_exactly_one_region_and_it_matches_the_rectangle(self):
        rng = np.random.default_rng(0)
        for G in (1, 4, 16, 64):
            rects = geo.region_rects(G)
            pts = rng.uniform(-31.99, 31.99, (500, 2))
            ids, outside = geo.region_ids(pts, geo.GRIDS[G])
            self.assertFalse(outside.any())
            for (x, y), rid in zip(pts, ids):
                x0, x1, y0, y1 = rects[rid]
                self.assertTrue(x0 <= x <= x1 and y0 <= y <= y1)

    def test_internal_border_goes_to_the_lower_index(self):
        # x = 0 is the border between the two column bands of the 2 x 2 grid; rows follow y
        ids, _ = geo.region_ids(np.array([[0., 0.], [0.0001, 0.0001], [-0.0001, 0.0001]]), geo.GRIDS[4])
        self.assertEqual(ids.tolist(), [0, 3, 2])

    def test_exterior_centres_are_assigned_to_the_nearest_border_region_and_flagged(self):
        ids, outside = geo.region_ids(np.array([[40., 0.5], [-40., -40.]]), geo.GRIDS[4])
        self.assertEqual(outside.tolist(), [True, True])
        self.assertEqual(ids.tolist(), [3, 0])

    def test_target_square_overlap_uses_positive_area(self):
        # a square of side 8 centred on the border of four regions meets all four
        self.assertTrue(geo.regions_meeting_square(4, (0., 0.), 8).all())
        # a square touching a border from inside meets one region only
        only = geo.regions_meeting_square(4, (4., 4.), 8)
        self.assertEqual(int(only.sum()), 1)


class SquareTests(unittest.TestCase):
    def test_loss_locations_of_a_cell_centre_are_exactly_4q_by_4q(self):
        centre = tuple(geo.output_centres_xy()[100, 100])
        for q in geo.SIZES:
            if geo.contained(centre[0], centre[1], q):
                self.assertEqual(int(geo.loss_locations(centre, q).sum()), (4 * q) ** 2)

    def test_uncontained_square_is_rejected(self):
        with self.assertRaises(ValueError):
            geo.loss_locations((31., 0.), 8)

    def test_nested_sampling_keeps_a_valid_centre_across_q(self):
        draws = []
        out = geo.nested_sample({4: [1, 2, 3], 8: [2, 3], 16: [3], 32: []}, lambda n: draws.append(n) or 0)
        self.assertEqual(out[4]["index"], 1)
        self.assertEqual(out[8]["index"], 2)       # 1 is not valid for q = 8: redraw
        self.assertEqual(out[16]["index"], 3)      # 2 is not valid for q = 16: redraw
        self.assertIsNone(out[32]["index"])

    def test_placement_a_is_reproducible_and_contained(self):
        a = geo.placement_a(np.random.default_rng(3))
        b = geo.placement_a(np.random.default_rng(3))
        self.assertEqual(a, b)
        for q, p in a.items():
            self.assertTrue(bool(geo.contained(p["centre"][0], p["centre"][1], q)))

    def test_placement_b_without_detection_is_invalid(self):
        out = geo.placement_b(np.zeros((0, 2)), np.random.default_rng(0))
        self.assertTrue(all(p["centre"] is None for p in out.values()))


if __name__ == "__main__":
    unittest.main()
