import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import local_robosac  # noqa: F401
from local_robosac import geometry as geo
from local_robosac import manifest as mf

# Frozen configuration of the experiments: scenes 8, 96, 97, frames 0-99.
ATTACKERS_SHA256 = "1544cb882b2d36478134157a61c425de4f413499ca00fdad80c746e40c40cca3"
SEQUENCE_SHA256 = "76d60c00ec80bddb52562867d37472656dafa4d924f10d243cd99a50dc1985db"


class FrozenSeedsTests(unittest.TestCase):
    def test_the_frozen_attackers_and_triples_are_reproduced_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            mf.write_attackers(Path(tmp) / "attackers.csv", Path(tmp) / "sequence.csv", mf.SCENES, range(100))
            for name, expected in (("attackers.csv", ATTACKERS_SHA256), ("sequence.csv", SEQUENCE_SHA256)):
                self.assertEqual(hashlib.sha256((Path(tmp) / name).read_bytes()).hexdigest(), expected)
            self.assertEqual(len(mf.read_subset_sequence(Path(tmp) / "sequence.csv")), 3 * 100 * 7)

    def test_triples_are_distinct_sorted_collaborators_and_repetitions_are_kept(self):
        rows = mf.generate_subset_sequence([8], range(100), mf.SEQUENCE_SEED)
        seq = mf.sequence_by_frame(rows)
        self.assertTrue(any(len(set(t)) < 7 for t in seq.values()))
        for triples in seq.values():
            for t in triples:
                self.assertEqual(t, tuple(sorted(set(t))))
                self.assertTrue(set(t) <= set(mf.PEERS) and len(t) == 3)

    def test_the_attacker_does_not_depend_on_the_other_frames_or_scenes_requested(self):
        a = mf.attacker_rows([8], [3, 4])
        b = mf.attacker_rows([8, 96], [4])
        self.assertEqual([r["attacker"] for r in a if r["frame"] == 4], [r["attacker"] for r in b if r["scene"] == 8])

    def test_the_budget_order_extends_the_seven_draws_and_contains_every_triple(self):
        for frame in range(0, 100, 11):
            order = mf.distinct_order(8, frame)
            seven = mf.triple_draws(8, frame, 7)
            self.assertEqual(order[:len(set(seven))], list(dict.fromkeys(seven)))
            self.assertEqual(sorted(order), list(range(10)))

    def test_tables_are_exclusive_and_checked_on_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attackers.csv"
            mf.write_attackers(path, Path(tmp) / "sequence.csv", [8], [0, 1])
            with self.assertRaises(FileExistsError):
                mf.write_attackers(path, Path(tmp) / "other.csv", [8], [0, 1])
            path.write_bytes(path.read_bytes().replace(b"8,", b"9,", 1))
            with self.assertRaises(ValueError):
                mf.read_attackers(path)


class CaseRowTests(unittest.TestCase):
    ATT = dict(split="test", scene=8, frame=0, ego=1, attacker=3)

    def test_rows_cover_placements_and_sizes_and_valid_centres_are_contained(self):
        centres = np.array([[-20., 5.], [0., 0.], [30., 30.], [np.nan, np.nan]])
        rows = mf.frame_rows(self.ATT, centres)
        self.assertEqual(len(rows), 2 * len(geo.SIZES))
        for r in rows:
            if r["valid"]:
                self.assertTrue(bool(geo.contained(r["centre_x"], r["centre_y"], r["size_m"])))
                self.assertEqual(r["n_loss_locations"], int(geo.loss_locations((r["centre_x"], r["centre_y"]),
                                                                               r["size_m"]).sum()))
            else:
                self.assertTrue(r["invalid_reason"])

    def test_placement_b_without_detections_is_invalid_and_labelled(self):
        rows = [r for r in mf.frame_rows(self.ATT, np.zeros((0, 2))) if r["placement"] == "B"]
        self.assertTrue(all(not r["valid"] and r["invalid_reason"] == "b_no_attacker_detection" for r in rows))

    def test_the_attack_seed_depends_on_the_cell_only(self):
        self.assertEqual(mf.init_seed(1, 8, 0, "A", 8), mf.init_seed(1, 8, 0, "A", 8))
        self.assertNotEqual(mf.init_seed(1, 8, 0, "A", 8), mf.init_seed(1, 8, 0, "B", 8))
        self.assertNotEqual(mf.init_seed(1, 8, 0, "A", 8), mf.init_seed(1, 8, 0, "A", 16))


if __name__ == "__main__":
    unittest.main()
