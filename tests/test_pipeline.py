"""End-to-end run of the whole analysis chain on synthetic runs: no detector, no data, no GPU.

A fake engine replaces the detector in the attack stage; everything else (clean-stage and attack-stage files, hashes,
manifest, verification of the inputs, analysis, sweep, exclusion diagnostic and figures) is the production code.
"""
import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import local_robosac  # noqa: F401
from local_robosac import analysis, attack, cache, exclusion, figures, geometry as geo, qualitative
from local_robosac import inference as inf
from local_robosac import manifest as mf
from local_robosac import sweep
from local_robosac.runtime import file_sha256, frame_path, write_json
from .synthetic import SUBSETS, make_frame, rect

SCENE, FRAMES = 8, list(range(6))


class FakeEngine(object):
    """Stands in for the detector: attacked predictions are clean ones plus false boxes inside the loss region."""

    def __init__(self, clean, attacker, seed):
        self.clean, self.attacker, self.rng = clean, attacker, np.random.default_rng(seed)

    def trajectory(self, seed, locations):
        self.locations = locations
        return dict(iterates=[np.zeros((2, 2))] * (attack.STEPS + 1), losses=[1.] * attack.STEPS, seconds=.01)

    def decode(self, pert, subset=None, locations=None):
        boxes, scores = self.clean["clean_all" if subset is None else inf.subset_name(subset)]
        xy = geo.output_centres_xy()[self.locations if locations is None else locations]
        fakes = [rect(*xy[int(self.rng.integers(len(xy)))].tolist(), 0.) for _ in range(3)]
        boxes = np.concatenate([boxes, np.array(fakes, np.float32).reshape(-1, 4, 2)])
        scores = np.concatenate([scores, np.full(len(fakes), .8, np.float32)])
        return dict(boxes=boxes, scores=scores, seconds=.01, loss=None if locations is None else 1.)

    def pert_abs(self, pert):
        return .3


def build_runs(tmp):
    """Write a clean run, a manifest and an attack run exactly as the inference stages would."""
    tmp = Path(tmp)
    mf.write_attackers(tmp / "attackers.csv", tmp / "sequence.csv", [SCENE], FRAMES)
    attackers, att_meta = mf.read_attackers(tmp / "attackers.csv")
    seq_meta = json.loads((tmp / "sequence.json").read_text())
    rng = np.random.default_rng(11)
    identity = dict(attackers_sha256=att_meta["sha256"], checkpoint_sha256="ckpt")
    shared_dir = tmp / "clean"
    (shared_dir / "shared").mkdir(parents=True)
    clean_by_frame, gts = {}, {}
    for att in attackers:
        key = (att["scene"], att["frame"])
        ego, subsets, gt, _ = make_frame(rng)
        preds = {"ego_only": ego + (.01,), "clean_all": subsets[SUBSETS[1]] + (.01,)}
        for k in local_robosac.PEERS:
            preds["agent%d_only" % k] = subsets[SUBSETS[k]] + (.01,)
        clean = {inf.subset_name(s): subsets[s] for s in SUBSETS}
        clean["clean_all"] = subsets[SUBSETS[1]]
        for s in SUBSETS:
            preds[inf.subset_name(s)] = subsets[s] + (.01,)
        centres = {k: geo.box_centres(preds["agent%d_only" % k][0]) for k in local_robosac.PEERS}
        value = inf.shared_frame_value(key, att["attacker"], gt, preds, centres, np.tile(np.eye(4), (6, 1, 1)),
                                       identity, .1)
        inf.save_npz(frame_path(shared_dir / "shared", key), value)
        clean_by_frame[key], gts[key] = clean, gt
    shared_keys = [(a["scene"], a["frame"]) for a in attackers]
    write_json(shared_dir / "metrics.json", dict(schema=inf.SHARED_SCHEMA, status="completed", gates=dict(G1=dict(
        passed=True)), frames_sha256=inf.frames_sha(shared_dir / "shared", shared_keys), **identity))
    shared_identity, centres = inf.read_shared_centres(shared_dir, attackers, att_meta["sha256"])
    shared_identity["engineering_only"] = False
    rows = mf.build_rows(attackers, centres)
    mf.write_manifest(tmp / "manifest.csv", rows, att_meta, seq_meta, shared_identity)
    rows, meta = mf.read_manifest(tmp / "manifest.csv")
    run = tmp / "attack"
    (run / "frames").mkdir(parents=True)
    shutil.copy(str(tmp / "manifest.csv"), str(run / "manifest.csv"))
    shutil.copy(str(tmp / "manifest.json"), str(run / "manifest.json"))
    ident = dict(manifest_sha256=meta["sha256"], checkpoint_sha256="ckpt", code_sha256="code", config_sha256="config")
    for key in shared_keys:
        frame_rows = [r for r in rows if (r["scene"], r["frame"]) == key]
        shared = inf.load_npz(frame_path(shared_dir / "shared", key))
        engine = FakeEngine(clean_by_frame[key], int(shared["attacker"]), seed=key[1])
        value = inf.run_case_frame(frame_rows, shared, engine)
        value.update(ident, shared_frame_sha256=file_sha256(frame_path(shared_dir / "shared", key)), peak_gpu_mb=0.)
        value = inf.validate_cases({k: np.asarray(v) for k, v in value.items()}, frame_rows, ident, key)
        inf.save_npz(frame_path(run / "frames", key), value)
    write_json(run / "metrics.json", dict(schema=inf.CASES_SCHEMA, status="completed", frame_keys=[list(k) for k in
               shared_keys], frames_sha256=inf.frames_sha(run / "frames", shared_keys), **ident))
    return dict(tmp=tmp, shared=shared_dir, run=run, sequence=tmp / "sequence.csv", rows=rows)


def read(path):
    with open(str(path), newline="") as handle:
        return list(csv.DictReader(handle))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.runs = build_runs(cls.dir)
        r = cls.runs
        cls.res = Path(cls.dir) / "results"
        common = ["--case_run", str(r["run"]), "--shared_run", str(r["shared"]), "--sequence", str(r["sequence"])]
        with contextlib.redirect_stdout(io.StringIO()):  # the modules print their reports; keep the test log short
            analysis.main(common + ["--out", str(cls.res / "analysis")])
            sweep.main(common + ["--out", str(cls.res / "sweep"), "--workers", "1", "--alphas", "0.05", "0.2"])
            exclusion.main(common + ["--out", str(cls.res / "exclusion")])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_the_attack_stage_covers_every_valid_case_of_the_manifest(self):
        rows = self.runs["rows"]
        valid = [r for r in rows if r["valid"]]
        self.assertTrue(0 < len(valid) <= len(rows))
        n_cases = sum(len(inf.load_npz(frame_path(self.runs["run"] / "frames", (SCENE, f)))["case_id"])
                      for f in FRAMES)
        self.assertEqual(n_cases, len(valid))

    def test_analysis_reports_every_condition_for_every_cell_with_valid_frames(self):
        rows = read(self.res / "analysis" / "ap_cells.csv")
        conditions = {r["condition"] for r in rows}
        for c in ("clean_all", "fault_all", "ego_only", "global", "GO11", "LO11_G4", "LO11_G16", "LO11_G64",
                  "global_clean", "GO11_clean", "LO11_G64_clean"):
            self.assertIn(c, conditions)
        for r in rows:
            if r["ap05"] != "":
                self.assertTrue(0. <= float(r["ap05"]) <= 1. and 0. <= float(r["ap07"]) <= 1.)
        contrasts = read(self.res / "analysis" / "contrasts.csv")
        self.assertTrue(any(r["contrast"] == "LO11 - GO11" and r["G"] == "16" and r["thr"] == "05" for r in contrasts))
        self.assertTrue(any(r["contrast"] == "Clean-all - Fault-all" and r["G"] == "0" for r in contrasts))

    def test_the_sweep_scores_every_method_on_the_same_cases(self):
        report = json.loads((self.res / "sweep" / "report.json").read_text())
        self.assertTrue(report["counts_ok"])
        self.assertGreater(report["order_independence_checks"], 0)
        rows = read(self.res / "sweep" / "ap_long.csv")
        groups = {}
        for r in rows:
            groups.setdefault((r["scope"], r["N"], r["placement"], r["size_m"], r["zone"], r["part"]), set()).add(
                (r["n_cases"], r["method"] in ("fault_all",)))
        for key, values in groups.items():
            self.assertEqual(len({v[0] for v in values}), 1, key)
        methods = {r["method"] for r in rows}
        for m in ("global", "local_G1_d0.05", "local_G64_d0.2", "fault_all", "clean_all", "ego_only"):
            self.assertIn(m, methods)
        self.assertEqual({int(r["N"]) for r in rows}, set(range(1, 11)))

    def test_references_do_not_depend_on_the_budget(self):
        rows = [r for r in read(self.res / "sweep" / "ap_long.csv") if r["method"] == "clean_all"
                and r["scope"] == "pooled" and r["zone"] == "whole"]
        by_cell = {}
        for r in rows:
            by_cell.setdefault((r["placement"], r["size_m"]), set()).add(r["ap05"])
        self.assertTrue(all(len(v) == 1 for v in by_cell.values()))

    def test_global_decisions_are_the_same_in_the_analysis_and_in_the_exclusion_diagnostic(self):
        cases = read(self.res / "analysis" / "case_metrics.csv")
        exc = [r for r in read(self.res / "exclusion" / "global_exclusion.csv")
               if r["scope"] == "pooled" and r["sampling"] == "paper_N7"][0]
        self.assertEqual(int(exc["cases"]), len(cases))
        self.assertEqual(int(exc["accepted_attacker"]), sum(c["global_accepted_with_attacker"] == "True" for c in cases))
        self.assertEqual(int(exc["accepted_healthy"]), sum(c["global_accepted_healthy"] == "True" for c in cases))
        self.assertEqual(int(exc["none_accepted"]), sum(c["global_none_accepted"] == "True" for c in cases))
        self.assertEqual(int(exc["cases"]), int(exc["accepted_healthy"]) + int(exc["accepted_attacker"]) +
                         int(exc["none_accepted"]))

    def test_local_exclusion_counts_are_consistent(self):
        for r in read(self.res / "exclusion" / "local_exclusion.csv"):
            self.assertEqual(int(r["target_regions"]), int(r["excluded_attacker"]) + int(r["excluded_other"]) +
                             int(r["not_excluded"]))
            self.assertLessEqual(int(r["cases_all_excluded_attacker"]), int(r["cases"]))

    def test_local_case_shares_give_every_case_the_same_weight(self):
        rows = read(self.res / "exclusion" / "local_exclusion.csv")
        for r in rows:
            cases = int(r["cases"])
            for share, strict in (("source_healthy_case_share", "cases_all_source_healthy"),
                                  ("excluded_attacker_case_share", "cases_all_excluded_attacker")):
                self.assertGreaterEqual(float(r[share]), int(r[strict]) - 1e-5)
                self.assertLessEqual(float(r[share]), cases + 1e-5)
            if r["G"] == "1":
                self.assertAlmostEqual(float(r["source_healthy_case_share"]), int(r["source_healthy"]), places=5)
        out = Path(self.dir) / "case_table"
        out.mkdir(exist_ok=True)
        table = figures.table_exclusion(self.res, out)
        for G in ("1", "64"):
            # column "delta" of local_exclusion.csv (= alpha)
            r = [x for x in rows if x["scope"] == "pooled" and x["G"] == G and float(x["delta"]) == 0.05][0]
            t = [x for x in table if x["method"].startswith("Local G=%s " % G)][0]
            self.assertEqual(t["decisions"], int(r["cases"]))
            self.assertAlmostEqual(t["healthy_triple_accepted"],
                                   100. * float(r["source_healthy_case_share"]) / int(r["cases"]), delta=0.05)

    def test_exclusion_at_the_full_budget_equals_the_diagnostic_at_n10(self):
        exc = self.res / "exclusion"
        full = {r["scope"]: r for r in read(exc / "global_exclusion.csv") if r["sampling"] == "distinct_N10"}
        g = read(exc / "global_exclusion_budget.csv")
        self.assertEqual({int(r["N"]) for r in g}, set(range(1, 11)))
        for r in g:
            if r["N"] == "10":
                for key in ("cases", "accepted_healthy", "accepted_attacker", "none_accepted"):
                    self.assertEqual(r[key], full[r["scope"]][key])
        local = {(r["scope"], r["G"]): r for r in read(exc / "local_exclusion.csv") if float(r["delta"]) == 0.05}
        rows = [r for r in read(exc / "local_exclusion_budget.csv") if r["N"] == "10"]
        self.assertEqual(len(rows), len(local))
        for r in rows:
            for key in ("cases", "target_regions", "source_healthy", "source_healthy_case_share"):
                self.assertEqual(float(r[key]), float(local[(r["scope"], r["G"])][key]))
        out = Path(self.dir) / "budget_figure"
        figures.plot_exclusion_budget(figures.setup_matplotlib(), self.res, out)
        self.assertTrue((out / "exclusion_budget.pdf").is_file())

    def test_a_modified_frame_is_rejected(self):
        tasks, rows, meta, partial, verified = cache.verified_inputs([self.runs["run"]], self.runs["shared"],
                                                                     self.runs["sequence"])
        self.assertFalse(partial)
        path = Path(tasks[0]["case_path"])
        original = path.read_bytes()
        try:
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaises(ValueError):
                cache.load_verified(tasks[0])
        finally:
            path.write_bytes(original)

    def test_figures_are_drawn_from_the_results(self):
        out = Path(self.dir) / "figs"
        with contextlib.redirect_stdout(io.StringIO()):
            figures.main(["--results", str(self.res), "--out", str(out)])
        for name in ("oracle_controlled", "attack_severity", "whole_bev_budget", "target_vs_outside_budget",
                     "margin_sensitivity"):
            self.assertTrue((out / (name + ".pdf")).is_file(), name)
        self.assertTrue((out / "table_n10.csv").is_file())

    def test_per_scene_figures_and_exclusion_table(self):
        out = Path(self.dir) / "per_scene"
        sweep = figures.read_csv(self.res / "sweep" / "ap_long.csv")
        contrasts = figures.read_csv(self.res / "analysis" / "contrasts.csv")
        plt = figures.setup_matplotlib()
        scene = str(SCENE)
        figures.per_scene_outputs(plt, sweep, contrasts, out, scenes=(scene,), results=self.res)
        for name in ("budget_by_scene", "oracle_controlled_by_scene"):
            self.assertTrue((out / (name + ".pdf")).is_file(), name)
        self.assertTrue((out / ("scene_%s" % scene) / "whole_bev_budget.pdf").is_file())
        table = figures.read_csv(out / "table_exclusion_by_scene.csv")
        mean = [r for r in table if r["scene"] == scene and r["method"] == "Local, mean over G"][0]
        local = [float(r["attacker_absent"]) for r in table if r["scene"] == scene and r["method"].startswith("Local G=")]
        self.assertAlmostEqual(float(mean["attacker_absent"]), sum(local) / len(local), delta=0.1)

    def test_the_qualitative_example_is_one_row_drawn_from_the_saved_predictions(self):
        out = Path(self.dir) / "qual"
        r = self.runs
        qualitative.main(["--case_run", str(r["run"]), "--shared_run", str(r["shared"]), "--sequence",
                          str(r["sequence"]), "--out", str(out), "--scene", str(SCENE), "--frame", "0",
                          "--placement", "A", "--size", "4"])
        self.assertTrue((out / "qualitative.pdf").is_file() and (out / "qualitative.png").is_file())


if __name__ == "__main__":
    unittest.main()
