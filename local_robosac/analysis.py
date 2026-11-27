"""Attack severity, Global ROBOSAC and oracles of the sampled configuration, from saved predictions only.

Per valid attack case (cell = placement x target size q) and per frame it evaluates, with the sequence of seven
sampled triples of the frame (original ROBOSAC sampling, with replacement):
  Clean-all, Attacked-all (``fault_all``, no defence), Ego-only, Global ROBOSAC, Global Oracle (GO11) and Local
  Oracle (LO11) for G = 4, 16, 64 regions.
Attack-free controls are computed once per frame on the clean predictions and pooled over the valid frames of each
cell: Global ROBOSAC, GO11 and LO11 without attack, which show the selection advantage that exists without any
attack.

AP is pooled (AP@0.5 and AP@0.7) per cell over its valid frames, over the three scenes together (detections and
ground truth of all frames, not a mean of scene APs) and per scene. Contrasts are differences of pooled APs within the
cell, in percentage points. The oracles use ground truth and the attacker's identity by design.
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cache
from .consensus import global_robosac
from .evaluation import pooled_ap, record
from .inference import unpack
from .oracles import oracles
from .runtime import file_sha256

SCHEMA = "attack-analysis-v1"
GRIDS = (4, 16, 64)
# Contrast ids written to contrasts.csv (frozen); Fault-all is the paper's Attacked-all.
CONTRASTS = (("Clean-all - Fault-all", "clean_all", "fault_all"),
             ("Global ROBOSAC - Fault-all", "global", "fault_all"),
             ("Global ROBOSAC - Ego-only", "global", "ego_only"),
             ("Global Oracle - Fault-all", "GO11", "fault_all"))
GRID_CONTRASTS = (("LO11 - GO11", "LO11_G{G}", "GO11"),
                  ("LO11 - GO11 clean", "LO11_G{G}_clean", "GO11_clean"))


def analyze_frame(task):
    """Records of one frame: attack-free controls and every valid case."""
    shared, case_value = cache.load_verified(task)
    attacker = int(shared["attacker"])
    gt = np.asarray(shared["gt"], np.float64).reshape(-1, 4, 2)
    n_gt = len(gt)
    seq = [tuple(s) for s in task["sequence"]]
    ego, clean_all = unpack(shared, "ego_only"), unpack(shared, "clean_all")
    clean_subsets = cache.frame_inputs(shared, None, None)
    key = (int(shared["scene"]), int(shared["frame"]))
    # attack-free controls of the frame
    frame_rec = {"ego_only": record(ego, gt) + (n_gt,), "clean_all": record(clean_all, gt) + (n_gt,)}
    frame_rec["global_clean"] = record(global_robosac(ego, [clean_subsets[s] for s in seq])[0], gt) + (n_gt,)
    o = oracles(ego, clean_subsets, attacker, gt, GRIDS)
    frame_rec["GO11_clean"] = record(o["GO11"]["prediction"], gt) + (n_gt,)
    for G in GRIDS:
        frame_rec["LO11_G%d_clean" % G] = record(o["LO11"][G]["prediction"], gt) + (n_gt,)
    case_recs, case_rows = [], []
    for row in task["rows"]:
        if not row["valid"]:
            continue
        cell = (row["placement"], row["size_m"])
        subsets = cache.frame_inputs(shared, case_value, row)
        fault = unpack(case_value, "fault_all", row["case_id"])
        o = oracles(ego, subsets, attacker, gt, GRIDS)
        accepted_pred, accepted = global_robosac(ego, [subsets[s] for s in seq])
        preds = {"clean_all": clean_all, "fault_all": fault, "ego_only": ego, "global": accepted_pred,
                 "GO11": o["GO11"]["prediction"]}
        preds.update({"LO11_G%d" % G: o["LO11"][G]["prediction"] for G in GRIDS})
        for name, pred in preds.items():
            case_recs.append((cell, name, key[0], record(pred, gt) + (n_gt,)))
        case_rows.append(dict(scene=key[0], frame=key[1], case_id=row["case_id"], placement=cell[0],
                              size_m=cell[1], attacker=attacker, n_gt=n_gt,
                              global_accepted_triple=None if accepted is None else "".join(map(str, seq[accepted])),
                              global_accepted_with_attacker=bool(accepted is not None and attacker in seq[accepted]),
                              global_accepted_healthy=bool(accepted is not None and attacker not in seq[accepted]),
                              global_none_accepted=accepted is None, GO11_choice=o["GO11"]["name"]))
    return dict(key=key, frame_rec=frame_rec, case_recs=case_recs, case_rows=case_rows)


def aggregate(results):
    """Pooled AP per (cell, condition, scope) and the contrasts; every cell uses its own valid frames."""
    case = defaultdict(list)          # (cell, condition, scene) -> records
    frames_of = defaultdict(set)      # cell -> {(scene, frame)}
    frame_rec = {}
    for r in results:
        frame_rec[r["key"]] = r["frame_rec"]
        for cell, cond, scene, rec in r["case_recs"]:
            case[(cell, cond, scene)].append(rec)
        for row in r["case_rows"]:
            frames_of[(row["placement"], row["size_m"])].add((row["scene"], row["frame"]))
    cells = sorted(frames_of)
    conditions = sorted({k[1] for k in case})
    frame_conditions = sorted({c for fr in frame_rec.values() for c in fr})
    scene_ids = sorted({f[0] for fs in frames_of.values() for f in fs})
    scopes = ["pooled"] + scene_ids
    ap, rows = {}, []
    for cell in cells:
        frames = sorted(frames_of[cell])
        for scope in scopes:
            scenes = scene_ids if scope == "pooled" else (scope,)
            n_frames = sum(1 for f in frames if f[0] in scenes)
            if not n_frames:
                continue
            groups = [(c, [x for sc in scenes for x in case.get((cell, c, sc), [])]) for c in conditions]
            groups += [(c, [frame_rec[f][c] for f in frames if f[0] in scenes and c in frame_rec[f]])
                       for c in frame_conditions]
            for cond, recs in groups:
                a5, a7, ng = pooled_ap(recs)
                ap[(cell, cond, scope)] = (a5, a7)
                rows.append(dict(scope=str(scope), placement=cell[0], size_m=cell[1], condition=cond,
                                 n_frames=n_frames, n_gt=ng, ap05=a5, ap07=a7))
    contrasts = []
    for cell in cells:
        for scope in scopes:
            if (cell, "fault_all", scope) not in ap:
                continue
            n_frames = sum(1 for f in frames_of[cell] if scope == "pooled" or f[0] == scope)

            def add(label, first, second, G):
                for thr, idx in (("05", 0), ("07", 1)):
                    a, b = ap.get((cell, first, scope)), ap.get((cell, second, scope))
                    if a is None or b is None or a[idx] is None or b[idx] is None:
                        continue
                    contrasts.append(dict(scope=str(scope), placement=cell[0], size_m=cell[1], G=G, contrast=label,
                                          thr=thr, value=100. * (a[idx] - b[idx]), n_frames=n_frames))
            for label, first, second in CONTRASTS:
                add(label, first, second, 0)
            for G in GRIDS:
                for label, first, second in GRID_CONTRASTS:
                    add(label, first.format(G=G), second, G)
    return rows, contrasts, frames_of


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def validity_table(manifest_rows):
    """Valid and invalid placements per scene, placement and q, with the reasons of the invalid ones."""
    out = defaultdict(lambda: dict(rows=0, valid=0))
    reasons = defaultdict(int)
    for r in manifest_rows:
        k = (r["scene"], r["placement"], r["size_m"])
        out[k]["rows"] += 1
        out[k]["valid"] += int(r["valid"])
        if not r["valid"]:
            reasons[k + (r["invalid_reason"],)] += 1
    return [dict(scene=k[0], placement=k[1], size_m=k[2], rows=v["rows"], valid=v["valid"],
                 invalid=v["rows"] - v["valid"],
                 reasons=";".join("%s=%d" % (kk[3], n) for kk, n in sorted(reasons.items()) if kk[:3] == k))
            for k, v in sorted(out.items())]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case_run", nargs="+", required=True, help="attack run directories (may split the frames)")
    p.add_argument("--shared_run", required=True, help="clean run directory")
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", default=os.environ.get("ROBOSAC_RESULT_DIR"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--allow_partial", action="store_true", help="smoke tests on a subset of frames")
    a = p.parse_args(argv)
    if not a.out:
        p.error("provide --out or ROBOSAC_RESULT_DIR")
    started = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise FileExistsError("refusing to overwrite an analysis report")
    tasks, rows, meta, partial, verified = cache.verified_inputs(a.case_run, a.shared_run, a.sequence,
                                                                 a.allow_partial)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(analyze_frame, tasks, chunksize=1))
    else:
        results = [analyze_frame(t) for t in tasks]
    ap_rows, contrasts, frames_of = aggregate(results)
    case_rows = [c for r in results for c in r["case_rows"]]
    write_csv(out / "ap_cells.csv", ap_rows)
    write_csv(out / "contrasts.csv", contrasts)
    write_csv(out / "case_metrics.csv", case_rows)
    write_csv(out / "validity.csv", validity_table(rows))
    report = dict(schema=SCHEMA, verified_inputs=verified, partial=partial, frames=len(tasks), cases=len(case_rows),
                  manifest_sha256=meta["sha256"], contrasts_sha256=file_sha256(out / "contrasts.csv"),
                  seconds=time.perf_counter() - started)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
