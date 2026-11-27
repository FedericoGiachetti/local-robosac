"""Sampling-budget sweep of Global ROBOSAC and Local ROBOSAC on saved predictions (no detector).

For every valid attack case and every budget N = 1..10 the first N triples of the frame's distinct order (see
``manifest.distinct_order``: sampling without replacement from the generator of the sampled sequence) are the
available predictions. Global ROBOSAC tries them in this order; Local ROBOSAC uses all of them at once. Local
ROBOSAC is evaluated for G = 1, 4, 16, 64 regions and for a grid of consensus margins. Both methods are scored
on the same frames.

Pooled AP@0.5 and AP@0.7 are computed per cell (placement, q) and scope (all scenes pooled, or one scene), for three
populations: the whole BEV, and the ground truth and detections inside / outside the target square (matched again
inside each population; the two spatial APs are not additive).

Two phases keep memory bounded: every frame writes compact per-budget record files, then one budget at a time is
aggregated.
"""
import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cache, manifest
from . import consensus as cons
from .evaluation import Accumulator, polygon_ious, record, selected_record, target_domain
from .boxes import float_prediction
from .inference import SUBSETS, unpack
from .runtime import file_sha256

SCHEMA = "budget-sweep-v1"
BUDGETS = tuple(range(1, 11))
GRIDS = (1, 4, 16, 64)
ALPHAS = (0., .025, .05, .075, .1, .15, .2, .3, .4, .5)
ZONES = (("whole", "in"), ("target", "in"), ("target", "out"))
REFERENCES = ("fault_all", "clean_all", "ego_only")  # fault_all is the paper's Attacked-all (stored name)


def case_predictions(ego, clean, fault, subsets, matrices, order, budgets, alphas):
    """{N: {method: prediction}} of one case, plus the number of order-independence checks done at N = 10."""
    checks = 0
    out = {}
    for n in budgets:
        avail = order[:n]
        preds = {"global": cons.global_robosac(ego, [subsets[SUBSETS[i]] for i in avail])[0]}
        for G in GRIDS:
            for alpha in alphas:
                preds[cons.local_method_id(G, alpha)] = cons.local_robosac(subsets, G, alpha, matrix=matrices[G],
                                                                           available=avail)["prediction"]
        if n == 10:
            # with every triple available the result must not depend on the order in which they were drawn
            for G in GRIDS:
                for alpha in alphas:
                    same = cons.local_robosac(subsets, G, alpha, matrix=matrices[G])["prediction"]
                    stored = preds[cons.local_method_id(G, alpha)]
                    if not all(np.array_equal(x, y) for x, y in zip(stored, same)):
                        raise RuntimeError("Local ROBOSAC depends on the triple order at N=10 (G=%d, alpha=%g)"
                                           % (G, alpha))
                    checks += 1
        preds.update(fault_all=fault, clean_all=clean, ego_only=ego)
        out[n] = preds
    return out, checks


def case_records(case, preds_by_budget, gt, domains):
    """{N: [(key, record)]} with key = (case, zone, part, method); IoUs are shared between identical predictions."""
    out, iou_memo = {}, {}
    for n, preds in preds_by_budget.items():
        recs = []
        for zone, part in ZONES:
            for method, p in preds.items():
                b = float_prediction(p)[0]
                k = (b.shape, b.tobytes())
                if k not in iou_memo:
                    iou_memo[k] = polygon_ious(b, gt)
                recs.append(((case, zone, part, method), selected_record(p, gt, domains[zone], part, iou_memo[k])))
        out[n] = recs
    return out


def save_records(path, records):
    meta, scores, flags, starts, n_gt = [], [], [], [0], []
    for key, rec in records:
        meta.append("|".join(map(str, key)))
        scores.extend(rec[0])
        flags.extend(rec[1].astype(np.uint8) + 2 * rec[2].astype(np.uint8))
        starts.append(len(scores))
        n_gt.append(rec[3])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), meta=np.array(meta), scores=np.array(scores), flags=np.array(flags, np.uint8),
                        starts=np.array(starts), n_gt=np.array(n_gt))


def worker(task):
    started = time.perf_counter()
    shared, value = cache.load_verified(task)
    key = tuple(task["key"])
    order = manifest.distinct_order(*key)
    draws = manifest.triple_draws(key[0], key[1], manifest.N_ITERATIONS)
    if [SUBSETS[i] for i in draws] != [tuple(s) for s in task["sequence"]]:
        raise RuntimeError("the generator does not reproduce the sequence of the manifest")
    gt = np.asarray(shared["gt"], float)
    ego, clean = unpack(shared, "ego_only"), unpack(shared, "clean_all")
    budgets, alphas = task["budgets"], tuple(task["alphas"])
    memo = {}
    saved = {n: [] for n in budgets}
    checks, cases = 0, 0
    for row in task["rows"]:
        if not row["valid"]:
            continue
        subsets = cache.frame_inputs(shared, value, row)
        fault = unpack(value, "fault_all", row["case_id"])
        matrices = {G: cons.regional_matrix(subsets, G, memo) for G in GRIDS}
        domains = {"whole": None, "target": target_domain((row["centre_x"], row["centre_y"]), row["size_m"])}
        preds, n_checks = case_predictions(ego, clean, fault, subsets, matrices, order, budgets, alphas)
        checks += n_checks
        recs = case_records(row["case_id"], preds, gt, domains)
        for n in budgets:
            saved[n].extend(recs[n])
        cases += 1
    for n in budgets:
        save_records(Path(task["out"]) / "frames" / ("N%03d" % n) / ("%d_%d.npz" % key), saved[n])
    return dict(key=key, seconds=time.perf_counter() - started, cases=cases, order_checks=checks)


def aggregate(out, tasks, rows, budgets):
    """Pooled AP per budget, cell, scope, zone and method -> ap_long.csv."""
    bycase = {r["case_id"]: r for r in rows}
    out = Path(out)
    fields = ["scope", "N", "placement", "size_m", "zone", "part", "method", "n_cases", "n_gt", "ap05", "ap07"]
    counts = {}
    with open(str(out / "ap_long.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for n in budgets:
            acc = Accumulator()
            for t in tasks:
                path = out / "frames" / ("N%03d" % n) / ("%d_%d.npz" % tuple(t["key"]))
                with np.load(str(path), allow_pickle=False) as archive:
                    a = {nm: archive[nm] for nm in archive.files}
                for i, k in enumerate(a["meta"]):
                    case, zone, part, method = k.split("|")
                    r = bycase[int(case)]
                    meta = dict(scene=r["scene"], placement=r["placement"], size_m=r["size_m"], zone=zone, part=part,
                                method=method)
                    lo, hi = a["starts"][i:i + 2]
                    f = a["flags"][lo:hi]
                    acc.add(meta, (a["scores"][lo:hi], (f & 1) > 0, (f & 2) > 0, int(a["n_gt"][i])))
            n_rows = 0
            for r in acc.rows():
                writer.writerow(dict(N=n, **{k: r[k] for k in fields if k != "N"}))
                n_rows += 1
            counts[str(n)] = n_rows
            print("aggregated budget", n, flush=True)
    return counts


def git_head():
    if os.environ.get("EXPORTED_COMMIT"):
        return os.environ["EXPORTED_COMMIT"]
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                       universal_newlines=True).strip()
    except Exception:
        return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case_run", nargs="+", required=True, help="attack run directories (may split the frames)")
    p.add_argument("--shared_run", required=True, help="clean run directory")
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_frames", type=int, help="smoke test on a subset of frames")
    p.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    p.add_argument("--alphas", "--deltas", dest="alphas", nargs="+", type=float, default=list(ALPHAS),
                   help="consensus margins alpha (--deltas: former name, still accepted)")
    a = p.parse_args(argv)
    budgets, alphas = tuple(a.budgets), tuple(a.alphas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    tasks, rows, meta, partial, verified = cache.verified_inputs(a.case_run, a.shared_run, a.sequence)
    if partial:
        raise ValueError("partial input")
    if a.max_frames:
        tasks = tasks[::max(1, len(tasks) // a.max_frames)][:a.max_frames]
    for t in tasks:
        t.update(out=str(out), budgets=budgets, alphas=alphas)
    for n in budgets:
        (out / "frames" / ("N%03d" % n)).mkdir(parents=True)
    methods = ["global"] + [cons.local_method_id(G, alpha) for G in GRIDS for alpha in alphas] + list(REFERENCES)
    # "deltas": key of the committed config.json/report.json (on-disk schema)
    config = dict(schema=SCHEMA, methods=methods, budgets=budgets, deltas=alphas, grids=GRIDS,
                  verified_inputs=verified, sha256=dict(sweep=file_sha256(__file__),
                                                        consensus=file_sha256(Path(__file__).with_name("consensus.py"))),
                  git_head=git_head(), frames=len(tasks), engineering_only=bool(a.max_frames))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    stats = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, r in enumerate(pool.map(worker, tasks, chunksize=1), 1):
            stats.append(r)
            print("sweep %d/%d %s %.1fs elapsed %.1fs" % (i, len(tasks), r["key"], r["seconds"],
                                                         time.perf_counter() - start), flush=True)
    counts = aggregate(out, tasks, rows, budgets)
    cases = sum(r["cases"] for r in stats)
    expected_cases = sum(r["valid"] for r in rows)
    report = dict(config, status="completed", cases=cases, expected_cases=expected_cases,
                  counts_ok=None if a.max_frames else cases == expected_cases,
                  order_independence_checks=sum(r["order_checks"] for r in stats), rows_per_budget=counts,
                  seconds=time.perf_counter() - start, workers=a.workers)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["counts_ok"] is False:
        raise SystemExit("case count differs from the manifest")


if __name__ == "__main__":
    main()
