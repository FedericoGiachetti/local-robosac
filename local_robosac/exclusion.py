"""Does the consensus exclude the attacker? A diagnostic on saved predictions (no detector).

The attacker's identity is used here only to read the decisions; neither method receives it.

Global ROBOSAC takes one decision per frame. For each valid case, the accepted triple is classified as healthy
(without the attacker), with the attacker, or none was accepted and the output is the ego-only prediction. This is
done for two ways of sampling the triples: the seven draws with replacement of the original ROBOSAC code
(``paper_N7``), and the ten triples in the distinct order of the budget sweep (``distinct_N10``; the first
acceptance within the budget).

Local ROBOSAC takes one decision per region. For the regions that share positive area with the target square, a region
counts as excluding the attacker when the best leave-one-out hypothesis k* is the attacker and its margin reaches alpha;
the source triple of a region is healthy when it does not contain the attacker. Counts are given per number of
regions G and per consensus margin alpha (column ``delta`` of local_exclusion.csv), with all ten triples available.

Regions can be counted in two ways. The plain counts add up the target regions of all cases, so a case with more
target regions weighs more. The ``*_case_share`` columns add up, over the cases, the fraction of the target regions of
each case; divided by the number of cases they give every case the same weight, as for Global ROBOSAC.

Sampling budget (paper Fig. 7). Both methods are also diagnosed for every budget N = 1..10, using the first N triples of
the distinct order of the budget sweep and, for Local ROBOSAC, the consensus margin of the experiments.
``global_exclusion_budget.csv`` has the Global counts per N; ``local_exclusion_budget.csv`` has, per N and G, the target
regions, those with a healthy source triple and their case share. At N = 10 they equal the ``distinct_N10`` rows of
global_exclusion.csv and the rows of local_exclusion.csv with that margin.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import cache, manifest
from . import consensus as cons
from .geometry import regions_meeting_square
from .inference import SUBSETS, unpack

ALPHAS = (0., .025, .05, .075, .1, .15, .2, .3, .4, .5)
GRIDS = (1, 4, 16, 64)
GLOBAL_FIELDS = ("cases", "accepted_healthy", "accepted_attacker", "none_accepted")
LOCAL_FIELDS = ("cases", "target_regions", "excluded_attacker", "excluded_other", "not_excluded", "source_healthy",
                "cases_all_excluded_attacker", "cases_all_source_healthy")
SHARE_FIELDS = ("excluded_attacker_case_share", "source_healthy_case_share")
BUDGETS = tuple(range(1, 11))
BUDGET_FIELDS = ("cases", "target_regions", "source_healthy")


def worker(task):
    shared, case_value = cache.load_verified(task)
    seq = [tuple(s) for s in task["sequence"]]
    scene = int(shared["scene"])
    order = manifest.distinct_order(scene, int(shared["frame"]))
    ego = unpack(shared, "ego_only")
    attacker = int(shared["attacker"])
    has_attacker = np.array([attacker in s for s in SUBSETS])
    global_counts = defaultdict(lambda: np.zeros(len(GLOBAL_FIELDS), np.int64))
    local_counts = defaultdict(lambda: np.zeros(len(LOCAL_FIELDS), np.int64))
    local_shares = defaultdict(lambda: np.zeros(len(SHARE_FIELDS)))
    global_budget = defaultdict(lambda: np.zeros(len(GLOBAL_FIELDS), np.int64))
    local_budget = defaultdict(lambda: np.zeros(len(BUDGET_FIELDS), np.int64))
    budget_shares = defaultdict(float)
    memo = {}
    for row in task["rows"]:
        if not row["valid"]:
            continue
        subsets = cache.frame_inputs(shared, case_value, row)
        for name, triples in (("paper_N7", seq), ("distinct_N10", [SUBSETS[i] for i in order])):
            t = cons.global_robosac(ego, [subsets[s] for s in triples])[1]
            global_counts[(name, scene)] += [1, int(t is not None and attacker not in triples[t]),
                                             int(t is not None and attacker in triples[t]), int(t is None)]
        # Global stops at the first accepted triple: the decision at budget N follows from the one at N = 10
        triples = [SUBSETS[i] for i in order]
        first = cons.global_robosac(ego, [subsets[s] for s in triples])[1]
        for n in BUDGETS:
            t = first if first is not None and first < n else None
            global_budget[(n, scene)] += [1, int(t is not None and attacker not in triples[t]),
                                          int(t is not None and attacker in triples[t]), int(t is None)]
        centre = (row["centre_x"], row["centre_y"])
        for G in GRIDS:
            matrix = cons.regional_matrix(subsets, G, memo)
            target = regions_meeting_square(G, centre, row["size_m"])
            for alpha in ALPHAS:
                excluded, kstar, _, source, _ = cons.decide(matrix, alpha)
                e_att = excluded & (kstar == attacker)
                e_oth = excluded & (kstar != attacker)
                healthy = ~has_attacker[source]
                local_counts[(scene, G, alpha)] += [1, int(target.sum()), int((e_att & target).sum()),
                                                int((e_oth & target).sum()), int((~excluded & target).sum()),
                                                int((healthy & target).sum()), int(bool(e_att[target].all())),
                                                int(bool(healthy[target].all()))]
                local_shares[(scene, G, alpha)] += [(e_att & target).sum() / float(target.sum()),
                                                (healthy & target).sum() / float(target.sum())]
            for n in BUDGETS:
                healthy = ~has_attacker[cons.decide(matrix, cons.MARGIN, order[:n])[3]]
                local_budget[(scene, G, n)] += [1, int(target.sum()), int((healthy & target).sum())]
                budget_shares[(scene, G, n)] += (healthy & target).sum() / float(target.sum())
    return dict(g={k: v.tolist() for k, v in global_counts.items()},
                l={k: v.tolist() for k, v in local_counts.items()},
                s={k: v.tolist() for k, v in local_shares.items()},
                gb={k: v.tolist() for k, v in global_budget.items()},
                lb={k: v.tolist() for k, v in local_budget.items()},
                sb=dict(budget_shares))


def summarize(results):
    g_tot = defaultdict(lambda: np.zeros(len(GLOBAL_FIELDS), np.int64))
    l_tot = defaultdict(lambda: np.zeros(len(LOCAL_FIELDS), np.int64))
    s_tot = defaultdict(lambda: np.zeros(len(SHARE_FIELDS)))
    for r in results:
        for (name, scene), v in r["g"].items():
            for scope in (str(scene), "pooled"):
                g_tot[(name, scope)] += v
        for (scene, G, alpha), v in r["l"].items():
            for scope in (str(scene), "pooled"):
                l_tot[(scope, G, alpha)] += v
        for (scene, G, alpha), v in r["s"].items():
            for scope in (str(scene), "pooled"):
                s_tot[(scope, G, alpha)] += v
    g_rows = [dict(sampling=k[0], scope=k[1], **dict(zip(GLOBAL_FIELDS, map(int, v))))
              for k, v in sorted(g_tot.items())]
    l_rows = []
    for k, v in sorted(l_tot.items()):
        # column "delta" (= alpha) of the committed local_exclusion.csv
        row = dict(scope=k[0], G=k[1], delta=k[2], **dict(zip(LOCAL_FIELDS, map(int, v))))
        row.update(zip(SHARE_FIELDS, (round(float(x), 6) for x in s_tot[k])))
        l_rows.append(row)
    return g_rows, l_rows


def summarize_budget(results):
    """Rows of the two per-budget files, per scene and pooled."""
    g_tot = defaultdict(lambda: np.zeros(len(GLOBAL_FIELDS), np.int64))
    l_tot = defaultdict(lambda: np.zeros(len(BUDGET_FIELDS), np.int64))
    s_tot = defaultdict(float)
    for r in results:
        for (n, scene), v in r["gb"].items():
            for scope in (str(scene), "pooled"):
                g_tot[(scope, n)] += v
        for (scene, G, n), v in r["lb"].items():
            for scope in (str(scene), "pooled"):
                l_tot[(scope, n, G)] += v
                s_tot[(scope, n, G)] += r["sb"][(scene, G, n)]
    g_rows = [dict(scope=k[0], N=k[1], **dict(zip(GLOBAL_FIELDS, map(int, v)))) for k, v in sorted(g_tot.items())]
    l_rows = []
    for k, v in sorted(l_tot.items()):
        row = dict(scope=k[0], N=k[1], G=k[2], delta=cons.MARGIN, **dict(zip(BUDGET_FIELDS, map(int, v))))
        row["source_healthy_case_share"] = round(float(s_tot[k]), 6)
        l_rows.append(row)
    return g_rows, l_rows


def write(path, rows):
    with open(str(path), "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case_run", nargs="+", required=True)
    p.add_argument("--shared_run", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", default=os.environ.get("ROBOSAC_RESULT_DIR"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    if not a.out:
        p.error("provide --out or ROBOSAC_RESULT_DIR")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, rows, meta, partial, verified = cache.verified_inputs(a.case_run, a.shared_run, a.sequence)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(worker, tasks, chunksize=1))
    else:
        results = [worker(t) for t in tasks]
    g_rows, l_rows = summarize(results)
    write(out / "global_exclusion.csv", g_rows)
    write(out / "local_exclusion.csv", l_rows)
    g_budget, l_budget = summarize_budget(results)
    write(out / "global_exclusion_budget.csv", g_budget)
    write(out / "local_exclusion_budget.csv", l_budget)
    # "deltas": key of the committed report.json
    report = dict(schema="exclusion-v1", frames=len(tasks), verified_inputs=verified,
                  manifest_sha256=meta["sha256"], deltas=list(ALPHAS), grids=list(GRIDS))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([r for r in g_rows if r["scope"] == "pooled"], indent=1))


if __name__ == "__main__":
    main()
