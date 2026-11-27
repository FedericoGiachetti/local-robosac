"""Average precision of saved predictions, pooled over frames, and its split inside / outside the target square.

Matching follows the best-ground-truth-first greedy rule of the authors' ``tpfp_default`` and the AP uses the
precision-envelope area (as ``average_precision``). Unlike the authors' ``cal_local_mAP``, frames without
detections or without ground truth are kept: their missed objects and false positives count.

AP is *pooled*: detections and ground truth of all frames of a group are put together and one AP is computed;
frame-level APs are never averaged. Spatial APs (inside / outside the target) are matched again inside each
population and are not additive.
"""
from collections import defaultdict

import numpy as np
from shapely.geometry import Polygon

from . import geometry
from .boxes import float_prediction


def polygon_ious(pred, gt):
    p = [Polygon(b) for b in np.asarray(pred, dtype=np.float32).reshape(-1, 4, 2)]
    g = [Polygon(b) for b in np.asarray(gt, dtype=np.float32).reshape(-1, 4, 2)]
    return np.asarray([[a.intersection(b).area / a.union(b).area for b in g] for a in p],
                      dtype=np.float32).reshape(len(p), len(g))


def match(pred, scores, gt, threshold, ious=None):
    """Greedy matching by decreasing score; returns (true-positive flag per box, found flag per ground-truth box)."""
    tp, found = np.zeros(len(pred), bool), np.zeros(len(gt), bool)
    if not len(pred) or not len(gt):
        return tp, found
    ious = polygon_ious(pred, gt) if ious is None else ious
    best = ious.argmax(axis=1)
    for k in np.argsort(-np.asarray(scores)):
        j = best[k]
        if ious[k, j] >= threshold and not found[j]:
            tp[k], found[j] = True, True
    return tp, found


def average_precision(scores, tp, n_gt):
    """AP from detection scores, true-positive flags and the number of ground-truth boxes (area under the envelope)."""
    order = np.argsort(-np.asarray(scores, np.float64))
    hit = np.asarray(tp, bool)[order]
    if not n_gt or not len(hit):
        return 0.0
    tp, fp = np.cumsum(hit.astype(np.float64)), np.cumsum((~hit).astype(np.float64))
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, np.finfo(np.float32).eps)
    mr, mp = np.r_[0, recall, 1], np.r_[0, precision, 0]
    mp = np.maximum.accumulate(mp[::-1])[::-1]
    ix = np.flatnonzero(mr[1:] != mr[:-1])
    return float(np.float32(np.sum((mr[ix + 1] - mr[ix]) * mp[ix + 1])))


def record(pred, gt, ious=None):
    """(scores, tp@0.5, tp@0.7) of one prediction against all ground truth of its frame."""
    b, s = float_prediction(pred)
    if ious is None and len(b) and len(gt):
        ious = polygon_ious(b, gt)
    t5, _ = match(b, s, gt, .5, ious)
    t7, _ = match(b, s, gt, .7, ious)
    return s.astype(np.float64), t5, t7


def pooled_ap(recs):
    """recs: list of (scores, tp05, tp07, n_gt) -> (AP@0.5, AP@0.7, number of ground-truth boxes)."""
    if not recs:
        return None, None, 0
    s = np.concatenate([r[0] for r in recs])
    t5 = np.concatenate([r[1] for r in recs])
    t7 = np.concatenate([r[2] for r in recs])
    n_gt = int(sum(r[3] for r in recs))
    return average_precision(s, t5, n_gt), average_precision(s, t7, n_gt), n_gt


# ---- spatial populations ---------------------------------------------------------------------------------------

def target_domain(centre, q):
    return dict(centre=[float(centre[0]), float(centre[1])], q=float(q))


def inside_mask(boxes, domain):
    """True for boxes whose centre lies in the target square (``domain`` None: every box)."""
    if domain is None:
        return np.ones(len(boxes), bool)
    return geometry.in_square(geometry.box_centres(boxes), domain["centre"], domain["q"])


def selected_record(pred, gt, domain, part, ious):
    """Record of the boxes and ground truth of one population ('in' or 'out' of ``domain``), matched again inside it.

    ``ious``: IoU matrix of the whole prediction against all ground truth of the frame.
    """
    b, s = float_prediction(pred)
    pi = inside_mask(b, domain)
    gi = inside_mask(gt, domain)
    if part == "out":
        pi, gi = ~pi, ~gi
    iou = ious[np.ix_(np.flatnonzero(pi), np.flatnonzero(gi))]
    return (s[pi].astype(float), match(b[pi], s[pi], gt[gi], .5, iou)[0],
            match(b[pi], s[pi], gt[gi], .7, iou)[0], int(gi.sum()))


KEYS = ("scope", "placement", "size_m", "zone", "part", "method")


class Accumulator(object):
    """Collects records per (scope, cell, zone, part, method) and returns pooled AP rows.

    ``scope`` is 'pooled' (all scenes together) or a scene id.
    """

    def __init__(self):
        self.data = defaultdict(lambda: dict(recs=[], cases=0))

    def add(self, meta, rec):
        for scope in ("pooled", str(meta["scene"])):
            key = tuple(dict(meta, scope=scope)[k] for k in KEYS)
            acc = self.data[key]
            acc["recs"].append(rec)
            acc["cases"] += 1

    def rows(self):
        for key, acc in sorted(self.data.items()):
            a5, a7, n_gt = pooled_ap(acc["recs"])
            row = dict(zip(KEYS, key))
            row.update(n_cases=acc["cases"], n_gt=n_gt, ap05=None if not n_gt else a5, ap07=None if not n_gt else a7)
            yield row
