"""Privileged oracles on saved predictions: Global Oracle (GO11) and Local Oracle (LO11).

Both oracles use the ground truth and know the attacker; they are reference points, not implementable defences.
They choose among the *same 11 complete predictions* of a frame: the ego-only prediction and the ten triples of
collaborators (the triples that contain the attacker are taken from the attacked run, the others are unaffected by
the attack).

- GO11 picks one candidate for the whole frame.
- LO11 picks one candidate for every region of the G grid, assembles the boxes by box centre and applies the
  detector's NMS once.

Candidates are scored with the utility TP - FP - FN at IoU 0.5 (frame level for GO11, region level for LO11: TP and
FP are attributed to the region of the box centre, FN to the region of the ground-truth centre). Each whole
candidate is matched once against all ground truth of the frame. Frames without ground truth are well defined:
the utility is -FP.
Ties are broken by (1) the score-weighted utility sum(score of TP) - sum(score of FP), (2) candidates without the
attacker first, (3) fixed candidate order (ego-only first, then triples in lexicographic order).
"""
import contextlib
import io

import numpy as np

from . import PEERS
from .boxes import original_nms
from .consensus import SUBSETS
from .evaluation import match, polygon_ious
from .geometry import GRIDS, region_ids

NMS_IOU = 0.01  # threshold of the detector's NMS


def centres(boxes):
    return np.asarray(boxes, np.float64).reshape(-1, 4, 2).mean(1)


class Candidate(object):
    """One complete prediction scored against the ground truth of its frame."""

    def __init__(self, name, boxes, scores, has_attacker, order, gt):
        self.name, self.order, self.has_attacker = name, order, has_attacker
        self.boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 2)
        self.scores = np.asarray(scores, np.float64)
        ious = polygon_ious(self.boxes, gt) if len(self.boxes) and len(gt) else None
        self.tp, self.found = match(self.boxes, self.scores, gt, .5, ious)
        self.centres = centres(self.boxes)

    def total(self):
        """(utility, score-weighted utility) of the whole prediction."""
        return (int(self.tp.sum()) - int((~self.tp).sum()) - int((~self.found).sum()),
                float(self.scores[self.tp].sum() - self.scores[~self.tp].sum()))

    def regional(self, grid, gt_region, n_regions):
        """Per-region TP, FP, FN, score-weighted utility and the region id of every box."""
        reg = region_ids(self.centres, grid)[0] if len(self.boxes) else np.zeros(0, int)
        tp = np.bincount(reg[self.tp], minlength=n_regions)
        fp = np.bincount(reg[~self.tp], minlength=n_regions)
        fn = np.bincount(gt_region[~self.found], minlength=n_regions) if len(gt_region) else np.zeros(n_regions, int)
        sw = (np.bincount(reg[self.tp], weights=self.scores[self.tp], minlength=n_regions)
              - np.bincount(reg[~self.tp], weights=self.scores[~self.tp], minlength=n_regions))
        return tp, fp, fn, sw, reg


def best(candidates, utility, score_utility):
    """Candidate with the highest utility; ties by score utility, then no attacker, then fixed order."""
    def key(c):
        return (-utility[c.name], -round(score_utility[c.name], 9), 1 if c.has_attacker else 0, c.order)
    return min(candidates, key=key)


def build_candidates(ego, subsets, attacker, gt):
    """ego: (boxes, scores); subsets: {triple: prediction} for the ten triples (attacked where needed)."""
    candidates = [Candidate("ego", ego[0], ego[1], has_attacker=False, order=0, gt=gt)]
    for k, s in enumerate(SUBSETS):
        p = subsets[s]
        candidates.append(Candidate("S" + "".join(map(str, s)), p[0], p[1], has_attacker=attacker in s,
                                    order=k + 1, gt=gt))
    return candidates


def nms_keep(boxes, scores, threshold=NMS_IOU):
    if not len(boxes):
        return np.arange(len(boxes))
    with contextlib.redirect_stdout(io.StringIO()):
        kept = sorted(original_nms()(boxes, scores, threshold=threshold))
    return np.asarray(kept, int)


def assemble(by_name, region_source, region_of_boxes):
    """Union of the boxes of every region taken from its selected candidate (ownership by box centre)."""
    boxes, scores = [], []
    for name in sorted(set(region_source.tolist())):
        c = by_name[name]
        if not len(c.boxes):
            continue
        sel = np.flatnonzero(region_source[region_of_boxes[name]] == name)
        boxes.append(c.boxes[sel])
        scores.append(c.scores[sel])
    if not boxes:
        return np.zeros((0, 4, 2)), np.zeros(0)
    return np.concatenate(boxes), np.concatenate(scores)


def global_oracle(candidates):
    """GO11: the candidate with the highest frame utility among the 11."""
    totals = {c.name: c.total() for c in candidates}
    return best(candidates, {k: v[0] for k, v in totals.items()}, {k: v[1] for k, v in totals.items()})


def local_oracle(candidates, gt, num_regions):
    """LO11 on a grid of ``num_regions`` regions: per-region best candidate, assembled and passed through the NMS."""
    grid = GRIDS[num_regions]
    n = grid[0] * grid[1]
    gt_region = region_ids(centres(gt), grid)[0] if len(gt) else np.zeros(0, int)
    stats, regions = {}, {}
    for c in candidates:
        tp, fp, fn, sw, reg = c.regional(grid, gt_region, n)
        stats[c.name] = (tp - fp - fn, sw)
        regions[c.name] = reg
    source = np.empty(n, "U8")
    for r in range(n):
        utility = {k: int(v[0][r]) for k, v in stats.items()}
        score_utility = {k: float(v[1][r]) for k, v in stats.items()}
        source[r] = best(candidates, utility, score_utility).name
    by_name = {c.name: c for c in candidates}
    boxes, scores = assemble(by_name, source, regions)
    keep = nms_keep(boxes, scores)
    return dict(source=source, prediction=(boxes[keep], scores[keep]))


def oracles(ego, subsets, attacker, gt, grids=(4, 16, 64)):
    """GO11 and LO11 (for every G in ``grids``) of one frame and attack."""
    if attacker not in PEERS:
        raise ValueError("the attacker must be one of the collaborators")
    gt = np.asarray(gt, np.float64).reshape(-1, 4, 2)
    candidates = build_candidates(ego, subsets, attacker, gt)
    go = global_oracle(candidates)
    return dict(GO11=dict(prediction=(go.boxes, go.scores), name=go.name),
                LO11={G: local_oracle(candidates, gt, G) for G in grids})
