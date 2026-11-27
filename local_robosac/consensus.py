"""Global ROBOSAC and Local ROBOSAC on decoded predictions.

Both methods work on the complete predictions ``Y_t`` of the sampled collaborator triples (one decoder call per
triple, fusion and post-processing unchanged). Neither uses ground truth, the identity of the attacker or the
location of the target.

Global ROBOSAC (Li et al.): the triples are tried in order; the first one whose prediction agrees with the
ego-only prediction (Jaccard >= 0.3 with the authors' matcher) is accepted; if none agrees within the budget the
ego-only prediction is the output. One decision for the whole scene, no extra NMS.

Local ROBOSAC (this work): leave-one-out multi-sample consensus per region.
1. The BEV is split into G equal square regions; a box belongs to the region of its centre.
2. For every teammate k of the five collaborators, the available triples without k (T_k) are compared pairwise
   inside the region (symmetric Jaccard); C_r(k), the consensus score of Eq. 3, is their mean agreement. A
   hypothesis needs |T_k| >= 2.
3. Let k*_r be the hypothesis with the highest score and m_r its margin over the runner-up (Eq. 4). If
   m_r >= alpha (the consensus margin), k*_r is excluded and the eligible triples E_r are the available triples
   without k*_r; otherwise every available triple is eligible.
4. The region takes the boxes of the medoid t*_r of E_r (Eq. 5): the eligible triple whose regional prediction has
   the highest mean agreement with the other eligible triples (ties: first triple in lexicographic order).
5. The boxes selected region by region are concatenated and the detector's NMS is applied once to remove
   duplicates across region borders.
The ego-only prediction is not used by Local ROBOSAC.
"""
from itertools import combinations

import numpy as np

from . import PEERS
from .boxes import float_prediction, nms_predictions, original_matcher, prediction_arrays
from .geometry import GRIDS, regions_of

SUBSETS = tuple(combinations(PEERS, 3))  # the 10 triples of collaborators, lexicographic order
THRESHOLD = 0.3                          # Global ROBOSAC acceptance threshold
MARGIN = 0.05                            # consensus margin alpha of Local ROBOSAC (paper: alpha = 0.05)
MARGIN_TOL = 1e-9                        # float tolerance when comparing a margin with the threshold

# Method ids of Local ROBOSAC in the sweep files (ap_long.csv, config.json). Frozen on-disk schema shared by old and
# new runs: "d" stands for the consensus margin alpha (its former name in the code was delta).
LOCAL_METHOD_ID = "local_G%d_d%g"


def local_method_id(num_regions, alpha):
    """Sweep id of Local ROBOSAC with G regions and margin alpha, e.g. ``local_G16_d0.05``."""
    return LOCAL_METHOD_ID % (num_regions, alpha)


def margin_of_method_id(method):
    """The margin alpha of a Local ROBOSAC sweep id (``local_G16_d0.05`` -> 0.05)."""
    return float(method.split("_d")[1])


def jaccard(reference_boxes, candidate_boxes):
    """Jaccard similarity of the authors' matcher, reference first; an empty set gives 0."""
    if not len(reference_boxes) or not len(candidate_boxes):
        return 0.
    return float(original_matcher()(np.asarray(reference_boxes).reshape(-1, 8),
                                    np.asarray(candidate_boxes).reshape(-1, 8)))


# ---- Global ROBOSAC ------------------------------------------------------------------------------------------

def global_robosac(ego, candidates):
    """Global ROBOSAC on the ordered candidate predictions; returns (prediction, accepted_index or None).

    ``accepted_index`` is the zero-based position of the accepted candidate. If no candidate reaches the
    threshold, the ego-only prediction is returned.
    """
    ego_boxes, ego_scores = prediction_arrays(ego)
    for t, candidate in enumerate(candidates):
        boxes, scores = prediction_arrays(candidate)
        if jaccard(ego_boxes, boxes) >= THRESHOLD:
            return (boxes.copy(), scores.copy()), t
    return (ego_boxes.copy(), ego_scores.copy()), None


# ---- Local ROBOSAC -------------------------------------------------------------------------------------------

def triples_without(k):
    """T_k: indices (in SUBSETS order) of the four triples without teammate k."""
    return [i for i, s in enumerate(SUBSETS) if k not in s]


def check_grid(num_regions):
    if num_regions not in GRIDS or GRIDS[num_regions][0] != GRIDS[num_regions][1]:
        raise ValueError("invalid number of regions %r" % (num_regions,))


def region_split(prediction, num_regions):
    """(boxes, scores, region id of every box) of a prediction."""
    check_grid(num_regions)
    boxes, scores = float_prediction(prediction)
    ids, _ = regions_of(boxes, GRIDS[num_regions])
    return boxes, scores, np.asarray(ids, int)


def pair_agreement(a, b, memo=None):
    """Symmetric Jaccard of two box sets: both empty 1, one empty 0, otherwise the mean of J(a, b) and J(b, a)."""
    a = np.asarray(a, np.float32).reshape(-1, 4, 2)
    b = np.asarray(b, np.float32).reshape(-1, 4, 2)
    if not len(a) and not len(b):
        return 1.
    if not len(a) or not len(b):
        return 0.
    ka, kb = (a.shape, a.tobytes()), (b.shape, b.tobytes())
    key = (ka, kb) if ka <= kb else (kb, ka)
    if memo is not None and key in memo:
        return memo[key]
    value = (jaccard(a, b) + jaccard(b, a)) / 2.
    if memo is not None:
        memo[key] = value
    return value


def check_subsets(subsets):
    if len(subsets) != 10 or not all(s in subsets for s in SUBSETS):
        raise ValueError("the predictions of the 10 triples are required")


def regional_matrix(subsets, num_regions, memo=None):
    """(G, 10, 10): symmetric Jaccard between the regional predictions of every pair of triples (diagonal 1)."""
    check_subsets(subsets)
    check_grid(num_regions)
    splits = [region_split(subsets[s], num_regions) for s in SUBSETS]
    matrix = np.ones((num_regions, 10, 10), np.float64)
    for r in range(num_regions):
        sel = [boxes[ids == r] for boxes, _, ids in splits]
        for i in range(10):
            for j in range(i + 1, 10):
                matrix[r, i, j] = matrix[r, j, i] = pair_agreement(sel[i], sel[j], memo)
    return matrix


def available_triples(available):
    """Sorted tuple of the available triple indices (None: all 10)."""
    if available is None:
        return tuple(range(10))
    a = tuple(sorted(int(i) for i in available))
    if not a or len(set(a)) != len(a) or not all(0 <= i < 10 for i in a):
        raise ValueError("invalid available triples")
    return a


def consensus_scores(matrix, available=None):
    """(G, 5): consensus score C_r(k) of Eq. 3 for every region r and teammate k (columns in PEERS order).

    NaN where |T_k| < 2 available triples. With all ten triples this averages the six pairs of the four triples
    without the teammate.
    """
    matrix = np.asarray(matrix)
    avail = available_triples(available)
    out = np.zeros((matrix.shape[0], len(PEERS)))
    for col, k in enumerate(PEERS):
        t_k = [i for i in triples_without(k) if i in avail]
        if len(t_k) < 2:
            out[:, col] = np.nan
            continue
        pairs = [(a, b) for x, a in enumerate(t_k) for b in t_k[x + 1:]]
        for r in range(matrix.shape[0]):
            out[r, col] = np.mean([matrix[r, a, b] for a, b in pairs])
    return out


def best_hypothesis(scores):
    """(index of the best hypothesis, ties to the lowest id; margin over the runner-up)."""
    scores = np.asarray(scores, np.float64)
    best = int(np.argmax(scores))
    ordered = np.sort(scores)[::-1]
    return best, float(ordered[0] - ordered[1])


def medoid(matrix_r, eligible):
    """t*_r of Eq. 5: the eligible triple with the highest mean agreement with the other eligible ones (ties: first)."""
    eligible = list(eligible)
    if len(eligible) == 1:
        return eligible[0]
    scores = [np.mean([matrix_r[i, j] for j in eligible if j != i]) for i in eligible]
    return eligible[int(np.argmax(scores))]


def decide(matrix, alpha, available=None):
    """Regional decisions of Local ROBOSAC.

    Returns (excluded, kstar, margin, source, n_defined) with one entry per region:
    ``excluded`` whether m_r >= alpha, i.e. the best hypothesis was excluded, ``kstar`` its teammate k*_r (-1 if
    fewer than two hypotheses are defined), ``margin`` m_r, the gap to the runner-up, ``source`` the index in
    SUBSETS of the medoid t*_r of the eligible triples E_r, which supplies the boxes of the region, ``n_defined``
    the number of defined hypotheses.
    """
    avail = available_triples(available)
    matrix = np.asarray(matrix)
    scores = consensus_scores(matrix, avail)
    n_regions = matrix.shape[0]
    excluded = np.zeros(n_regions, bool)
    kstar = np.zeros(n_regions, int)
    margin = np.zeros(n_regions)
    source = np.zeros(n_regions, int)
    for r in range(n_regions):
        defined = np.flatnonzero(~np.isnan(scores[r]))
        eligible = list(avail)
        if len(defined) >= 2:
            best, m = best_hypothesis(scores[r][defined])
            col = int(defined[best])
            kstar[r], margin[r] = PEERS[col], m
            if m >= alpha - MARGIN_TOL:
                excluded[r] = True
                eligible = [i for i in triples_without(PEERS[col]) if i in avail]
        else:
            kstar[r], margin[r] = -1, np.nan
        source[r] = medoid(matrix[r], eligible)
    return excluded, kstar, margin, source, (~np.isnan(scores)).sum(1)


def local_robosac(subsets, num_regions, alpha=MARGIN, matrix=None, memo=None, available=None):
    """Local ROBOSAC on a grid of ``num_regions`` regions.

    ``subsets``: {triple: prediction} for the 10 triples. ``available``: indices in SUBSETS of the triples that
    were sampled (the budget); default all ten. Returns a dict with the final ``prediction`` (after the NMS), the
    boxes ``pre_nms``, and the per-region decisions.
    """
    check_subsets(subsets)
    check_grid(num_regions)
    avail = available_triples(available)
    if matrix is None:
        matrix = regional_matrix(subsets, num_regions, memo)
    excluded, kstar, margin, source, n_defined = decide(matrix, alpha, avail)
    splits = [region_split(subsets[s], num_regions) for s in SUBSETS]
    boxes, scores = [], []
    for t in sorted(set(source.tolist())):
        tb, ts, ids = splits[t]
        idx = np.flatnonzero(np.isin(ids, np.flatnonzero(source == t)))
        boxes.extend(tb[i] for i in idx)
        scores.extend(ts[i] for i in idx)
    pre = (np.asarray(boxes, np.float32).reshape(-1, 4, 2), np.asarray(scores, np.float32).reshape(-1))
    return dict(prediction=nms_predictions(pre), pre_nms=pre, region_excluded=excluded, region_kstar=kstar,
                region_margin=margin, region_source=source, region_n_defined=n_defined)
