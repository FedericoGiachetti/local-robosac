"""Synthetic predictions shared by the tests: no detector, no data, no GPU."""
from itertools import combinations

import numpy as np

PEERS = (0, 2, 3, 4, 5)
SUBSETS = tuple(combinations(PEERS, 3))


def rect(cx, cy, angle, w=4.5, h=1.9):
    c, s = np.cos(angle), np.sin(angle)
    pts = np.array([[w / 2, h / 2], [w / 2, -h / 2], [-w / 2, -h / 2], [-w / 2, h / 2]])
    return pts @ np.array([[c, -s], [s, c]]).T + [cx, cy]


def make_frame(rng, n_objects=None):
    """(ego, {triple: prediction}, gt, attacker): predictions are noisy copies of a set of objects."""
    n = int(rng.integers(2, 14)) if n_objects is None else n_objects
    base = [(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(0, np.pi)) for _ in range(n)]
    gt = np.array([rect(*b) for b in base]).reshape(-1, 4, 2)

    def noisy(drop, fp, jitter):
        boxes, scores = [], []
        for b in base:
            if rng.random() > drop:
                boxes.append(rect(b[0] + rng.normal(0, jitter), b[1] + rng.normal(0, jitter), b[2]))
                scores.append(rng.uniform(.7, 1))
        for _ in range(int(rng.poisson(fp))):
            boxes.append(rect(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(0, np.pi)))
            scores.append(rng.uniform(.7, 1))
        return np.array(boxes, np.float32).reshape(-1, 4, 2), np.array(scores, np.float32)

    ego = noisy(.3, .5, .3)
    subsets = {s: noisy(.15, .6, .25) for s in SUBSETS}
    return ego, subsets, gt, int(PEERS[int(rng.integers(5))])
