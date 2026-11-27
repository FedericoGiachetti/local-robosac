"""Geometry of the localized attack: target square, loss locations, placements and region partitions.

Conventions:
- the target square lives in the ego frame M (metric x, y). It is axis-aligned, half-open [c - q/2, c + q/2)^2, has
  side exactly q and must lie entirely inside the ego BEV [-32, 32)^2 (no clipping);
- the attack loss covers the ego classification-head locations (256 x 256 grid, 0.25 m) whose centre lies in the
  square; for a centre on an output-cell centre this is exactly (4q) x (4q) locations;
- placement A: uniform over the output-cell centres whose square is contained;
- placement B: centres of the detections of the attacker alone (moved to the ego frame by the caller), contained
  squares only;
- nested sharing across q (4 -> 8 -> 16 -> 32): the centre of the smaller q is kept when it is still valid,
  otherwise a new one is drawn uniformly from the valid set of that q, so every per-q marginal stays uniform;
- regions: the BEV is split into G = k x k equal squares; a box (or ground-truth box) belongs to the region that
  contains its centre. A centre on an internal border belongs to the region with the lower index and a centre
  outside [-32, 32) is assigned to the nearest border region.
"""
from functools import lru_cache

import numpy as np

from . import frames

SIZES = (4, 8, 16, 32)
HALF_BEV = 32.
M_SIZE = 256
GRIDS = {1: (1, 1), 4: (2, 2), 16: (4, 4), 64: (8, 8)}  # number of regions -> (rows, cols)


def check_size(q):
    q = float(q)
    if q not in [float(s) for s in SIZES]:
        raise ValueError("q must be one of %s, got %r" % (SIZES, q))
    return q


# ---- target square -------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def output_centres_xy():
    """(256, 256, 2) metric (x, y) of the output locations of the ego classification head."""
    rc = np.stack(np.indices((M_SIZE, M_SIZE)), -1).astype(np.float64)
    out = frames.rc_to_xy(rc)
    out.setflags(write=False)
    return out


def contained(cx, cy, q):
    """True where the half-open square of side q centred at (cx, cy) lies entirely inside [-32, 32)^2."""
    q = check_size(q)
    h = q / 2.
    cx, cy = np.asarray(cx, np.float64), np.asarray(cy, np.float64)
    ok = np.isfinite(cx) & np.isfinite(cy)
    with np.errstate(invalid="ignore"):
        return ok & (cx - h >= -HALF_BEV) & (cx + h <= HALF_BEV) & (cy - h >= -HALF_BEV) & (cy + h <= HALF_BEV)


@lru_cache(maxsize=None)
def valid_output_centres(q):
    """bool (256, 256): output cells whose centre gives a contained square of side q (placement A)."""
    xy = output_centres_xy()
    out = contained(xy[..., 0], xy[..., 1], q)
    out.setflags(write=False)
    return out


def in_square(xy, centre, q):
    """Points (..., 2) inside the half-open square of side q; NaN points are outside."""
    q = check_size(q)
    xy = np.asarray(xy, np.float64)
    h = q / 2.
    cx, cy = float(centre[0]), float(centre[1])
    x, y = xy[..., 0], xy[..., 1]
    with np.errstate(invalid="ignore"):
        return (x >= cx - h) & (x < cx + h) & (y >= cy - h) & (y < cy + h)


def loss_locations(centre, q):
    """bool (256, 256) output locations of the ego whose centre lies in the target square."""
    if not bool(contained(centre[0], centre[1], q)):
        raise ValueError("target square not contained in the ego BEV: centre=%r q=%r" % (tuple(centre), q))
    return in_square(output_centres_xy(), centre, q)


def box_centres(boxes):
    """(n, 4, 2) corner boxes -> (n, 2) centres (mean of the corners)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4, 2)
    return boxes.mean(1) if len(boxes) else np.zeros((0, 2))


# ---- placements ----------------------------------------------------------------------------------------------

def nested_sample(valid_by_q, draw):
    """Nested sharing across q in SIZES order.

    ``valid_by_q[q]``: 1-D array of candidate indices valid for q (sorted, deterministic order).
    ``draw(n)``: returns an index in [0, n) (uniform, seeded by the caller).
    Returns {q: dict(index=int or None, reused=bool, n_valid=int)}; index None means no valid candidate.
    """
    out, current = {}, None
    for q in SIZES:
        valid = np.asarray(valid_by_q[q], dtype=np.int64)
        if not len(valid):
            out[q] = dict(index=None, reused=False, n_valid=0)
            current = None
            continue
        if current is not None and current in set(valid.tolist()):
            out[q] = dict(index=int(current), reused=True, n_valid=int(len(valid)))
            continue
        current = int(valid[int(draw(len(valid)))])
        out[q] = dict(index=current, reused=False, n_valid=int(len(valid)))
    return out


def placement_a(rng):
    """Placement A: {q: dict(centre=(x, y) or None, reused, n_valid, source_index)}."""
    xy = output_centres_xy().reshape(-1, 2)
    valid = {q: np.flatnonzero(valid_output_centres(q).reshape(-1)) for q in SIZES}
    picks = nested_sample(valid, lambda n: rng.integers(n))
    out = {}
    for q, p in picks.items():
        i = p["index"]
        out[q] = dict(centre=None if i is None else (float(xy[i, 0]), float(xy[i, 1])), reused=p["reused"],
                      n_valid=p["n_valid"], source_index=-1 if i is None else int(i))
    return out


def placement_b(centres_xy, rng):
    """Placement B from detection centres of the attacker alone, in ego-frame metric coordinates (NaN = lost).

    Returns {q: dict(centre or None, reused, n_valid, source_index)}; candidates keep the detection order.
    """
    c = np.asarray(centres_xy, np.float64).reshape(-1, 2)
    valid = {q: np.flatnonzero(contained(c[:, 0], c[:, 1], q)) if len(c) else np.zeros(0, int) for q in SIZES}
    picks = nested_sample(valid, lambda n: rng.integers(n))
    out = {}
    for q, p in picks.items():
        i = p["index"]
        out[q] = dict(centre=None if i is None else (float(c[i, 0]), float(c[i, 1])), reused=p["reused"],
                      n_valid=p["n_valid"], source_index=-1 if i is None else int(i))
    return out


MIN_RETAINED_MASS = 0.99


def transport_centres(centres_xy_own, matrix, min_mass=MIN_RETAINED_MASS):
    """Centres in the frame of the attacker -> centres in the ego frame, with the model's warp.

    Every centre is splatted as a bilinear impulse on the fused 256 x 256 grid, warped with the same affine map as
    the features, and recovered as the centroid of the warped mass. A centre whose impulse is not (almost) entirely
    retained in the ego window would get a centroid biased inwards and is returned as NaN. ``matrix`` is
    ``trans_matrices[ego]`` of the attacker's file.
    """
    c = np.asarray(centres_xy_own, np.float64).reshape(-1, 2)
    if not len(c):
        return np.zeros((0, 2))
    rc = frames.xy_to_rc(c)
    out = np.full(rc.shape, np.nan)
    rr, cc = np.indices((M_SIZE, M_SIZE), dtype=np.float64)
    impulses = np.zeros((len(rc), M_SIZE, M_SIZE), np.float32)
    usable = np.zeros(len(rc), bool)
    for k, point in enumerate(rc):
        if not np.isfinite(point).all() or not ((point >= 0) & (point <= M_SIZE - 1)).all():
            continue
        fused = np.array([M_SIZE - 1 - point[0], point[1]])
        lo = np.floor(fused).astype(int)
        frac = fused - lo
        for dr in (0, 1):
            for dc in (0, 1):
                r, col = lo + (dr, dc)
                if 0 <= r < M_SIZE and 0 <= col < M_SIZE:
                    impulses[k, r, col] += (frac[0] if dr else 1 - frac[0]) * (frac[1] if dc else 1 - frac[1])
        usable[k] = True
    if usable.any():
        warped = frames.warp_fused_raster(impulses[usable], np.asarray(matrix, np.float64))
        for k, raster in zip(np.flatnonzero(usable), warped):
            mass = float(raster.sum(dtype=np.float64))
            if mass >= min_mass:
                out[k] = [M_SIZE - 1 - float((raster * rr).sum() / mass), float((raster * cc).sum() / mass)]
    return frames.rc_to_xy(out)


# ---- regions -------------------------------------------------------------------------------------------------

def metric_cells(xy):
    """Points (x, y) of the ego frame -> 1 m cells (row, col) of the 64 x 64 grid and an inside flag.

    A centre exactly on an internal cell border belongs to the cell with the lower index. The BEV is
    [-32, 32): the lower border is inside, the upper border is outside.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    inside = np.isfinite(xy).all(1) & ((xy >= -32.) & (xy < 32.)).all(1)
    cells = np.zeros((len(xy), 2), dtype=int)
    cells[inside] = np.clip(np.ceil(xy[inside, ::-1] + 32.) - 1, 0, 63).astype(int)
    return cells, inside


def region_ids(xy, grid):
    """Region id of points (x, y); also returns an exterior flag.

    The partition has ``rows`` bands along y and ``cols`` bands along x; the id is ``row_band * cols + col_band``.
    Exterior points are assigned to the nearest border region.
    """
    rows, cols = grid
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, int), np.zeros(0, bool)
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite centre")
    _, inside = metric_cells(xy)
    cells, _ = metric_cells(np.clip(xy, -32., np.nextafter(32., -np.inf)))
    return (cells[:, 0] // (64 // rows)) * cols + cells[:, 1] // (64 // cols), ~inside


def regions_of(boxes, grid):
    """Region id of every box (by centre) and an exterior flag."""
    boxes = np.asarray(boxes).reshape(-1, 4, 2)
    if not len(boxes):
        return np.zeros(0, int), np.zeros(0, bool)
    return region_ids(boxes.astype(np.float64).mean(1), grid)


def region_rects(num_regions):
    """{region id: (x0, x1, y0, y1)} for the G = k x k partition of [-32, 32)^2."""
    rows, cols = GRIDS[num_regions]
    lx, ly = 64. / cols, 64. / rows
    return {a * cols + b: (-32. + b * lx, -32. + (b + 1) * lx, -32. + a * ly, -32. + (a + 1) * ly)
            for a in range(rows) for b in range(cols)}


def regions_meeting_square(num_regions, centre, q):
    """bool (G,): regions whose rectangle shares positive area with the target square."""
    h = check_size(q) / 2.
    cx, cy = float(centre[0]), float(centre[1])
    out = np.zeros(num_regions, bool)
    for rid, (x0, x1, y0, y1) in region_rects(num_regions).items():
        out[rid] = (min(x1, cx + h) - max(x0, cx - h) > 0) and (min(y1, cy + h) - max(y0, cy - h) > 0)
    return out
