"""Qualitative example: ground truth, ego-only, attacked collaboration and Local ROBOSAC on one frame, in one row.

The frame, the attack case and the method are chosen on the command line (default: scene 8, frame 89, placement A,
q = 16 m, Local ROBOSAC with G = 1 and every triple available). All predictions come from the saved run; nothing is
recomputed by the detector. Boxes are drawn in the ego frame (x to the right, y up, metres): green boxes are
detections matched to an object (IoU 0.5), orange boxes are false positives, magenta dashed boxes are missed
objects, the red square is the attacked target and the star is the ego vehicle.
"""
import argparse
from pathlib import Path

import numpy as np

from . import cache
from . import consensus as cons
from .evaluation import match
from .inference import unpack

COLORS = dict(gt="#1f4e9e", tp="#2e8b57", fp="#e08a1e", miss="#c0178a", target="#c0172d")


def draw_boxes(ax, boxes, color, fill=None, ls="-", lw=1.4):
    from matplotlib.patches import Polygon
    for b in np.asarray(boxes).reshape(-1, 4, 2):
        ax.add_patch(Polygon(b, closed=True, fill=fill is not None, facecolor=fill or "none", edgecolor=color,
                             lw=lw, ls=ls, alpha=0.9))


def panel(ax, title, gt, pred, centre, q, show_pred=True):
    from matplotlib.patches import Rectangle
    ax.set_xlim(-32, 32)
    ax.set_ylim(-32, 32)
    ax.set_aspect("equal")
    ax.set_xticks([-32, -16, 0, 16, 32])
    ax.set_yticks([-32, -16, 0, 16, 32])
    ax.grid(True, lw=.3, alpha=.5)
    ax.tick_params(labelsize=5.5, length=2, pad=1.5)
    ax.add_patch(Rectangle((centre[0] - q / 2., centre[1] - q / 2.), q, q, fill=False, edgecolor=COLORS["target"],
                           lw=1.6))
    if show_pred:
        boxes, scores = pred
        tp, found = match(boxes, scores, gt, .5)
        draw_boxes(ax, boxes[tp], COLORS["tp"], fill="#b6dfc5")
        draw_boxes(ax, boxes[~tp], COLORS["fp"], fill="#f3d7a4")
        draw_boxes(ax, gt[~found], COLORS["miss"], ls="--")
        label = "%s: %d TP, %d FP" % (title, int(tp.sum()), int((~tp).sum()))
    else:
        draw_boxes(ax, gt, COLORS["gt"], fill="#c9d6f0")
        label = "%s: %d objects" % (title, len(gt))
    ax.plot([0], [0], marker="*", color="#f2c200", mec="#6b5600", ms=8, ls="none")
    ax.set_title(label, fontsize=6.5, pad=3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case_run", nargs="+", required=True)
    p.add_argument("--shared_run", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", type=int, default=8)
    p.add_argument("--frame", type=int, default=89)
    p.add_argument("--placement", default="A")
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--regions", type=int, default=1, help="number of regions G of Local ROBOSAC")
    p.add_argument("--alpha", "--delta", dest="alpha", type=float, default=cons.MARGIN,
                   help="consensus margin alpha (--delta: former name, still accepted)")
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks, rows, meta, partial, verified = cache.verified_inputs(a.case_run, a.shared_run, a.sequence,
                                                                 allow_partial=True)
    task = next(t for t in tasks if tuple(t["key"]) == (a.scene, a.frame))
    row = next(r for r in task["rows"] if r["valid"] and r["placement"] == a.placement and r["size_m"] == a.size)
    shared, value = cache.load_verified(task)
    gt = np.asarray(shared["gt"], np.float64).reshape(-1, 4, 2)
    ego = unpack(shared, "ego_only")
    fault = unpack(value, "fault_all", row["case_id"])
    local = cons.local_robosac(cache.frame_inputs(shared, value, row), a.regions, a.alpha)["prediction"]
    centre = (row["centre_x"], row["centre_y"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    panels = (("Ground truth", None), ("Ego-only", ego), ("Attacked", fault), ("Local ROBOSAC", local))
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1))
    for ax, (title, pred) in zip(axes, panels):
        panel(ax, title, gt, pred, centre, a.size, show_pred=pred is not None)
    fig.subplots_adjust(left=0.03, right=0.995, bottom=0.08, top=0.9, wspace=0.14)
    fig.savefig(str(out / "qualitative.pdf"))
    fig.savefig(str(out / "qualitative.png"), dpi=300)


if __name__ == "__main__":
    main()
