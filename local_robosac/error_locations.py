"""Where the detection errors induced by the attack are, relative to the targeted square.

The induced errors of one attack case compare the attacked-all prediction with the Clean-all prediction of the same
frame (matching at IoU 0.5): ground-truth objects found by Clean-all and missed under attack, placed at the object
centre, and new false positives (unmatched boxes that do not overlap, at IoU 0.5, a false positive of Clean-all),
placed at the box centre. The errors of every valid case are pooled per target side q and drawn relative to the centre
of the target. Only saved predictions are read.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import cache, geometry
from .boxes import float_prediction
from .evaluation import match, polygon_ious
from .figures import PALETTE, save, setup_matplotlib
from .inference import unpack

HALF_WINDOW = 32  # metres around the target centre shown in the figure
BIN = 1.0


def induced_error_points(clean, attacked, gt):
    """(n, 2) positions of the objects lost and of the new false positives of ``attacked`` with respect to ``clean``."""
    cp, cs = float_prediction(clean)
    ap, ascores = float_prediction(attacked)
    clean_tp, clean_found = match(cp, cs, gt, .5)
    attacked_tp, attacked_found = match(ap, ascores, gt, .5)
    lost = np.flatnonzero(clean_found & ~attacked_found)
    new = np.flatnonzero(~attacked_tp)
    old_fp = cp[~clean_tp]
    if len(new) and len(old_fp):
        new = new[~(polygon_ious(ap[new], old_fp) >= .5).any(1)]
    return np.concatenate((geometry.box_centres(gt[lost]), geometry.box_centres(ap[new])))


def collect(tasks):
    """{(placement, q): dict(cases, offsets, inside)} over every valid attack case."""
    data = {}
    for task in tasks:
        rows = [r for r in task["rows"] if r["valid"]]
        if not rows:
            continue
        shared, value = cache.load_verified(task)
        gt = np.asarray(shared["gt"], np.float64).reshape(-1, 4, 2)
        clean = unpack(shared, "clean_all")
        for row in rows:
            centre = (float(row["centre_x"]), float(row["centre_y"]))
            points = induced_error_points(clean, unpack(value, "fault_all", row["case_id"]), gt)
            cell = data.setdefault((row["placement"], int(row["size_m"])), dict(cases=0, offsets=[], inside=[]))
            cell["cases"] += 1
            cell["offsets"].append(points - np.asarray(centre))
            cell["inside"].append(geometry.in_square(points, centre, int(row["size_m"])))
    for cell in data.values():
        cell["offsets"] = np.concatenate(cell["offsets"]).reshape(-1, 2)
        cell["inside"] = np.concatenate(cell["inside"]).astype(bool)
    return data


def summary_rows(data):
    """Counts per placement and q, then per q over both placements, then over everything."""
    sizes = sorted({q for _, q in data})
    groups = [(p, q, [(p, q)]) for p, q in sorted(data)]
    groups += [("A+B", q, [k for k in data if k[1] == q]) for q in sizes]
    groups.append(("A+B", "all", list(data)))
    rows = []
    for placement, q, keys in groups:
        errors = int(sum(len(data[k]["inside"]) for k in keys))
        inside = int(sum(data[k]["inside"].sum() for k in keys))
        rows.append(dict(placement=placement, size_m=q, cases=sum(data[k]["cases"] for k in keys), errors=errors,
                         errors_inside=inside, share_inside=inside / errors if errors else ""))
    return rows


def draw(data, out):
    plt = setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    sizes = sorted({q for _, q in data})
    edges = np.arange(-HALF_WINDOW, HALF_WINDOW + BIN, BIN)
    maps, titles = [], []
    for q in sizes:
        offsets = np.concatenate([data[k]["offsets"] for k in sorted(data) if k[1] == q])
        inside = np.concatenate([data[k]["inside"] for k in sorted(data) if k[1] == q])
        maps.append(np.histogram2d(offsets[:, 1], offsets[:, 0], bins=(edges, edges))[0])
        titles.append("$q=%d$ m: %.1f%% inside\n(%s errors)" % (q, 100. * inside.mean(), format(len(inside), ",")))
        print("q=%d: %d errors outside the plotted window" % (q, int(len(inside) - maps[-1].sum())))
    cmap = LinearSegmentedColormap.from_list("density", ["#b7d3f6", "#256abf", "#0d366b"])
    cmap.set_bad("white")
    norm = LogNorm(vmin=1, vmax=max(m.max() for m in maps))
    fig, axes = plt.subplots(1, len(sizes), figsize=(7.0, 2.25), sharey=True, squeeze=False)
    for ax, q, grid, title in zip(axes[0], sizes, maps, titles):
        image = ax.imshow(np.ma.masked_equal(grid, 0), origin="lower", cmap=cmap, norm=norm, interpolation="nearest",
                          extent=(-HALF_WINDOW, HALF_WINDOW, -HALF_WINDOW, HALF_WINDOW))
        ax.add_patch(Rectangle((-q / 2., -q / 2.), q, q, fill=False, edgecolor=PALETTE["attacked"], lw=1.1))
        ax.set_title(title, fontsize=6.5, pad=3)
        ax.set_xticks([-16, 0, 16])
        ax.set_yticks([-32, -16, 0, 16, 32])
        ax.set_xlabel("$x$ from target centre (m)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    axes[0][0].set_ylabel("$y$ from target centre (m)")
    fig.subplots_adjust(left=0.065, right=0.915, bottom=0.17, top=0.86, wspace=0.08)
    bar = fig.colorbar(image, cax=fig.add_axes([0.928, 0.2, 0.012, 0.62]))
    bar.set_label("induced errors per 1 m cell", fontsize=6)
    save(fig, out, "error_locations")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case_run", nargs="+", required=True)
    p.add_argument("--shared_run", required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    tasks = cache.verified_inputs(a.case_run, a.shared_run, a.sequence)[0]
    data = collect(tasks)
    rows = summary_rows(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(str(out / "error_locations.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    draw(data, out)


if __name__ == "__main__":
    main()
