"""Figures and tables of the report, drawn from the CSV files produced by the analyses.

Every number comes from ``results/``; nothing is typed in. Aggregates over the eight attack cells (placement A/B x
q = 4, 8, 16, 32 m) are *unweighted means of the pooled AP of each cell*: the AP of a cell pools detections and
ground truth of all its frames, the mean is taken afterwards over cells.

Inputs (``--results``):
  sweep/ap_long.csv        budget sweep (``python -m local_robosac.sweep``)
  analysis/contrasts.csv   oracles and attack severity (``python -m local_robosac.analysis``)
  analysis/ap_cells.csv    AP of every condition per cell
  exclusion/*.csv          attacker-exclusion diagnostic, at N = 10 and per budget N
                           (``python -m local_robosac.exclusion``)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import PEERS
from .consensus import SUBSETS, local_method_id, margin_of_method_id, triples_without

MARGIN = 0.05  # consensus margin alpha of the main figures; the appendix shows all margins
GRIDS = (1, 4, 16, 64)
PALETTE = dict(global_="#14243d", g1="#155eef", g4="#e07b00", g16="#8b3fd9", g64="#8c5a2b", clean="#087f5b",
               attacked="#c72c35", ego="#7f8da0", bar_dark="#14243d", bar_light="#92a0b0", a="#54687c", b="#a4b0c2")
LOCAL_COLORS = {1: PALETTE["g1"], 4: PALETTE["g4"], 16: PALETTE["g16"], 64: PALETTE["g64"]}


def read_csv(path):
    with open(str(path), newline="") as handle:
        return list(csv.DictReader(handle))


def cell_mean(rows, value, **where):
    """Unweighted mean over the cells of ``value`` for the rows matching ``where`` (strings)."""
    vals = [float(r[value]) for r in rows if all(r[k] == str(v) for k, v in where.items()) and r[value] != ""]
    return float(np.mean(vals)) if vals else None, len(vals)


def budget_curve(rows, method, zone, part, value="ap05", scope="pooled"):
    out = []
    for n in range(1, 11):
        m, k = cell_mean(rows, value, scope=scope, N=n, zone=zone, part=part, method=method)
        out.append(None if m is None else 100. * m)
    return out


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    return plt


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out / (name + ".pdf")), bbox_inches="tight")
    fig.savefig(str(out / (name + ".png")), dpi=300, bbox_inches="tight")


def plot_budget(plt, rows, out, name, zones, value="ap05", alpha=MARGIN, titles=None, scope="pooled"):
    """AP versus sampling budget N: Global ROBOSAC and Local ROBOSAC (G = 1, 4, 16, 64) with references."""
    fig, axes = plt.subplots(len(zones), 1, figsize=(3.4, 2.6 if len(zones) == 1 else 4.3), sharex=True)
    axes = np.atleast_1d(axes)
    xs = list(range(1, 11))
    for ax, (zone, part) in zip(axes, zones):
        ax.plot(xs, budget_curve(rows, "global", zone, part, value, scope), color=PALETTE["global_"], lw=1.4, label="Global")
        for G in GRIDS:
            label = "Local $G{=}%d$" % G
            ax.plot(xs, budget_curve(rows, local_method_id(G, alpha), zone, part, value, scope), color=LOCAL_COLORS[G], lw=1.1,
                    label=label)
        # fault_all: stored name of Attacked-all
        for method, color, style, label in (("clean_all", PALETTE["clean"], ":", "Clean-all"),
                                            ("fault_all", PALETTE["attacked"], "--", "Attacked-all"),
                                            ("ego_only", PALETTE["ego"], "-.", "Ego-only")):
            m, _ = cell_mean(rows, value, scope=scope, N=10, zone=zone, part=part, method=method)
            ax.axhline(100. * m, color=color, ls=style, lw=0.9, label=label)
        ax.set_ylabel("AP@%s (points)" % ("0.5" if value == "ap05" else "0.7"))
        ax.set_xlim(1, 10)
        ax.set_xticks(xs)
        if titles:
            ax.set_title(titles[(zone, part)], fontsize=7)
    axes[-1].set_xlabel("Budget $N$ (distinct sampled triples)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.12 if len(zones) == 1 else 1.03))
    save(fig, out, name)
    plt.close(fig)


def plot_oracle(plt, contrasts, out, scope="pooled"):
    """LO11 - GO11 (AP@0.5) with and without attack, mean over the eight cells, per number of regions."""
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    xs = np.arange(3)
    series = (("LO11 - GO11", "Localized attack", PALETTE["bar_dark"]),
              ("LO11 - GO11 clean", "Clean control", PALETTE["bar_light"]))
    for k, (contrast, label, color) in enumerate(series):
        vals = [cell_mean(contrasts, "value", scope=scope, contrast=contrast, thr="05", G=G)[0]
                for G in (4, 16, 64)]
        bars = ax.bar(xs + (k - .5) * .34, vals, .34, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + .08, "%.2f" % v, ha="center", va="bottom", fontsize=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["4", "16", "64"])
    ax.set_xlabel("Total regions $G$")
    ax.set_ylabel("LO11 $-$ GO11 (AP@0.5 points)")
    ax.legend(frameon=False)
    save(fig, out, "oracle_controlled")
    plt.close(fig)


def plot_severity(plt, contrasts, out, scope="pooled"):
    """AP@0.5 lost by the attack (Clean-all minus Fault-all) per target size and placement."""
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    sizes = (4, 8, 16, 32)
    xs = np.arange(len(sizes))
    for k, (placement, color) in enumerate((("A", PALETTE["a"]), ("B", PALETTE["b"]))):
        # contrast id in analysis/contrasts.csv (Fault-all = Attacked-all)
        vals = [cell_mean(contrasts, "value", scope=scope, contrast="Clean-all - Fault-all", thr="05", G=0,
                          placement=placement, size_m=q)[0] for q in sizes]
        ax.bar(xs + (k - .5) * .36, vals, .36, color=color, label="Placement %s" % placement)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(q) for q in sizes])
    ax.set_xlabel("Target side $q$ (m)")
    ax.set_ylabel("Clean-all $-$ attacked-all (AP@0.5 points)")
    ax.yaxis.grid(True, lw=.3, alpha=.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    save(fig, out, "attack_severity")
    plt.close(fig)


def plot_margin_sensitivity(plt, rows, out, alphas, budget=10):
    """AP at N = 10 versus the consensus margin alpha, per number of regions; Global ROBOSAC as reference
    (paper Fig. 4c)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.1), sharex=True)
    panels = (("whole", "in", "Whole BEV"), ("target", "in", "Inside the target"), ("target", "out", "Outside"))
    for ax, (zone, part, title) in zip(axes, panels):
        for G in GRIDS:
            ys = [100. * cell_mean(rows, "ap05", scope="pooled", N=budget, zone=zone, part=part,
                                   method=local_method_id(G, alpha))[0] for alpha in alphas]
            ax.plot(alphas, ys, color=LOCAL_COLORS[G], marker="o", ms=2.2, lw=1, label="Local $G{=}%d$" % G)
        ref = 100. * cell_mean(rows, "ap05", scope="pooled", N=budget, zone=zone, part=part, method="global")[0]
        ax.axhline(ref, color=PALETTE["global_"], lw=1.2, label="Global")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("Consensus margin $\\alpha$")
    axes[0].set_ylabel("AP@0.5 at $N{=}%d$ (points)" % budget)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.12))
    save(fig, out, "margin_sensitivity")
    plt.close(fig)


def plot_exclusion_budget(plt, results, out, alpha=MARGIN):
    """Attacker-free output in the target versus the sampling budget N (paper Fig. 7).

    Global ROBOSAC: share of cases whose accepted triple is healthy or that return the ego-only prediction (dotted:
    accepted healthy triples only). Local ROBOSAC: mean over the cases of the fraction of target regions with a
    healthy source triple. The dashed line is the share of healthy triples among the ten.
    """
    g = sorted((r for r in read_csv(results / "exclusion" / "global_exclusion_budget.csv") if r["scope"] == "pooled"),
               key=lambda r: int(r["N"]))
    local = read_csv(results / "exclusion" / "local_exclusion_budget.csv")
    xs = [int(r["N"]) for r in g]
    healthy = [100. * int(r["accepted_healthy"]) / int(r["cases"]) for r in g]
    free = [100. * (int(r["accepted_healthy"]) + int(r["none_accepted"])) / int(r["cases"]) for r in g]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(xs, free, color=PALETTE["global_"], lw=1.4, marker="o", ms=2.5, label="Global")
    ax.plot(xs, healthy, color=PALETTE["global_"], lw=1.0, ls=":", label="Global, benign triple accepted")
    for G in GRIDS:
        sel = sorted((r for r in local if r["scope"] == "pooled" and int(r["G"]) == G
                      and abs(float(r["delta"]) - alpha) < 1e-12), key=lambda r: int(r["N"]))
        ys = [100. * float(r["source_healthy_case_share"]) / int(r["cases"]) for r in sel]
        ax.plot(xs, ys, color=LOCAL_COLORS[G], lw=1.1, marker="o", ms=2.5, label="Local $G{=}%d$" % G)
    ax.axhline(100. * len(triples_without(PEERS[0])) / len(SUBSETS), color=PALETTE["ego"], lw=.9, ls="--",
               label="random triple")
    ax.set_xlim(1, 10)
    ax.set_xticks(xs)
    ax.set_ylim(0, 100)
    ax.set_xlabel("sampling budget $N$")
    ax.set_ylabel("attacker-free output in target (%)")
    ax.grid(True, lw=.3, alpha=.5)
    ax.legend(ncol=2, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out, "exclusion_budget")
    plt.close(fig)


# ---- tables --------------------------------------------------------------------------------------------------

def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def table_n10(rows, out, alpha=MARGIN, scope="pooled", filename="table_n10.csv"):
    """AP@0.5 at N = 10 for the whole BEV, inside and outside the target (mean of the pooled AP of the cells)."""
    methods = [("Global ROBOSAC", "global")] + [("Local, G=%d" % G, local_method_id(G, alpha)) for G in GRIDS]
    table = []
    for label, method in methods:
        row = dict(selector=label)
        for name, zone, part in (("whole", "whole", "in"), ("target", "target", "in"), ("outside", "target", "out")):
            row[name] = round(100. * cell_mean(rows, "ap05", scope=scope, N=10, zone=zone, part=part,
                                               method=method)[0], 1)
        table.append(row)
    write_rows(out / filename, table)
    return table


def table_cells(rows, out, alpha=MARGIN, budget=10):
    """Pooled AP@0.5 and AP@0.7 per cell and per scene at the given budget, whole BEV."""
    methods = ["global"] + [local_method_id(G, alpha) for G in GRIDS] + ["fault_all", "clean_all", "ego_only"]
    table = []
    for r in rows:
        if r["N"] == str(budget) and r["zone"] == "whole" and r["method"] in methods:
            table.append(dict(scope=r["scope"], placement=r["placement"], size_m=r["size_m"], method=r["method"],
                              n_cases=r["n_cases"], n_gt=r["n_gt"], ap05=r["ap05"], ap07=r["ap07"]))
    write_rows(out / ("table_cells_n%d.csv" % budget), table)
    return table


def table_exclusion(results, out, alpha=MARGIN):
    """Attacker-exclusion rates: Global (frame level) and Local (regions meeting the target).

    For Global, ``attacker_excluded`` counts the frames where a triple without the attacker was accepted and the
    frames where no triple was accepted (the ego-only output does not contain the attacker either);
    ``healthy_triple_accepted`` counts only the first. For Local, every case has a value, the fraction of its target
    regions, and the table reports the mean over the cases: ``healthy_triple_accepted`` uses the regions whose source
    triple does not contain the attacker, ``attacker_excluded`` the regions whose hypothesis k* is the attacker.
    """
    g = [r for r in read_csv(results / "exclusion" / "global_exclusion.csv") if r["scope"] == "pooled"]
    # column "delta" of local_exclusion.csv (= alpha)
    local = [r for r in read_csv(results / "exclusion" / "local_exclusion.csv")
             if r["scope"] == "pooled" and abs(float(r["delta"]) - alpha) < 1e-12]
    table = []
    for r in g:
        n = int(r["cases"])
        table.append(dict(method="Global (%s)" % r["sampling"], decisions=n, target_regions="",
                          attacker_excluded=round(100. * (int(r["accepted_healthy"]) + int(r["none_accepted"])) / n, 1),
                          healthy_triple_accepted=round(100. * int(r["accepted_healthy"]) / n, 1),
                          none_accepted=round(100. * int(r["none_accepted"]) / n, 1)))
    for r in local:
        n = int(r["cases"])
        table.append(dict(method="Local G=%s (alpha=%g)" % (r["G"], alpha), decisions=n,
                          target_regions=int(r["target_regions"]),
                          attacker_excluded=round(100. * float(r["excluded_attacker_case_share"]) / n, 1),
                          healthy_triple_accepted=round(100. * float(r["source_healthy_case_share"]) / n, 1),
                          none_accepted=""))
    write_rows(out / "table_exclusion.csv", table)
    return table


SCENES = ("8", "96", "97")
ZONE_PANELS = ((("whole", "in"), "Whole BEV"), (("target", "in"), "Inside the targeted region"),
               (("target", "out"), "Outside the targeted region"))


def plot_budget_by_scene(plt, rows, out, name="budget_by_scene", value="ap05", alpha=MARGIN, scenes=SCENES):
    """AP versus budget N, one column per scene and one row per population (whole BEV, inside, outside the target)."""
    fig, axes = plt.subplots(len(ZONE_PANELS), len(scenes), figsize=(7.0, 5.6), sharex=True, squeeze=False)
    xs = list(range(1, 11))
    for j, scene in enumerate(scenes):
        for i, ((zone, part), title) in enumerate(ZONE_PANELS):
            ax = axes[i, j]
            ax.plot(xs, budget_curve(rows, "global", zone, part, value, scene), color=PALETTE["global_"], lw=1.4,
                    label="Global")
            for G in GRIDS:
                ax.plot(xs, budget_curve(rows, local_method_id(G, alpha), zone, part, value, scene),
                        color=LOCAL_COLORS[G], lw=1.0, label="Local $G{=}%d$" % G)
            # fault_all: stored name of Attacked-all
            for method, color, style, label in (("clean_all", PALETTE["clean"], ":", "Clean-all"),
                                                ("fault_all", PALETTE["attacked"], "--", "Attacked-all"),
                                                ("ego_only", PALETTE["ego"], "-.", "Ego-only")):
                m, _ = cell_mean(rows, value, scope=scene, N=10, zone=zone, part=part, method=method)
                ax.axhline(100. * m, color=color, ls=style, lw=0.8, label=label)
            ax.set_xlim(1, 10)
            ax.set_xticks(xs)
            if j == 0:
                ax.set_ylabel("%s\nAP@%s (points)" % (title, "0.5" if value == "ap05" else "0.7"))
            if i == 0:
                ax.set_title("Scene %s" % scene, fontsize=7.5)
            if i == len(ZONE_PANELS) - 1:
                ax.set_xlabel("Budget $N$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, name)
    plt.close(fig)


def plot_oracle_by_scene(plt, contrasts, out, scenes=SCENES):
    """LO11 - GO11 (AP@0.5) with and without attack, per scene and number of regions."""
    fig, axes = plt.subplots(1, len(scenes), figsize=(7.0, 2.0), sharey=True, squeeze=False)
    axes = axes[0]
    xs = np.arange(3)
    series = (("LO11 - GO11", "Localized attack", PALETTE["bar_dark"]),
              ("LO11 - GO11 clean", "Clean control", PALETTE["bar_light"]))
    for ax, scene in zip(axes, scenes):
        for k, (contrast, label, color) in enumerate(series):
            vals = [cell_mean(contrasts, "value", scope=scene, contrast=contrast, thr="05", G=G)[0]
                    for G in (4, 16, 64)]
            bars = ax.bar(xs + (k - .5) * .34, vals, .34, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + (.08 if v >= 0 else -.08), "%.2f" % v, ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=5.5)
        ax.axhline(0, color="black", lw=.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(["4", "16", "64"])
        ax.set_xlabel("Total regions $G$")
        ax.set_title("Scene %s" % scene, fontsize=7.5)
    axes[0].set_ylabel("LO11 $-$ GO11 (AP@0.5 points)")
    axes[0].legend(frameon=False)
    save(fig, out, "oracle_controlled_by_scene")
    plt.close(fig)


def table_exclusion_by_scene(results, out, alpha=MARGIN, scenes=SCENES):
    """Attacker-exclusion rates per scene in the target.

    ``attacker_absent`` is the share of decisions whose output comes from a triple without the attacker: for Global
    (frame level) the accepted triple is healthy or no triple is accepted and the ego-only prediction is returned;
    for Local the source triple of a target region is healthy. ``excluded_hypothesis`` refers to the target regions
    whose selected leave-one-out hypothesis k* is the attacker. For Local both are the mean over the cases of the
    fraction of target regions of each case, so that every case weighs the same. ``Local, mean over G`` is the
    unweighted mean of the four granularities.
    """
    g = read_csv(results / "exclusion" / "global_exclusion.csv")
    # column "delta" of local_exclusion.csv (= alpha)
    local = [r for r in read_csv(results / "exclusion" / "local_exclusion.csv")
             if abs(float(r["delta"]) - alpha) < 1e-12]
    table = []
    for scene in list(scenes) + ["pooled"]:
        for r in g:
            if r["scope"] == scene:
                n = int(r["cases"])
                table.append(dict(scene=scene, method="Global (%s)" % r["sampling"], decisions=n, target_regions="",
                                  attacker_absent=round(100. * (int(r["accepted_healthy"]) + int(r["none_accepted"])) / n, 1),
                                  healthy_triple_accepted=round(100. * int(r["accepted_healthy"]) / n, 1),
                                  ego_only_fallback=round(100. * int(r["none_accepted"]) / n, 1),
                                  excluded_hypothesis=""))
        absent, hypo = [], []
        for r in local:
            if r["scope"] == scene:
                n = int(r["cases"])
                absent.append(100. * float(r["source_healthy_case_share"]) / n)
                hypo.append(100. * float(r["excluded_attacker_case_share"]) / n)
                table.append(dict(scene=scene, method="Local G=%s" % r["G"], decisions=n,
                                  target_regions=int(r["target_regions"]),
                                  attacker_absent=round(absent[-1], 1), healthy_triple_accepted="",
                                  ego_only_fallback="", excluded_hypothesis=round(hypo[-1], 1)))
        table.append(dict(scene=scene, method="Local, mean over G", decisions="", target_regions="",
                          attacker_absent=round(float(np.mean(absent)), 1), healthy_triple_accepted="",
                          ego_only_fallback="", excluded_hypothesis=round(float(np.mean(hypo)), 1)))
    write_rows(out / "table_exclusion_by_scene.csv", table)
    return table


def per_scene_outputs(plt, sweep, contrasts, out, alpha=MARGIN, scenes=SCENES, results=None):
    """Every figure of the main text drawn separately for each scene, plus one overview figure per metric."""
    for scene in scenes:
        sub = out / ("scene_%s" % scene)
        plot_oracle(plt, contrasts, sub, scope=scene)
        plot_severity(plt, contrasts, sub, scope=scene)
        plot_budget(plt, sweep, sub, "whole_bev_budget", [("whole", "in")], scope=scene)
        plot_budget(plt, sweep, sub, "target_vs_outside_budget", [("target", "in"), ("target", "out")],
                    titles={("target", "in"): "Inside the targeted region",
                            ("target", "out"): "Outside the targeted region"}, scope=scene)
        plot_budget(plt, sweep, sub, "whole_bev_budget_ap07", [("whole", "in")], value="ap07", scope=scene)
        table_n10(sweep, sub, alpha, scope=scene)
    plot_budget_by_scene(plt, sweep, out, "budget_by_scene", alpha=alpha, scenes=scenes)
    plot_budget_by_scene(plt, sweep, out, "budget_by_scene_ap07", value="ap07", alpha=alpha, scenes=scenes)
    plot_oracle_by_scene(plt, contrasts, out, scenes=scenes)
    rows = []
    for scene in scenes:
        for r in table_n10(sweep, out / ("scene_%s" % scene), alpha, scope=scene):
            rows.append(dict(scene=scene, **r))
    write_rows(out / "table_n10_by_scene.csv", rows)
    if results is not None and (results / "exclusion").is_dir():
        table_exclusion_by_scene(results, out, alpha, scenes)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results", help="directory with sweep/, analysis/ and exclusion/")
    p.add_argument("--out", default=None, help="output directory (default: <results>/figures)")
    p.add_argument("--per_scene", action="store_true",
                   help="draw the figures of the main text for scenes 8, 96, 97 separately instead of pooled "
                        "(written to <out>/per_scene, the pooled files are left untouched)")
    a = p.parse_args(argv)
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "figures"
    plt = setup_matplotlib()
    sweep = read_csv(results / "sweep" / "ap_long.csv")
    contrasts = read_csv(results / "analysis" / "contrasts.csv")
    if a.per_scene:
        for row in per_scene_outputs(plt, sweep, contrasts, out / "per_scene", results=results):
            print(row)
        return
    alphas = sorted({margin_of_method_id(r["method"]) for r in sweep if r["method"].startswith("local_G")})
    plot_oracle(plt, contrasts, out)
    plot_severity(plt, contrasts, out)
    plot_budget(plt, sweep, out, "whole_bev_budget", [("whole", "in")])
    plot_budget(plt, sweep, out, "target_vs_outside_budget",
                [("target", "in"), ("target", "out")],
                titles={("target", "in"): "Inside the targeted region", ("target", "out"): "Outside the targeted region"})
    plot_budget(plt, sweep, out, "whole_bev_budget_ap07", [("whole", "in")], value="ap07")
    plot_margin_sensitivity(plt, sweep, out, alphas)
    print(table_n10(sweep, out))
    table_cells(sweep, out)
    table_cells(sweep, out, budget=7)
    if (results / "exclusion").is_dir():
        print(table_exclusion(results, out))
    if (results / "exclusion" / "local_exclusion_budget.csv").is_file():
        plot_exclusion_budget(plt, results, out)


if __name__ == "__main__":
    main()
