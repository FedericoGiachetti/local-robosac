<div align="center">

# Local ROBOSAC

### Leave-One-Out Consensus Against Localized Attacks in Multi-Agent Perception

[Federico Giachetti](https://github.com/FedericoGiachetti) · [Marco Frova](https://github.com/marcofrova) · [Piergiorgio Zannella](https://github.com/erzanna)

Bocconi University · Deep Learning for Computer Vision (20600), 2026

[**Paper**](docs/paper.pdf) · [**Paper ↔ code**](#from-the-paper-to-the-code) · [**Results**](results/) · [**Quick start**](#quick-start) · [**Citation**](#citation)

</div>

<p align="center">
  <img src="docs/motivation.jpg" width="100%"
       alt="Schematic intersection: ego, cars A-D and a roadside unit share perception; attacker E injects a false car">
  <br>
  <em>The ego vehicle fuses information perceived by nearby vehicles and a roadside unit. A malicious teammate can
  corrupt the fused perception, here by introducing a false detection.</em>
</p>

## Overview

Collaborative perception allows autonomous vehicles to overcome individual blind spots by sharing information about
their surroundings. By combining observations from multiple viewpoints, vehicles can detect objects that would otherwise
remain hidden. However, this collaboration introduces a vulnerability: a malicious participant can compromise the
quality of the combined predictions.

ROBOSAC (Li et al., ICCV 2023) addresses this problem by comparing predictions from different subsets of teammates with
those of the ego vehicle alone, the vehicle that receives and fuses the shared information. It selects a single subset
for the entire scene if sufficient agreement is found; otherwise, it relies on ego-only predictions. We investigate a
different threat scenario, in which an attacker deliberately targets a specific spatial region. In this setting,
excluding a teammate from the entire scene may unnecessarily discard useful information outside the attacked area.

We introduce **Local ROBOSAC**, a training-free defense that changes how collaboration is evaluated in two fundamental
ways. First, rather than relying on the potentially incomplete predictions of the ego vehicle, we measure agreement
across multiple collaborative predictions. Second, we assess this agreement independently across spatial regions,
allowing different subsets of teammates to contribute to different parts of the scene. By comparing the consistency of
predictions obtained without each teammate, we infer which teammate, if any, should be excluded from a given region.
The method requires neither knowledge of the attacker's identity nor the location of the attack, and retains the
original pretrained detection architecture.

<p align="center">
  <img src="docs/global_vs_local.png" width="85%"
       alt="Global ROBOSAC uses triple ABC everywhere; Local ROBOSAC picks a triple per region of a 2 x 2 grid">
  <br>
  <em>Global ROBOSAC keeps one subset of teammates for the whole scene (here ABC); Local ROBOSAC can keep a different
  subset in each region, excluding the attacker (E*) where it causes damage (ABC in the region of the attack target) and
  keeping its contribution elsewhere (ADE in the top regions).</em>
</p>

### Method overview

Explore the four steps of Local ROBOSAC, from sampling collaborative predictions to assembling the final detections.

<p align="center">
  <img src="docs/method_overview.png" width="90%"
       alt="Algorithm 1: decode the triples, assign boxes to regions, leave-one-out consensus and medoid, global NMS">
  <br>
  <em>Local ROBOSAC in four steps (Fig. 9). (01) Each of the N
  distinct triples of teammates (N is the sampling budget), sampled without replacement, is fused with the ego and
  decoded into a complete prediction; (02) the bird's-eye-view (BEV) output is split into G equal square regions, and
  each box goes to the region of its center; (03) in each region, C<sub>r</sub>(k) is the mean pairwise Jaccard among
  the triples without teammate k, so each exclusion hypothesis needs at least two such triples; if at least two
  hypotheses can be evaluated and the best C<sub>r</sub>(k) exceeds the runner-up by at least α, teammate k is excluded
  (otherwise no one is), and the medoid of the eligible triples supplies the boxes of the region; (04) the regional
  boxes are assembled and filtered by one global non-maximum suppression (NMS), which removes duplicates across region
  borders.</em>
</p>

Experiments on V2X-Sim 2.0, covering three scenes and 2,292 valid attack cases, show that Local ROBOSAC improves upon
the original defense. At the full sampling budget (N = 10 sampled triples), our method achieves average gains in
average precision (AP) of **8.7 points across the entire scene** and **18.9 points within the attacked region**, at an
intersection-over-union (IoU) threshold of 0.5.

Our results reveal an important trade-off: multi-sample consensus without spatial partitioning (G = 1 region) achieves
the best overall detection performance, while finer spatial partitions (larger G) provide stronger protection within the
attacked region at the full sampling budget.

## Main results

Paper Table 1: AP@0.5 (AP at IoU 0.5, in points) at budget N = 10 distinct triples and α = 0.05, over the whole BEV and
inside and outside the attack target. Each value is the unweighted mean over the eight attack conditions (placement A/B
× target side q = 4, 8, 16, 32 m) of the AP pooled over the 2,292 valid cases of V2X-Sim scenes 8, 96 and 97; in
parentheses, the difference from Global ROBOSAC.

| Selector | Whole BEV | Inside the target | Outside the target |
| --- | ---: | ---: | ---: |
| Ego-only | 45.4 | 63.0 | 39.4 |
| Clean-all (no attack) | 72.2 | 86.2 | 68.1 |
| Attacked-all (no defense) | 64.2 | 33.5 | 66.6 |
| Global ROBOSAC | 60.8 | 51.6 | 57.7 |
| Local ROBOSAC, G = 1 | 71.9 (**+11.1**) | 67.3 (+15.7) | 68.3 (**+10.6**) |
| Local ROBOSAC, G = 4 | 70.5 (+9.7) | 67.3 (+15.7) | 67.5 (+9.7) |
| Local ROBOSAC, G = 16 | 68.3 (+7.5) | 72.3 (+20.7) | 64.6 (+6.8) |
| Local ROBOSAC, G = 64 | 67.3 (+6.5) | 75.0 (**+23.4**) | 63.2 (+5.4) |
| Local ROBOSAC, mean over G | 69.5 (**+8.7**) | 70.5 (**+18.9**) | 65.9 (**+8.1**) |

- **Consistent whole-scene improvements.** Local ROBOSAC outperforms Global ROBOSAC across every evaluated sampling
  budget and spatial granularity. With G = 1 and N = 10, it reaches 71.9 AP, nearly matching the attack-free reference
  of 72.2 AP.
- **Stronger regional protection.** At the full sampling budget, finer spatial partitions improve detection performance
  within the attacked region. Local ROBOSAC with G = 64 reaches 75.0 AP, outperforming Global ROBOSAC by 23.4 points.
- **Attacker-free output.** At N = 10, an average of 77.3% of Local ROBOSAC's target-intersecting regions use
  predictions from attacker-free triples, averaging over cases and spatial granularities, compared with 67.2% for
  Global ROBOSAC, including its ego-only fallback. See
  [attacker-exclusion diagnostics](results/README.md#attacker-exclusion-aggregation) for the complete analysis.

<table>
  <tr>
    <td width="59%" align="center" valign="bottom">
      <img src="results/figures/whole_bev_budget.png" width="100%"
           alt="Whole-BEV AP@0.5 versus the budget N for Global ROBOSAC and Local ROBOSAC with G = 1, 4, 16, 64">
    </td>
    <td width="41%" align="center" valign="bottom">
      <img src="results/figures/target_vs_outside_budget.png" width="100%"
           alt="AP@0.5 inside (top) and outside (bottom) the target versus the budget N, same methods">
    </td>
  </tr>
  <tr>
    <td align="center" valign="top"><em>Fig. 1: whole-BEV AP@0.5 versus the budget N.</em></td>
    <td align="center" valign="top"><em>Fig. 2: AP@0.5 inside and outside the target versus N (boxes assigned by
    their center, each side matched separately, so the two are not additive).</em></td>
  </tr>
</table>

<p align="center">
  <em>Experimental results: unweighted mean over the eight attack conditions of the pooled AP, α = 0.05; horizontal
  lines are the Clean-all, Attacked-all and ego-only references.</em>
</p>

<p align="center">
  <img src="results/figures/qualitative.png" width="100%"
       alt="One frame in four bird's-eye panels: ground truth, ego-only, attacked and Local ROBOSAC detections">
  <br>
  <em>Qualitative detection example (Fig. 6): scene 8, frame 89, placement A, target side
  q = 16 m (red square); Local ROBOSAC with G = 1 and all ten triples. Blue: ground truth; green and orange: true and
  false positives at IoU 0.5; magenta dashed: missed objects; star: ego vehicle. Local ROBOSAC keeps 11 true positives
  and removes the 17 false positives of the attacked prediction.</em>
</p>

## From the paper to the code

The following tables provide a direct correspondence between the paper, its implementation, and the associated
experimental results. Function names link directly to their definitions.

The implementation follows the notation introduced in the paper. A complete reference, including legacy identifiers
retained for reproducibility, is available in [Notation](docs/reproducibility.md#notation).

**Method and protocol**

| Paper | Content | Code |
| --- | --- | --- |
| §2, Eq. 1 | Frozen detector (MeanFusion, authors' checkpoint); fusion and decoding of each team | [`runtime.build_model`](local_robosac/runtime.py#L78), [`inference.TorchEngine`](local_robosac/inference.py#L350), on top of [`coperception/`](coperception/) |
| §3.1 | One attacker among five teammates; seeded per-frame order of the 10 distinct triples (budget N) | [`manifest.draw_attacker`](local_robosac/manifest.py#L245), [`manifest.distinct_order`](local_robosac/manifest.py#L228) |
| §3.2, Eq. 2 | Localized attack: the authors' PGD loop (Δ = 0.5, 15 steps of 0.1), loss restricted to the anchors in Q<sub>q</sub> (the perturbation itself is not spatially constrained) | [`attack.pgd`](local_robosac/attack.py#L85), [`attack.target_loss`](local_robosac/attack.py#L79), [`geometry.loss_locations`](local_robosac/geometry.py#L77) |
| §3.2 | Target center: Protocols A and B, shared across q when still valid | [`geometry.placement_a`](local_robosac/geometry.py#L114), [`geometry.placement_b`](local_robosac/geometry.py#L127), [`manifest.frame_rows`](local_robosac/manifest.py#L301) |
| §3.3, Alg. 1 | Local ROBOSAC on one frame | [`consensus.local_robosac`](local_robosac/consensus.py#L214) |
| §3.3 | Each box goes to the region of its center (G = 1, 4, 16, 64) | [`geometry.regions_of`](local_robosac/geometry.py#L215) |
| §3.3, Eq. 3 | Leave-one-out consensus C<sub>r</sub>(k): mean pairwise Jaccard (symmetrized, J<sub>sym</sub> in Fig. 9), Hungarian matching at IoU 0.5 | [`consensus.consensus_scores`](local_robosac/consensus.py#L144), [`consensus.pair_agreement`](local_robosac/consensus.py#L97) |
| §3.3, Eq. 4–5 | Margin m<sub>r</sub> ≥ α and exclusion; medoid of the eligible triples | [`consensus.decide`](local_robosac/consensus.py#L181), [`consensus.medoid`](local_robosac/consensus.py#L172) |
| §3.3 | Regional assembly and one global NMS | [`boxes.nms_predictions`](local_robosac/boxes.py#L56) |
| §1, §3.1 | Global ROBOSAC: first triple with Jaccard ≥ ε = 0.3 to the ego-only prediction, else ego-only | [`consensus.global_robosac`](local_robosac/consensus.py#L63) |
| §4 | V2X-Sim 2.0 scenes 8, 96, 97; eight attack conditions; 2,292 valid of 2,400 cases | [`runtime.dataset`](local_robosac/runtime.py#L120), [`manifest.py`](local_robosac/manifest.py), [`validity.csv`](results/analysis/validity.csv) |
| §5 | AP@0.5 / AP@0.7 pooled per condition; whole BEV, inside and outside the target | [`evaluation.pooled_ap`](local_robosac/evaluation.py#L66), [`evaluation.selected_record`](local_robosac/evaluation.py#L90) |
| §5.1–5.3 | Budget sweep N = 1–10 over G and α, both methods on the same triples | [`sweep.case_predictions`](local_robosac/sweep.py#L42) |
| App. A, Table 2 | Generalization to other team sizes and attacker counts; per-frame computational cost | analytical, no code |
| App. B | Two inference stages saving per-frame predictions, with blocking checks; synthetic tests | [`inference.run_shared`](local_robosac/inference.py#L510), [`inference.run_case_gates`](local_robosac/inference.py#L712), [`tests/`](tests/) |
| App. C.1 | Privileged oracles GO11 and LO11 | [`oracles.global_oracle`](local_robosac/oracles.py#L104), [`oracles.local_oracle`](local_robosac/oracles.py#L110) |
| App. C.3 | Attacker-exclusion diagnostics at N = 10: attacker-free source, true attacker excluded, healthy triple, ego-only fallback | [`exclusion.worker`](local_robosac/exclusion.py#L51), [`exclusion.summarize`](local_robosac/exclusion.py#L108) |

**Figures and tables**

| Paper | Result | Produced by |
| --- | --- | --- |
| Fig. 1 | [`whole_bev_budget`](results/figures/whole_bev_budget.png) | `figures` ← `sweep` |
| Table 1 | [`table_n10.csv`](results/figures/table_n10.csv); reference rows in [`ap_long.csv`](results/sweep/ap_long.csv) | `figures` ← `sweep` |
| Fig. 2 | [`target_vs_outside_budget`](results/figures/target_vs_outside_budget.png) | `figures` ← `sweep` |
| Table 2 | per-frame computational cost | analytical |
| Fig. 3 | [`oracle_controlled`](results/figures/oracle_controlled.png) | `figures` ← `analysis` |
| Fig. 4a–c | [`attack_severity`](results/figures/attack_severity.png), [`whole_bev_budget_ap07`](results/figures/whole_bev_budget_ap07.png), [`margin_sensitivity`](results/figures/margin_sensitivity.png) | `figures` ← `analysis`, `sweep` |
| Fig. 5 | [`error_locations`](results/figures/error_locations.png), [`.csv`](results/figures/error_locations.csv) | `error_locations` † |
| Table 3 | [`table_cells_n10.csv`](results/figures/table_cells_n10.csv) (rows `pooled`; also per scene) | `figures` ← `sweep` |
| Fig. 6 | [`qualitative`](results/figures/qualitative.png) | `qualitative` † |
| Table 4 | [`table_exclusion.csv`](results/figures/table_exclusion.csv) | `figures` ← `exclusion` |
| Fig. 7 | [PNG](results/figures/exclusion_budget.png) · [PDF](results/figures/exclusion_budget.pdf) | `figures` ← `exclusion` ([per-budget CSVs](results/README.md#attacker-exclusion-aggregation)) |
| Fig. 8 | [`per_scene/budget_by_scene`](results/figures/per_scene/budget_by_scene.png) | `figures --per_scene` ← `sweep` |
| Table 5 | [`per_scene/table_n10_by_scene.csv`](results/figures/per_scene/table_n10_by_scene.csv); last two columns from [`table_exclusion_by_scene.csv`](results/figures/per_scene/table_exclusion_by_scene.csv) | `figures --per_scene` ← `sweep`, `exclusion` |
| Table 6 | [`per_scene/table_exclusion_by_scene.csv`](results/figures/per_scene/table_exclusion_by_scene.csv) | `figures --per_scene` ← `exclusion` |
| Fig. 9 | [`method_overview.png`](docs/method_overview.png) | illustration |

`figures ← sweep` means drawn by `python -m local_robosac.figures` from the committed CSV files in
[`results/sweep/`](results/sweep/) (likewise `analysis` and `exclusion`), so the item regenerates in the
[Quick start](#quick-start). Those CSV files and the items marked † are computed from the per-frame predictions by the
[Full pipeline](#full-pipeline). Every figure of `results/figures/` is committed as PNG and PDF; the other files are
described in [`results/README.md`](results/README.md).

## Quick start

The quick start runs on a CPU and needs no dataset: it runs the tests and regenerates Figs. 1–4, 7 and 8 and Tables 1
and 3–6 of the paper from the committed CSV files (Figs. 5–6 need the per-frame predictions; Table 2 is analytical). It requires
Python 3.9–3.11 (3.12 and later are not supported); run every command from the repository root.

```bash
git clone https://github.com/FedericoGiachetti/local-robosac.git
cd local-robosac
python3.11 -m venv ~/venvs/local-robosac
source ~/venvs/local-robosac/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

The test suite contains 55 tests and completes in approximately one minute in the tested environment. The tests are
synthetic and cover geometry, frozen seeds and hashes, Global and Local ROBOSAC, oracles, pooled AP and the whole
analysis chain with a stand-in detector. Then rebuild
the figures and tables and compare the tables with the committed ones (`cmp` prints nothing):

```bash
OUT=/tmp/local-robosac-figures
python -m local_robosac.figures --results results --out "$OUT"
python -m local_robosac.figures --results results --out "$OUT" --per_scene
for f in table_n10.csv table_cells_n10.csv table_cells_n7.csv table_exclusion.csv per_scene/table_n10_by_scene.csv per_scene/table_exclusion_by_scene.csv; do cmp "results/figures/$f" "$OUT/$f"; done
```

The first `figures` command writes Fig. 7 as `exclusion_budget.pdf` and `exclusion_budget.png` in `$OUT`, using the
committed Global and Local per-budget CSVs.

## Full pipeline

Recomputes the predictions and every result in `results/` from the dataset. It needs Linux x86_64, one NVIDIA GPU
whose driver supports CUDA 11.7, and Python 3.9.

- **Dataset:** the [preprocessed V2X-Sim 2.0 detection split](https://drive.google.com/file/d/1ZM_JkugZHmTwkR1gwG8ZuFq0YBwPDcDV/view?usp=drive_link);
  `DATA` below is its test folder, with `agent0` to `agent5`.
- **Checkpoint:** `epoch_49.pth` (not `epoch_advtrain_49.pth`) from the
  [authors' folder](https://drive.google.com/drive/folders/1dGEYIzc5ITFKR0TSZfXPYAIw2GBo4oBT?usp=share_link), placed in
  `coperception/ckpt/meanfusion/`; SHA256 `d2b1b70079655f81c3e5f5ea7c8c166963a56ff294ea8d0a1326e38328928d59`.
- **Environment:** the pinned experimental environment, installed using the commands below
  ([details](docs/reproducibility.md#gpu-environment)):

```bash
conda create -n local-robosac -c conda-forge python=3.9.23
conda activate local-robosac
pip install --no-deps -r requirements-gpu.txt
```

Run the following six steps, using a new directory outside the repository for `RUNS`:

```bash
DATA=$HOME/data/V2X-Sim-det/test
CKPT=coperception/ckpt/meanfusion/epoch_49.pth
RUNS=$HOME/local-robosac-runs
# 1. Attackers and sampled triples (CPU, seconds)
python -m local_robosac.manifest attackers --out "$RUNS/manifest/attackers.csv" --sequence_out "$RUNS/manifest/sequence.csv"
# 2. Clean stage (GPU): ego-only, Clean-all and the ten clean triples of every frame
python -m local_robosac.inference shared --data "$DATA" --resume "$CKPT" --attackers "$RUNS/manifest/attackers.csv" --out "$RUNS/clean_stage"
# 3. Attack cases: target squares for placements A and B and q = 4, 8, 16, 32 m (CPU)
python -m local_robosac.manifest cases --attackers "$RUNS/manifest/attackers.csv" --sequence "$RUNS/manifest/sequence.csv" --shared "$RUNS/clean_stage" --out "$RUNS/manifest/cases.csv"
# 4. Attack stage (GPU), in two independent halves of the frames
python -m local_robosac.inference cases --data "$DATA" --resume "$CKPT" --manifest "$RUNS/manifest/cases.csv" --shared "$RUNS/clean_stage" --frames 0-49 --out "$RUNS/attack_0-49"
python -m local_robosac.inference cases --data "$DATA" --resume "$CKPT" --manifest "$RUNS/manifest/cases.csv" --shared "$RUNS/clean_stage" --frames 50-99 --out "$RUNS/attack_50-99"
# 5. Analyses of the saved predictions (CPU): results/analysis, results/sweep, results/exclusion
for m in analysis sweep exclusion; do
  python -m local_robosac.$m --case_run "$RUNS/attack_0-49" "$RUNS/attack_50-99" --shared_run "$RUNS/clean_stage" --sequence "$RUNS/manifest/sequence.csv" --out "$RUNS/results/$m" --workers 4
done
# 6. Figures and tables (CPU): results/figures
python -m local_robosac.figures --results "$RUNS/results" --out "$RUNS/results/figures"
python -m local_robosac.figures --results "$RUNS/results" --out "$RUNS/results/figures" --per_scene
for m in error_locations qualitative; do
  python -m local_robosac.$m --case_run "$RUNS/attack_0-49" "$RUNS/attack_50-99" --shared_run "$RUNS/clean_stage" --sequence "$RUNS/manifest/sequence.csv" --out "$RUNS/results/figures"
done
```

For Fig. 7, step 5 writes the two per-budget CSVs to `$RUNS/results/exclusion`. Step 6 reads them and renders the figure.

The inference stops unless the four blocking checks of paper App. B pass: scene-8 regression of the authors' AP, PGD
identity, clean reproduction and attack independence. Their conditions and tolerances, the frozen seeds, expected
hashes, timings and tested environments are in [`docs/reproducibility.md`](docs/reproducibility.md). The per-frame
predictions (NPZ) are not distributed.

## Repository structure

```text
local_robosac/                         ours; each module runs as python -m local_robosac.<module>
  manifest.py geometry.py frames.py    data: attackers, triples, cases; target, regions, frames
  runtime.py boxes.py attack.py        model: frozen detector, authors' NMS; localized PGD
  inference.py cache.py                inference: clean and attack stages; verified loading
  consensus.py oracles.py              defenses: Global and Local ROBOSAC; GO11, LO11 oracles
  evaluation.py analysis.py            evaluation: pooled AP; severity, Global, oracles
  sweep.py exclusion.py                evaluation: budget sweep; attacker exclusion
  figures.py qualitative.py            figures and tables of the paper
  error_locations.py                   location of the attack-induced errors (Fig. 5)
tests/                                 ours; 55 synthetic CPU tests (no data, no GPU)
results/                               ours; CSV, JSON and figures behind the paper (see results/README.md)
docs/                                  ours; paper, README figures, reproducibility notes
  ROBOSAC_*.md                         inherited: the authors' README, installation and experiment notes
requirements.txt                       ours; CPU environment (Quick start)
requirements-gpu.txt                   ours; pinned environment of the experiments (Full pipeline)
CITATION.cff                           ours; citation metadata
coperception/                          inherited: ROBOSAC (Li et al., ICCV 2023) and CoPerception, MIT license
figs/                                  inherited: the authors' teaser
```

`coperception/` was imported unmodified in commit `fa62d51`, and `git diff fa62d51 HEAD -- coperception` shows the only
two changes: [`mean_ap.py`](coperception/coperception/utils/mean_ap.py) imports `mmcv` optionally (it only prints the
AP table), and [`tools/det/robosac.py`](coperception/tools/det/robosac.py), the authors' experiment script, which
`local_robosac` does not use, gained a seed, scene and frame selection and a GPU-visibility workaround. `local_robosac`
uses, without modification, the authors' MeanFusion detector and fusion, `V2XSimDet` loader, post-processing and NMS,
Hungarian matcher ([`box_matching.py`](coperception/tools/det/box_matching.py)) and focal loss. Their AP code serves
only the scene-8 regression check; the pooled AP of the paper is ours ([`evaluation.py`](local_robosac/evaluation.py))
and follows their matching and AP rules.

## Citation

```bibtex
@misc{giachetti2026localrobosac,
  title  = {Local ROBOSAC: Leave-One-Out Consensus Against Localized Attacks in Multi-Agent Perception},
  author = {Giachetti, Federico and Frova, Marco and Zannella, Piergiorgio},
  year   = {2026},
  note   = {Project of the course Deep Learning for Computer Vision (20600), Bocconi University},
  url    = {https://github.com/FedericoGiachetti/local-robosac}
}
```

## Acknowledgements and license

Local ROBOSAC builds on [ROBOSAC](https://arxiv.org/abs/2303.09495) (Li, Fang, Bai, Chen, Juefei-Xu, Feng, ICCV 2023)
and [CoPerception](https://github.com/coperception/coperception), and is evaluated on V2X-Sim 2.0 (Li et al., RA-L
2022). MIT license ([`LICENSE`](LICENSE)): Copyright (c) 2023 coperception; Copyright (c) 2026 Federico Giachetti,
Marco Frova, Piergiorgio Zannella (Local ROBOSAC additions).
