# Results

Compact outputs behind the figures and tables of the [paper](../docs/paper.pdf) (except the analytical Table 2
and the method illustration of Fig. 9), written by the modules of `local_robosac` from saved predictions;
nothing is typed in by hand. The paper item behind each file is listed in
[From the paper to the code](../README.md#from-the-paper-to-the-code), and the commands are in the
[Quick start](../README.md#quick-start) and the [Full pipeline](../README.md#full-pipeline).

| File | Content | Produced by |
| --- | --- | --- |
| [`analysis/ap_cells.csv`](analysis/ap_cells.csv) | pooled AP@0.5 / AP@0.7 of every condition (Clean-all, attacked-all, ego-only, Global ROBOSAC, GO11, LO11 for G = 4, 16, 64, and their attack-free controls) per cell (placement, q) and scope (all scenes pooled, or one scene) | `analysis` |
| [`analysis/contrasts.csv`](analysis/contrasts.csv) | differences of pooled AP in points: attack severity (Clean-all − attacked-all), Global ROBOSAC against the references, LO11 − GO11 with and without attack | `analysis` |
| [`analysis/case_metrics.csv`](analysis/case_metrics.csv) | one row per attack case: attacker, Global ROBOSAC decision, choice of GO11 | `analysis` |
| [`analysis/validity.csv`](analysis/validity.csv) | valid and invalid placements per scene, placement and q, with the reason of the invalid ones | `analysis` |
| [`sweep/ap_long.csv`](sweep/ap_long.csv) | pooled AP of Global ROBOSAC, Local ROBOSAC (G = 1, 4, 16, 64; margins 0–0.5) and the references for every budget N = 1–10, cell, scope and population (whole BEV, inside / outside the target) | `sweep` |
| [`exclusion/`](exclusion/) | Global exclusion diagnostics for `paper_N7` and `distinct_N10`, and Local diagnostics at N = 10 (target-region counts and per-case shares) | `exclusion` |
| [`global_exclusion_budget.csv`](exclusion/global_exclusion_budget.csv) · [`local_exclusion_budget.csv`](exclusion/local_exclusion_budget.csv) | Fig. 7 inputs for N = 1–10, per scene and pooled, using distinct triples and α = 0.05 for Local | `exclusion` |
| [`figures/`](figures/) | figures (PNG and PDF) and tables (CSV) of the paper | `figures` (`--per_scene` for `figures/per_scene/`), `error_locations`, `qualitative` |

Each analysis folder has a `report.json` with the SHA256 of the inputs it verified (manifest, sequence of triples,
checkpoint, per-frame files) and the code identity of the run that produced the predictions. `figures/qualitative` and
`figures/error_locations` need the per-frame predictions; every other figure and table is regenerated from the CSV
files above.

## Beyond the paper

- `figures/per_scene/scene_8/`, `scene_96/`, `scene_97/`: Fig. 1, 2, 3, 4a, 4b and `table_n10.csv` on a single scene.
- `figures/per_scene/oracle_controlled_by_scene` (LO11 − GO11 per scene) and `budget_by_scene_ap07` (Fig. 8 with
  AP@0.7).
- `figures/table_cells_n7.csv`: Table 3 at budget N = 7 distinct triples of the sweep. It is not the original protocol
  of seven draws with replacement; the Global ROBOSAC AP of that protocol is condition `global` in
  `analysis/ap_cells.csv`.
- Rows with `scope` 8, 96 or 97 in `analysis/` and `sweep/` hold the per-scene values.

Table 1 takes its reference rows from the methods `ego_only`, `clean_all` and `fault_all` of `sweep/ap_long.csv` at
N = 10. Tables 5 and 6 come from `figures/per_scene/`: Table 5 is the `whole` column of `table_n10_by_scene.csv`, and
its Valid cases and Ego-only (%) columns are `decisions` and `ego_only_fallback` of the `Global (paper_N7)` rows of
`table_exclusion_by_scene.csv`; Table 6 is `table_exclusion_by_scene.csv`. Table 3 is the `pooled` rows of
`figures/table_cells_n10.csv`, and Table 4 is `figures/table_exclusion.csv`.

## Aggregation

Aggregates over the eight attack conditions (placement A/B × q = 4, 8, 16, 32 m) are unweighted means of the pooled AP
of each condition. The detections and ground truth of all frames of a condition are pooled before the AP is computed,
so these are not means of frame APs. AP inside and outside the target are matched again inside each population and are
not additive.

## Attacker-exclusion aggregation

[`exclusion_budget.pdf`](figures/exclusion_budget.pdf) and [`exclusion_budget.png`](figures/exclusion_budget.png) use
the pooled rows of the two per-budget CSVs. The solid Global curve includes ego-only fallback and the dotted curve
counts only accepted healthy triples. The Local curves divide `source_healthy_case_share` by `cases`. At N = 10,
the plotted rates match Table 4's `distinct_N10` Global row and its Local rows at α = 0.05.

Global ROBOSAC takes one decision per valid attack case, so its rates are counts divided by the number of cases. For
Local ROBOSAC the plain columns of `exclusion/local_exclusion.csv` (`target_regions`, `excluded_attacker`,
`excluded_other`, `not_excluded`, `source_healthy`) are summed over the cases, so a case with more target regions weighs
more; `cases_all_*` are strict per-case flags. `excluded_attacker_case_share` and `source_healthy_case_share` add, for
each case, the fraction of its target regions; divided by `cases`, every case weighs the same, as for Global ROBOSAC.
For G = 1 the two aggregations coincide. `figures/table_exclusion.csv` and
`figures/per_scene/table_exclusion_by_scene.csv` report the case-weighted means; the plain counts remain in
`local_exclusion.csv`. Pooled at α = 0.05, for G = 1 / 4 / 16 / 64:

| | G = 1 | G = 4 | G = 16 | G = 64 |
| --- | ---: | ---: | ---: | ---: |
| attacker excluded, case-weighted (table) | 72.6 | 72.7 | 70.9 | 60.5 |
| attacker excluded, plain region counts | 72.6 | 71.7 | 71.1 | 63.1 |
| attacker-free source triple, case-weighted (table) | 79.1 | 77.7 | 78.4 | 74.1 |
| attacker-free source triple, plain region counts | 79.1 | 77.4 | 78.9 | 76.2 |
| every target region from an attacker-free triple, share of cases (`cases_all_source_healthy`) | 79.1 | 63.0 | 47.4 | 33.8 |

The paper's 77.3% (Local, mean over G) is the mean over G of the case-weighted attacker-free row, a mean of per-case
fractions of target regions. The share of cases whose target regions all come from an attacker-free triple equals it
for G = 1 and is lower for finer G (mean 55.8%). Global's 67.2% (`distinct_N10`) is a plain share of cases.

Local `attacker_excluded` counts the target regions in which the best leave-one-out hypothesis
k<sup>*</sup><sub>r</sub> is the attacker **and** the margin between k<sup>*</sup><sub>r</sub> and the runner-up
reaches α, so that the exclusion actually takes place (`excluded_attacker`). Regions where k<sup>*</sup><sub>r</sub>
is the attacker but the margin is not reached count as `not_excluded`, and regions where an excluded
k<sup>*</sup><sub>r</sub> is another collaborator as `excluded_other`. Global `attacker_excluded` (the accepted triple
is healthy, or the output is ego-only) is a different decision unit: the two are not comparable as identification
accuracy.

## Notation

The result files keep the identifiers under which they were written: the consensus margin α is `d` in the method ids
`local_G<G>_d<α>`, the column `delta` of `exclusion/local_exclusion.csv` (and of `local_exclusion_budget.csv`) and the key `deltas` of the JSON files;
Attacked-all is `fault_all` (Fault-all in `analysis/contrasts.csv`). The code uses α (`alpha`); see
[Notation](../docs/reproducibility.md#notation).

## Provenance

- The predictions behind these results were computed by the inference stages of `local_robosac.inference` as they
  were before the code was reorganised, and converted once to the layout of this repository (same boxes, same scores,
  same loss trajectories; the files of the attack variants that are not part of the study were dropped). The
  conversion regenerated the attackers, the sampled triples and the case manifest with the code of this repository and
  checked that they equal the originals (identical SHA256 for attackers and triples, identical rows and seeds for the
  cases).
- The reorganised inference was run again on two frames of scene 8 in the environment of the experiments: the 139
  predictions (clean stage, Fault-all, the six triples with the attacker, PGD loss trajectories) are identical to the
  original ones (maximum absolute difference 0).
- The analyses were rerun on the converted predictions and give the same pooled AP values, contrasts and exclusion counts
  as the original analyses (differences of 0 on 42,240 AP rows and 448 contrasts).
- Detector regression on scene 8 (original AP of ego-only and Clean-all, AP@0.5 / AP@0.7 in points): measured
  64.09 / 61.99 and 81.80 / 79.59 against the reference values 64.09 / 61.99 and 81.80 / 79.60, within the tolerance
  of 1e-4 on the AP fractions.
- SHA256 of the frozen inputs: attackers `1544cb882b2d36478134157a61c425de4f413499ca00fdad80c746e40c40cca3`,
  sampled triples `76d60c00ec80bddb52562867d37472656dafa4d924f10d243cd99a50dc1985db`, checkpoint
  `d2b1b70079655f81c3e5f5ea7c8c166963a56ff294ea8d0a1326e38328928d59`.
- The two `*_case_share` columns of `exclusion/local_exclusion.csv` come from a later run of `exclusion.py` on the same
  verified inputs; all 160 rows and all other columns are byte-identical to those of the earlier run.
  `exclusion/report.json` was not rewritten by the later run: it is the report of the earlier run (same schema, inputs, margins and grids) and does not describe the share columns; that run
  cannot be repeated from the repository because the predictions are not distributed.
- The SHA256 of `local_robosac/sweep.py` and `local_robosac/consensus.py` recorded in `sweep/config.json` and
  `sweep/report.json` are those of an earlier version of these files. The current files differ from them only by renamings to the paper's notation (α,
  C<sub>r</sub>(k), k<sup>*</sup><sub>r</sub>, E<sub>r</sub>) and by the shared method-id helper; the decisions and the
  stored identifiers are unchanged, which was verified by comparing the syntax trees, running both versions on the same
  inputs and regenerating every figure and table. The recorded hashes are left as they are.
- `code_sha256` and `config_sha256` in the `report.json` files identify the inference that produced the predictions (see
  the first bullet); they are not expected to match the current files. Renaming the PGD constants in `attack.py` and
  `inference.py` changes `code_sha256` for new runs only; `config_sha256` of new runs is unchanged, because the
  configuration keeps the authors' keys `eps`, `alpha`, `adv_iter`.
- Relabelled figures: only the labels changed (legend "Localized attack", consensus margin α). `oracle_controlled`
  and `margin_sensitivity` (formerly named `delta_sensitivity`; same bytes) were not redrawn after the relabelling;
  the per-scene oracle figures were redrawn from the same CSV files with matplotlib 3.7.5 (`requirements-gpu.txt`).
  With that version, the 24 PNGs drawn by `figures.py` are pixel-identical to the committed ones and all CSV tables
  regenerate byte-identically. `figures/table_exclusion.csv` was regenerated after the renaming: only the label
  changed from `(delta=0.05)` to `(alpha=0.05)`.
