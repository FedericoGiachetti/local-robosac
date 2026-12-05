# Reproducibility notes

Details behind the [Quick start](../README.md#quick-start) and the [Full pipeline](../README.md#full-pipeline) of the
README. Every command runs from the repository root: the repository is not installed as a package, and importing
`local_robosac` puts `./coperception` on `sys.path` (from another directory, set `PYTHONPATH` to the repository root).

## Tested configurations

| Configuration | Checked | Status |
| --- | --- | --- |
| Linux x86_64, NVIDIA GPU, Python 3.9.23 (conda-forge), `requirements-gpu.txt` | inference and analyses of the experiments (the predictions behind the committed results come from an earlier version of the inference, converted once: [provenance](../results/README.md#provenance)) | environment of the experiments |
| macOS arm64, Python 3.11.13, `requirements.txt` (numpy 2.4.6, scipy 1.17.1, shapely 2.2.0, matplotlib 3.11.2, torch 2.15.0) | tests 54/54; Quick-start tables byte-identical | verified |
| macOS arm64, Python 3.9.6, numpy 1.23.5, scipy 1.10.1, shapely 2.0.7, matplotlib 3.7.5, torch 1.13.1 | tests 54/54; Quick-start tables byte-identical, PNGs pixel-identical | verified |
| macOS arm64, Python 3.9.6, `requirements-gpu.txt` without the `nvidia-*` lines (no CUDA) | installation, imports, construction of the detector (no checkpoint), `inference shared --help`, tests 54/54 | verified; inference on data not run |
| other Linux machines with an NVIDIA GPU, `requirements-gpu.txt` | | not tested |
| inference without a GPU (CPU fallback) on the dataset | | not tested, expected to be much slower |
| Python 3.10 | | not tested |
| Python 3.7–3.8 | | not verified (the authors' `environment.yml` uses 3.7.2) |
| Python 3.12 or later | | not supported |
| native Windows | | not supported; WSL not tested |

Peak memory, disk use and the GPU model of the experiments were not recorded.

## Python and operating system

- Python 3.9–3.11. Python 3.12 and later are not supported: the authors'
  [`box_matching.py`](../coperception/tools/det/box_matching.py) imports the module `imp`, removed in Python 3.12.
- Linux and macOS. Native Windows is not supported: the tests and the analyses import `local_robosac.inference`, which
  uses the Unix-only module `resource`; WSL is not tested.
- Expected warnings in the tests: a `DeprecationWarning` for `imp` and, with matplotlib 3.7.5, pyparsing deprecation
  warnings.

## CPU environment

[`requirements.txt`](../requirements.txt) gives lower bounds, the oldest verified versions. With the pins of
[`requirements-gpu.txt`](../requirements-gpu.txt) (matplotlib 3.7.5) all 25 PNGs drawn by `figures.py` are
pixel-identical to the committed ones, most of which record matplotlib 3.8.4 in their metadata; for them, create the
environment with `python3.9` and install

```bash
pip install numpy==1.23.5 scipy==1.10.1 shapely==2.0.7 matplotlib==3.7.5 torch==1.13.1
```

Other matplotlib versions may render the same CSV values slightly differently. Without `--out`,
`python -m local_robosac.figures` writes to `results/figures` and overwrites the committed files; `--per_scene` writes
only `<out>/per_scene`.

### Reproducing Fig. 7

The [Quick start](../README.md#quick-start) renders [Fig. 7](../results/figures/exclusion_budget.pdf) on CPU from the
committed [Global](../results/exclusion/global_exclusion_budget.csv) and
[Local](../results/exclusion/local_exclusion_budget.csv) per-budget CSVs.

To recompute those CSVs from verified per-frame predictions, run the `exclusion` command in step 5 of the
[Full pipeline](../README.md#full-pipeline), then run `figures` in step 6 with the same results directory. Both methods
use the first N triples in the sweep's distinct sampling order. Local uses α = 0.05, stored as `delta` in its CSV.

## GPU environment

[`requirements-gpu.txt`](../requirements-gpu.txt) lists verbatim the 50 packages of the environment of the experiments
(recorded 2026-11-14): Linux x86_64, Python 3.9.23 (conda-forge), torch 1.13.1 and torchvision 0.14.1 from PyPI, whose
Linux wheels use the CUDA 11.7 runtime of the four `nvidia-*-cu11` wheels in the list; the NVIDIA driver must support
CUDA 11.7. Any Python 3.9 environment can be used (`conda` as in the README, or `python3.9 -m venv`).

- `--no-deps` is required: `nuscenes-devkit` 1.0.9 declares `Pillow<=6.2.1` (no wheels after Python 3.8) together
  with jupyter, motmetrics and opencv-python. It was installed without its dependencies next to pillow 10.0.1, and only
  `nuscenes.utils.data_classes` is used. Since every package is pinned, the installation order does not matter.
- `pip check` then reports the unmet requirements of `nuscenes-devkit` (jupyter, motmetrics, opencv-python,
  Pillow<=6.2.1); this is expected.
- `mmcv` is not needed: the authors' `mean_ap.py` falls back to `print`.
- Beyond `requirements.txt`, the detector imports torchvision, opencv, nuscenes-devkit and pyquaternion; the other pins
  only reproduce the environment of the experiments.
- On macOS, where the `nvidia-*` wheels do not exist, install the other pins:

  ```bash
  grep -v '^nvidia-' requirements-gpu.txt > /tmp/requirements-gpu-nocuda.txt
  pip install --no-deps -r /tmp/requirements-gpu-nocuda.txt
  ```

  Without CUDA the inference runs on the CPU (`runtime.py` uses CUDA only when available). This setup was checked up to
  installation, imports, construction of the detector, `--help` and the tests, not on the dataset.

## Data and checkpoint

- **Dataset.** The code reads the folders `agent0` to `agent5` of the test split of the preprocessed V2X-Sim detection
  data, each with `<scene>_<frame>/0.npy` (scenes 8, 96, 97, frames 0–99), from the path given by `--data`. The
  authors' installation notes draw the folders as `agent_0`; the code reads `agent0` to `agent5`.
- **Checkpoint.** `coperception/ckpt/meanfusion/epoch_49.pth` (ignored by git). Check it with
  `sha256sum coperception/ckpt/meanfusion/epoch_49.pth` (where `sha256sum` is not available, as on older macOS, use
  `shasum -a 256`); expected `d2b1b70079655f81c3e5f5ea7c8c166963a56ff294ea8d0a1326e38328928d59`.

## Frozen inputs

All randomness derives from fixed seeds in [`manifest.py`](../local_robosac/manifest.py): attackers, placements and
initial perturbations 20261120, sampled triples 20261114. Step 1 of the Full pipeline must produce files with these
SHA256, which [`tests/test_manifest.py`](../tests/test_manifest.py) also checks:

| File | SHA256 |
| --- | --- |
| `manifest/attackers.csv` | `1544cb882b2d36478134157a61c425de4f413499ca00fdad80c746e40c40cca3` |
| `manifest/sequence.csv` | `76d60c00ec80bddb52562867d37472656dafa4d924f10d243cd99a50dc1985db` |

## Blocking checks

The reproducibility checks of the paper (App. B) run inside the inference and stop it when they fail:

| Check | Stage | Condition |
| --- | --- | --- |
| scene-8 regression | `inference shared` | the authors' AP (`cal_local_mAP`, `eval_map`) of ego-only and Clean-all on the 100 frames of scene 8 is 64.09 / 61.99 and 81.80 / 79.60 (AP@0.5 / AP@0.7), within 1e-4 on the AP fractions |
| PGD identity | `inference cases` | with a full loss mask, the PGD loop reproduces the authors' loop (tolerance 1e-6) |
| clean reproduction | `inference cases` | the job reproduces the saved ego-only, Clean-all, first-triple and attacker-alone predictions (tolerance 1e-5) |
| attack independence | `inference cases` | after the attack, the four triples without the attacker give their saved clean predictions |

`manifest cases` refuses a clean run that has not passed the regression check. The checks of `inference cases` run on
its first valid case before any attacked frame; `--gates_only` runs only them.

## Outputs

- `manifest` and `inference` never overwrite existing outputs; `inference --resume_from <run>` carries the verified
  frames of a previous run over (only for a run made with the same code: the code identity is compared).
- `analysis` refuses an `--out` that already contains `report.json`, `sweep` refuses an existing `--out`, and
  `exclusion` overwrites: use a new `RUNS` for every run.
- Before reading any prediction, the analyses check that the clean run, the attack runs, the manifest, the sequence of
  triples and the checkpoint belong together (SHA256), and record them in `report.json`.
- The defaults of `qualitative` (scene 8, frame 89, placement A, q = 16 m, G = 1, all ten triples, α = 0.05) give the
  committed example (paper Fig. 6). The frame was chosen on the command line; the repository does not record a
  selection criterion.

## Timings

| Step | Resources | Time |
| --- | --- | --- |
| tests | CPU | about 1 min (60 s with Python 3.11, 76 s with Python 3.9, on a laptop) |
| figures and tables from the committed CSV files | CPU | under a minute |
| 1, 3: `manifest` | CPU | seconds |
| 2: `inference shared` | 1 GPU | not timed with the current code |
| 4: `inference cases` | 1 GPU per half | not timed with the current code; an earlier version of the inference, which also computed attack variants not used in the study, took about 5 h per half on one GPU |
| 5: `analysis`, `sweep`, `exclusion` | CPU, 4 workers | analysis about 2 min, sweep about 41 min, exclusion about 13 min |
| 6: `figures`, `error_locations`, `qualitative` | CPU | minutes |

The two halves of step 4 are independent and can run at the same time on two GPUs.

## What has been verified

- The committed results come from predictions computed before the code was reorganised and converted once to the
  current layout; re-running the analyses on the converted predictions gives identical values
  ([provenance](../results/README.md#provenance)).
- The reorganised inference, re-run on two frames of scene 8 in the environment of the experiments, gives predictions
  identical to the original ones.
- A full regeneration of the predictions from scratch has not been run, so a byte-for-byte match of the results is not
  claimed. To compare a full run with the committed files (the `report.json` files differ by construction):

  ```bash
  for f in analysis/ap_cells.csv analysis/contrasts.csv sweep/ap_long.csv exclusion/global_exclusion.csv exclusion/local_exclusion.csv exclusion/global_exclusion_budget.csv exclusion/local_exclusion_budget.csv figures/table_n10.csv figures/table_exclusion.csv figures/error_locations.csv; do cmp "results/$f" "$RUNS/results/$f"; done
  ```

## Notation

Symbols of the paper and their names in the code and in the result files. The code uses the paper's names; the result
files keep the identifiers under which the committed results were written, and new runs write the same identifiers, so
old and new results are interchangeable. Former code names are still accepted on the command line (`--deltas`,
`--delta`).

| Paper | Code | Stored in the result files |
| --- | --- | --- |
| consensus margin α (0.05) | `alpha` (`consensus.decide`, `consensus.local_robosac`), `MARGIN`; `--alphas` (`sweep`, alias `--deltas`), `--alpha` (`qualitative`, alias `--delta`); ids via `consensus.local_method_id` | method ids `local_G<G>_d<α>` (e.g. `local_G16_d0.05`); column `delta` of `exclusion/local_exclusion.csv`; key `deltas` of the JSON files; label `(alpha=0.05)` in `figures/table_exclusion.csv`; figure `margin_sensitivity` (Fig. 4c) |
| perturbation δ (Eq. 2) | `pert` in `attack.py` | |
| perturbation bound Δ = 0.5 | `attack.PERTURBATION_BOUND` | `eps` (the authors' name: NPZ files, inference configuration, detector argument) |
| PGD step size 0.1; 15 steps | `attack.STEP_SIZE`, `attack.STEPS` | `alpha`, `adv_iter` (the authors' names; `alpha` here is not the consensus margin) |
| Global threshold ε = 0.3 | `consensus.THRESHOLD` | |
| teammates j, k; ego index 0 (M<sub>0</sub>, Ŷ<sub>0</sub>) | `PEERS` (agents 0, 2, 3, 4, 5; agent 0 is the roadside unit); the ego is `EGO` = agent 1 of V2X-Sim | |
| triple t; sampled triples T; budget N | `SUBSETS` (the 10 triples, lexicographic order); `available`; `N`, `--budgets` | |
| exclusion hypothesis k; T<sub>k</sub> | teammate `k`; `consensus.triples_without(k)` | |
| consensus score C<sub>r</sub>(k), Eq. 3 | `consensus.consensus_scores`; J is `consensus.pair_agreement`, the mean of the authors' Jaccard in both directions (J<sub>sym</sub> in Fig. 9) | |
| k<sup>*</sup><sub>r</sub>, margin m<sub>r</sub> (Eq. 4) | `kstar`, `margin` (`region_kstar`, `region_margin`) | `excluded_attacker` etc. in `local_exclusion.csv` |
| eligible triples E<sub>r</sub>; medoid t<sup>*</sup><sub>r</sub> (Eq. 5) | `eligible`; `source` (`region_source`), `consensus.medoid` | |
| regions G | `num_regions`, `G` | |
| target side q; target Q<sub>q</sub> | `size_m`; the target square (`geometry.in_square`, `geometry.loss_locations`) | |
| Protocols A and B | `placement` A and B | |
| Attacked-all | `fault_all` | `fault_all` (NPZ, CSV); `Fault-all` in `analysis/contrasts.csv` |
| healthy (benign) triple | `healthy` (`accepted_healthy`, `source_healthy`) | |

"Localized attack" in the figures is the PGD attack with a spatially localized loss; the perturbation itself is not
spatially constrained.

## The authors' original instructions

[`coperception/environment.yml`](../coperception/environment.yml) and
[`docs/ROBOSAC_Installation.md`](ROBOSAC_Installation.md) are the authors' original Python 3.7 instructions, kept for
reference and not used for these experiments; their dataset and checkpoint links are the ones in the README.
