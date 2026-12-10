# pykinectome

A Python pipeline for computing and analysing **kinectomes** — whole-body inter-segmental coordination matrices built from optical motion capture data during walking.

A kinectome is the matrix of pairwise correlations between the kinematic signals (position, velocity or acceleration) of all tracked body segments within one gait-cycle window. The pipeline computes one kinectome per window and participant and compares a clinical group with age-matched controls: average and variability kinectomes, dominant coordination patterns, community structure (modularity), segment centrality and topological data analysis.

It was developed for the Keep Control dataset (BIDS-formatted optical motion capture at 200 Hz; people with Parkinson's disease and healthy controls), but every dataset-specific choice is a setting in `config.py`.

---

## Method references

- **Kinectome:** Troisi Lopez et al. (2022). *The kinectome: A comprehensive kinematic map of human motion in health and disease.* Annals of the New York Academy of Sciences.
- **Gait event detection:** Bonci et al. (2022). *An algorithm for accurate marker-based gait event detection in healthy and pathological populations during complex motor tasks.* Frontiers in Bioengineering and Biotechnology.
- **Reference communities:** Kluge et al. (2021); Warmerdam et al. (2021); Meyns et al. (2013).

---

## Installation

Python ≥ 3.10. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/neurogeriatricskiel/pykinectome.git
cd pykinectome
uv sync
```

Main packages: `numpy`, `scipy`, `pandas`, `networkx`, `statsmodels`, `scikit-learn`, `kineticstoolkit`, `giotto-tda`, `matplotlib`, `seaborn`.

---

## Quick start

1. **Edit `config.py`.** It is the only file you need to touch: paths, recording settings, groups, markers, which steps to run and all analysis settings. Every setting is explained in the file.
   *Tip:* put your local paths into a file `config_local.py` next to `config.py` (git-ignored). Every name defined there overrides `config.py`, e.g.
   ```python
   # config_local.py
   from pathlib import Path
   RAW_DATA_PATH = Path("D:/study/rawdata")
   DEMOGRAPHICS_PATH = Path("D:/study/demographics.xlsx")
   ```
2. **Switch on the steps** you want (`RUN_KINECTOMES = True`, ... in section 2 of `config.py`).
3. **Run:**
   ```bash
   uv run python main.py
   ```

`main.py` checks the settings before any computation (marker lists, tasks, single kinematics/run/tracking system for the analyses, ...) and stops with an explanation if something does not fit.

### Runtime

With the default settings a full analysis takes hours, not minutes. As a reference, Steps 2–6 for one task (directional kinectomes, ~40 participants, ~40 gait cycles each) took about 2 hours on a laptop with `N_JOBS = 4`; full kinectomes (66 × 66) and several tasks take correspondingly longer. The main costs are:

- **Step 4:** Louvain is run `LOUVAIN_ITERATIONS` times on every gait-cycle kinectome, for every resolution in `MODULARITY_RESOLUTION_LIST`, followed by `MODULARITY_N_PERMUTATIONS` marker-label permutations of the group allegiance matrices.
- **Step 6:** persistent homology of every gait cycle, and `TDA_N_PERMUTATIONS` / `TDA_FP_N_PERMUTATIONS` refits of the classifiers.
- **Steps 2 and 3:** `N_PERMUTATIONS`, `N_SUBSAMPLES` and the number of candidate patterns (`PATTERN_MAX_LENGTH`).

Tips:

- Set `N_JOBS` to the number of physical CPU cores (default 1). Results do not depend on `N_JOBS`.
- For a first test of your data and settings, use reduced values, then switch back to the defaults for the final results:

  | Setting | Default | Quick test |
  |---------|---------|------------|
  | `LOUVAIN_ITERATIONS` | 100 | 10 |
  | `MODULARITY_RESOLUTION_LIST` | `[1.0, 1.5, 2.0]` | `[1.0]` |
  | `MODULARITY_N_PERMUTATIONS` | 5000 | 500 |
  | `N_PERMUTATIONS` | 10000 | 500 |
  | `N_SUBSAMPLES` | 5000 | 100 |
  | `TASK_COMPARE_N_PERMUTATIONS` | 10000 | 500 |
  | `TDA_N_PERMUTATIONS` | 1000 | 100 |
  | `TDA_FP_N_PERMUTATIONS` | 1000 | 100 |
  | `PATTERN_MAX_LENGTH` | 8 | 4 |

  The quick-test values are fine for checking that everything runs, but p-values from few permutations are coarse (the smallest possible p is 1/(n+1)), so do not report them.
- Run one step at a time (switch off the others in section 2 of `config.py`). Long computations are cached in the results folder, so a later run with unchanged settings reuses them.
- On a laptop, disable sleep while it runs; a suspended computer pauses the analysis.

---

## Pipeline steps

Step 1 computes the kinectomes; every other step only reads them, so Step 1 runs once per kinectome type (`FULL = True/False`).

| Step | Setting | What it does | Output |
|------|---------|--------------|--------|
| 1 | `RUN_KINECTOMES` | Loads, preprocesses and splits every recording into gait-cycle windows; one kinectome per window | `KINECTOME_SAVE_PATH/sub-<id>/*.npy` |
| 1b | `RUN_EXAMPLE_KINECTOME` | Graph and heatmap of one participant's kinectome | `kinectomes/`, `kinectome_graphs/` |
| – | `RUN_DEMOGRAPHICS` | Demographics of the matched groups per task, with group tests | `demographics/` |
| 2 | `RUN_KINECTOME_CHARACTERISTICS` | Group average and std kinectomes; similarity of the two groups (Spearman's rho, marker-label permutation test); stability across sample sizes | `kinectome_characteristics/` |
| 3 | `RUN_PATTERNS` | Dominant coordination patterns (paths of strongest coupling) of the reference group; pattern strength compared between groups | `patterns/` |
| 3b | `RUN_PATTERN_TASK_COMPARISON` | Paired comparison of pattern strength between two tasks | `pattern_task_comparison/` |
| 4 | `RUN_MODULARITY` | Louvain communities, allegiance matrices, intra-community strength, comparison with literature communities | `modularity/`, `allegiance_matrices_with_communities/` |
| 5 | `RUN_CENTRALITY` | Weighted degree centrality per body segment; group and condition comparisons | `centrality/`, `community_plots/` |
| 6a | `RUN_TDA` | Persistent homology (Betti curves, persistence images and landscapes); group comparison and classification | `tda/` |
| 6b | `RUN_TDA_FINGERPRINT` | Topological fingerprints: group classification and individual identification | `tda/` |

Key tables: `kinectome_characteristics/group_kinectome_comparison.csv` (Step 2: rho and permutation p per task/direction), `patterns/summary_*.csv` (Step 3, one column set per correction method), `modularity/intra_community_strength_*.csv` (Step 4), `centrality/csv/` (Step 5), `tda/` (Step 6, including `fingerprint_summary.csv` with label-permutation p-values).

All analysis outputs go to `RESULT_ROOT/<full|directional>/` (plus `exclLike-<task>/` if `EXCLUDE_LIKE_TASK` is set). Long computations are cached in the results folder and reused while the settings, groups and kinectome files are unchanged.

Kinectome files are named

```
sub-<id>_task-<task>[_run-<run>]_tracksys-<sys>_<kinematics>_kinct<start>-<end>_<method>[_full].npy
```

with the window bounds in frames of the raw recording. Directional kinectomes have shape `(n_markers, n_markers, 3)` (AP, ML, V); full kinectomes `(3·n_markers, 3·n_markers)` with the AP, ML and V rows of each marker next to each other. Rows and columns follow `MARKER_LIST_AFFECT`.

---

## What Step 1 does

1. **Groups** (`src/data_utils/groups.py`): the clinical group and the control pool, from the demographics file (`GROUP_MODE = "auto"`) or from ID lists (`"manual"`).
2. **Loading** (`DATA_LOADER_CLASS`, default `BIDSDataLoader`).
3. **Gait events** (`src/data_utils/detect_gait_events.py`, Bonci et al. 2022) on the raw data: initial contacts are peaks of the heel position relative to the pelvis (PSIS) **along the current walking direction** (direction of the pelvis velocity), so participants may walk in any direction of the lab and turn. With `TRIM_MODE = "cone"`, only events between the walkway start and end lines are kept.
4. **Preprocessing** (`src/preprocessing/`): trimming to the walking window; merging of marker clusters (`MARKER_CLUSTERS`); gap filling up to `GAP_FILL_MAX_SAMPLES` (linear); 2nd-order Butterworth low-pass of the positions (`POSITION_FILTER_HZ`); differentiation to velocity/acceleration (acceleration low-pass filtered at `ACCELERATION_FILTER_HZ`). Rows are never dropped, so frame numbers stay aligned with the gait events.
5. **Gait-cycle windows**: from every right initial contact to the second following left initial contact (one full left and one full right stride). Windows that contain any missing sample are skipped (and counted), so every kinectome covers the whole body.
6. **Rotation**: each window is rotated about the vertical axis so that x = walking direction of that window (AP, pelvis displacement over the window), y = left (ML), z = up (V). The rotation is proper (never mirrored), so the signs of AP and ML are the same in every window and every participant — this matters for the AP–ML, AP–V and ML–V correlations in full kinectomes.
7. **Kinectome**: each window is resampled to `CYCLE_LENGTH` samples and the correlation matrix is computed (`CORRELATION`: Pearson, maximum cross-correlation or distance correlation).
8. **Affected side**: left/right pairs are reordered into (less-affected, more-affected) pairs. The more-affected side is the side with the higher UPDRS III item sum (upper limbs: items 3.3–3.6; pelvis and lower limbs: 3.3, 3.7, 3.8; ties: the non-dominant side). Without UPDRS scores (e.g. controls) it is `AFFECTED_SIDE_DEFAULT`. Reordering a participant whose more-affected side is the right one turns the body into its mirror image, so the ML axis is reversed as well: **ML always points towards the more-affected side of the pelvis/lower limbs.** This is one rule per participant; when the arms are more affected on the other side, the arm pairs are reordered by the arm side but ML still follows the lower-limb side. It changes the sign of the AP×ML and ML×V correlations of full kinectomes; directional kinectomes (ML×ML) are unaffected.

---

## Using your own data

### 1. Raw data and loader

The default loader expects BIDS-like files

```
RAW_DATA_PATH/sub-<id>/motion/sub-<id>_task-<task>[_run-<run>]_tracksys-<sys>_motion.tsv
```

For any other structure, subclass `DataLoader` (`src/data_utils/data_loader_interface.py`), implement `load_raw_data(sub_id, task_name, tracksys, run)` and select it in `config.py`:

```python
from src.data_utils.my_loader import MyDataLoader
DATA_LOADER_CLASS = MyDataLoader
```

`load_raw_data` returns a DataFrame with one row per sample (at `FS`), columns `<marker>_POS_<x|y|z>` (unit `POSITION_UNITS`, z vertical) and NaN for missing samples — or `None` if the recording does not exist.

### 2. Markers (`config.py`, section 5)

- `MARKER_LIST`: the markers of the kinectome. Bilateral markers are named `l_<name>` / `r_<name>` and listed next to each other; all others are midline markers.
- `MARKER_LIST_AFFECT`: a readable name for each kinectome row in the saved order (pairs become `<name>_las`, `<name>_mas`). All analysis settings (`EXCLUDE_MARKERS_BY_TASK`, `CONSENSUS_COMMUNITIES`, `PERMUTATION_BODY_PARTS`) use these names.
- `MARKER_CLUSTERS`: clusters averaged into one point (e.g. four thigh markers); `{}` if your data has one marker per segment.
- `PELVIS_MARKERS`, `PSIS_MARKERS`, `HEEL_MARKERS`: used for the walking direction and the gait events.
- `UPPER_LIMB_MARKERS`: bilateral markers whose side follows the upper-limb UPDRS scores.

### 3. Walking window

- `TRIM_MODE = "cone"`: requires the walkway cone markers `start_1`, `start_2`, `end_1`, `end_2`.
- `TRIM_MODE = "none"`: the whole recording.

Other strategies (force plates, trigger channel) can be added in `src/preprocessing/trim_data.py`.

### 4. Demographics file and groups

One row per participant (and per medication condition for the clinical group):

| Column | Required | Description |
|--------|----------|-------------|
| `id` | yes | Participant number; the participant ID is `SUBJECT_ID_PREFIX` + 3 digits (`8` → `pp008`) |
| `age` | yes | Years; used for the 1:1 age matching |
| `DIAGNOSIS` column(s) | auto mode | 1 = clinical group (e.g. `diagnosis_parkinson`) |
| `CONTROL_COLUMNS` column(s) | auto mode | 1 = control pool (e.g. `diagnosis_old`, `diagnosis_young`) |
| `MEDICATION_COLUMN` | if set | `on`/`off` per row of the clinical group |
| UPDRS III items (`updrs_3_3_rigidity_rue`, …) | no | More-affected side (see Step 1) |
| `handedness` | no | 0 = right, 1 = left (ties of the affected side) |
| `sex`, `height`, `weight`, `bmi`, `updrs_3_total` | no | Demographics table (each used if present) |

An example file with made-up values is in [`examples/demographics_example.csv`](examples/demographics_example.csv). Other columns (e.g. `disease_duration`, `hoehn_yahr`, `ledd`, further diagnosis columns) are allowed and ignored unless named in `config.py`.

With `GROUP_MODE = "manual"`, list the IDs in `TREATMENT_IDS` (clinical group) and `CONTROL_IDS` (control pool); the demographics file is still needed for age and affected side.

In every analysis, the clinical participants with kinectomes are compared with a 1:1 age-matched control group (greedy nearest age, without replacement) drawn from the control pool — separately per task, or once for all tasks with `MATCH_SUBJECTS_ACROSS_TASKS = True`.

`RUN`, `KINEMATICS` and `TRACKING_SYSTEMS` are lists: Step 1 can compute several at once, but each analysis run needs exactly one of each.

---

## Methodological notes

Choices and limitations worth knowing when interpreting or reporting results:

- **Back-and-forth walking.** Recordings may contain turns; gait-cycle windows during turns are kept. The walking direction of a window is the pelvis displacement over the window.
- **Missing data.** Gaps longer than `GAP_FILL_MAX_SAMPLES` stay missing, and every window touching them is skipped — also for markers that are later excluded from an analysis (`EXCLUDE_MARKERS_BY_TASK`), because kinectomes are saved whole-body. Steps 2–4 average participant kinectomes with `nanmean`; centrality skips windows whose kinectome contains NaN.
- **Graph weights** are `r + GRAPH_WEIGHT_OFFSET` (≥ 0). "Strongest" edges are the most positive correlations; `min_weight` patterns follow the most negative correlations (anti-phase coupling), not the weakest |r|.
- **Permutation tests.** The pipeline uses two kinds:
  - *Marker-label permutations* (Step 2: group kinectomes; Step 4: group allegiance matrices). Both use `permutation.permute`. The statistic is Spearman's rho between the upper triangles of the Parkinson and Control matrix. For the null distribution, the markers of one matrix are randomly reassigned within each body part of `PERMUTATION_BODY_PARTS` (uniformly, seeded with `PERMUTATION_SEED`). **Whole markers are shuffled:** in full kinectomes the AP, ML and V rows of a marker move together and keep their direction, so e.g. `head_AP` can only take the place of another marker's AP row, never of an ML or V row. The null therefore keeps the body-part and direction structure, and the test asks whether the marker identities match beyond that structure. A small p means the two group matrices are *more similar* than expected from this structure; it is not a test of group differences. p is two-tailed (|rho|) and at least 1/(n + 1) for n permutations (`N_PERMUTATIONS`, `MODULARITY_N_PERMUTATIONS`).
  - *Participant-label permutations* (Step 3b: sign flips of each participant's paired task difference; Step 6: shuffled group labels). Whole participants are permuted, so marker and direction structure stays intact.
- **Step 3 – reference patterns are selected and tested in the same data.** The reference group's modal pattern is chosen from that group and then compared between groups. For `max_weight` this favours higher pattern strength in the reference group. A held-out selection (e.g. split-half) would avoid this.
- **Step 3 – ties.** If several patterns are equally common in the reference group, the first in a fixed order (sorted edge list) is used; the number of tied patterns is reported in the output (`pattern_n_tied`).
- **Test selection by pre-tests.** Group comparisons choose between parametric and non-parametric tests with a Shapiro–Wilk test (normality) and, for t-tests and the demographics table, Levene's test (Student vs. Welch). Pre-testing changes the error rates of the final test; report the test used for each result (it is in every output table).
- **Effect sizes:** Cohen's d with 0.2/0.5/0.8, rank-biserial r with 0.1/0.3/0.5 for small/medium/large.
- **Outliers:** with `REMOVE_OUTLIERS`, values outside `[Q1 − k·IQR, Q3 + k·IQR]` are removed per variable and group before each test.
- **Multiple comparisons** (families):
  - Step 3: per pattern length and direction (all start nodes), every method in `PATTERN_CORRECTION_METHODS`;
  - Step 3b: all lengths, directions and start nodes, first method of `PATTERN_CORRECTION_METHODS`;
  - Step 4: intra-community strength — all tasks × directions × communities of one resolution; threshold analysis — all communities of one threshold, task and direction (`MODULARITY_CORRECTION_METHOD`);
  - Step 5: the segments of one literature community (`CENTRALITY_CORRECTION_METHODS`);
  - Step 6: FDR across the features of one comparison; constant features are not tested.
- **TDA:** distance = 1 − |r|, so the sign of the correlations is ignored. Features that never die get the death value `TDA_INFINITY_SENTINEL`; H0 summaries (total/mean persistence, entropy) depend on this value. For the classifiers, the persistence-image grid is fitted on the training participants of each cross-validation split; for the label-free analyses (pixel-wise tests, landscapes, identification) on all participants. "Normalised" fingerprints divide each kinectome by its largest off-diagonal |r|.
- **Step 4 – own communities:** communities detected per group are matched between groups by Jaccard similarity; pairs in which either community is a single segment, and communities whose values are identical in both groups, are reported as "not tested" and are not part of the correction family.
- **Randomness:** all random steps (permutations, subsampling, Louvain, cross-validation) are seeded in `config.py`; results do not depend on `N_JOBS`.

---

## Project structure

```
pykinectome/
├── main.py                          # entry point: runs the steps switched on in config.py
├── config.py                        # all settings
├── README.md
├── LICENSE                          # GNU AGPL-3.0
├── pyproject.toml, uv.lock
└── src/
    ├── kinectome.py                 # Step 1: kinectome computation
    ├── kinectome_characteristics.py # Step 2
    ├── patterns.py                  # Step 3 and 3b
    ├── modularity.py                # Step 4
    ├── centrality.py                # Step 5
    ├── tda_kinectome.py             # Step 6a and 6b
    ├── data_utils/
    │   ├── data_loader_interface.py # abstract base class for data loading
    │   ├── bids_data_loader.py      # BIDS loader (default)
    │   ├── data_loader.py           # gait events, kinectome files, marker exclusion
    │   ├── detect_gait_events.py    # Bonci et al. (2022) initial contacts
    │   ├── groups.py                # groups and age matching
    │   ├── select_subjects.py       # subject selection helpers
    │   ├── demographics_statistics.py
    │   ├── permutation.py           # permutation and subsampling tests
    │   ├── statistics.py            # group and condition tests
    │   └── plotting.py              # figures
    ├── graph_utils/
    │   └── graphs.py                # graphs from kinectomes
    └── preprocessing/
        ├── preprocessing.py         # preprocessing chain
        ├── trim_data.py             # walking window, marker clusters
        ├── interpolate.py           # gap filling and filtering
        ├── differentiation.py       # velocity, acceleration
        └── align.py                 # rotation into the walking direction
```

---

## Citation

If you use pykinectome, please cite the accompanying paper (reference to be added on publication).

## License

Copyright (C) 2026 Karolina Saegner

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

In short: you may use, study, modify and share the code, also for research and teaching. If you distribute a modified version, or make one available to others over a network, you must release its complete source code under the same license. The dependency giotto-tda (used in Step 6) is licensed under the AGPL-3.0 as well.

## Contact

Karolina Saegner — Neurogeriatrics, UKSH / Kiel University

Questions and bug reports: please open an issue on GitHub.
