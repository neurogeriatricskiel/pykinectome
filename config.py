"""
config.py — Settings of the pykinectome pipeline.
==================================================

This is the only file you need to edit. Set the paths and the study design,
choose which steps to run, then start the pipeline with

    python main.py

Sections
--------
 1. Paths
 2. Pipeline steps (what to run)
 3. Data and recording
 4. Groups
 5. Markers
 6. Step 1  — Kinectome computation
 7. Step 1b — Example kinectome plot
 8. Statistics (shared by all analyses)
 9. Graphs (shared by patterns, modularity and centrality)
10. Step 2  — Kinectome characteristics (average and std kinectomes)
11. Step 3  — Coordination patterns
12. Step 4  — Modularity
13. Step 5  — Centrality
14. Step 6  — Topological data analysis (TDA)
15. Derived settings (do not edit)
"""

from pathlib import Path


# =============================================================================
# 1. PATHS
# =============================================================================

# Raw motion data in BIDS format: RAW_DATA_PATH/sub-<id>/motion/<file>.tsv
RAW_DATA_PATH = Path("C:\\Users\\Karolina\\Desktop\\dual\\data")

# Dataset root. Step 1 also writes a copy of every kinectome to
# BASE_PATH/derived_data/sub-<id>/kinectomes/.
BASE_PATH = Path("C:\\Users\\Karolina\\Desktop\\dual")

# Demographics spreadsheet (.xlsx or .csv). Required columns: id (number,
# e.g. 8 for pp008), age, med_state (for the clinical group), and one binary
# column per diagnosis (1 = has the condition), see DIAGNOSIS. Optional:
# UPDRS III item scores (more-/less-affected side), handedness, sex, height,
# weight. Needed in both group modes (age matching, affected side).
DEMOGRAPHICS_PATH = BASE_PATH / "demographics_scores_internal_use_only.xlsx"

# Kinectome folder: Step 1 saves every kinectome here (one sub-<id>/ folder
# per participant), and every analysis step reads them from here.
KINECTOME_SAVE_PATH = Path("C:\\Users\\Karolina\\Desktop\\pykinectome\\kinectomes")

# Results root. A full/ or directional/ level is added automatically (see
# section 15), so the two kinectome types never mix:
#   results/<full|directional>/
#   ├── kinectomes/, kinectome_graphs/          Step 1b
#   ├── demographics/
#   ├── kinectome_characteristics/              Step 2
#   ├── patterns/, pattern_task_comparison/     Step 3, 3b
#   ├── modularity/,
#   │   allegiance_matrices_with_communities/   Step 4
#   ├── centrality/, community_plots/           Step 5
#   └── tda/                                    Step 6
_RESULT_ROOT = Path("results")


# =============================================================================
# 2. PIPELINE STEPS — what to run
# =============================================================================
# Step 1 computes the kinectomes and only needs to run once per kinectome type
# (FULL True/False). Every other step reads the saved kinectomes and can run on
# its own. Analysis results that take long to compute are saved and reused as
# long as the relevant settings are unchanged.

RUN_KINECTOMES = False                  # Step 1:  compute and save kinectomes
RUN_EXAMPLE_KINECTOME = False            # Step 1b: plot one example kinectome (section 7)
RUN_DEMOGRAPHICS = False                 # group demographics table per task
RUN_KINECTOME_CHARACTERISTICS = False    # Step 2:  average/std kinectomes, permutation test, sample size
RUN_PATTERNS = True                     # Step 3:  coordination patterns, group comparison
RUN_PATTERN_TASK_COMPARISON = False     # Step 3b: patterns, TASK_COMPARE_A vs TASK_COMPARE_B (paired)
RUN_MODULARITY = True                   # Step 4:  communities, allegiance, intra-community strength
RUN_CENTRALITY = True                   # Step 5:  weighted degree centrality
RUN_TDA = True                          # Step 6a: persistent homology, group comparison
RUN_TDA_FINGERPRINT = True              # Step 6b: topological fingerprinting


# =============================================================================
# 3. DATA AND RECORDING
# =============================================================================

# Sampling rate of the motion capture system (Hz)
FS = 200

# Tracking system(s), as in the file names (tracksys-<name>)
TRACKING_SYSTEMS = ["omc"]

# Tasks to analyse, as in the file names (task-<name>). EVERY step uses only
# these tasks; comment a task out to leave it out of all analyses.
TASK_NAMES = [
    "walkPreferred",
    "walkStroop",
    "walkFast",
    "walkSlow",
]

# Medication condition(s) of the clinical group: ["on"], ["off"] or ["on", "off"]
RUN = ["on"]

# Kinematic signal for the kinectomes: "pos", "vel" or "acc"
KINEMATICS = ["acc"]


# =============================================================================
# 4. GROUPS
# =============================================================================
# GROUP_MODE:
#   "auto"   — groups from the demographics file: the clinical group is
#              every participant with a 1 in the DIAGNOSIS column(s) (for
#              diagnosis_parkinson: with med_state "on"); the controls are
#              the participants with a 1 in diagnosis_old or diagnosis_young.
#   "manual" — you list the participant IDs yourself (TREATMENT_IDS,
#              CONTROL_IDS). The demographics file is still needed for the
#              age matching and the affected side.
# In both modes, every analysis compares 1:1 age-matched groups of the
# participants who have kinectomes (src/data_utils/groups.py).
GROUP_MODE = "auto"

# Diagnosis column(s) in the demographics file that define the clinical group.
# The group is named after the column: "diagnosis_parkinson" -> "Parkinson".
DIAGNOSIS = ["diagnosis_parkinson"]

# Clinical participants measured in the medication-ON condition whose file
# names have no run-on token.
PD_ON = ["pp065", "pp032"]

# GROUP_MODE = "manual": participant IDs as in the folder names (e.g. "pp001").
# TREATMENT_IDS = ["pp001", "pp003", "pp007"]
# CONTROL_IDS   = ["pp002", "pp004", "pp008"]

# Same participants in every task?
# True  -> age-match once on the participants who have ALL tasks in TASK_NAMES
#          and use that roster for every task (needed for task comparisons).
# False -> age-match every task separately (more participants per task).
MATCH_SUBJECTS_ACROSS_TASKS = False


# =============================================================================
# 5. MARKERS
# =============================================================================

# Markers in the kinectome, as in the preprocessed column names
# (<marker>_POS_x ...). Clusters (head, sternum, wrists, thighs, shanks) are
# merged into one point each during preprocessing. The side reordering in
# src/kinectome.py expects exactly these names.
MARKER_LIST = [
    'head', 'ster',
    'l_sho', 'r_sho',
    'l_elbl', 'r_elbl',
    'l_wrist', 'r_wrist',
    'l_hand', 'r_hand',
    'l_asis', 'l_psis', 'r_asis', 'r_psis',
    'l_th', 'r_th',
    'l_sk', 'r_sk',
    'l_ank', 'r_ank',
    'l_toe', 'r_toe',
]

# Names of the kinectome rows/columns after reordering by side:
# _las = less-affected side, _mas = more-affected side. The order must match
# the saved kinectomes (set in src/kinectome.py, reorder_kinectome_by_affected_side).
MARKER_LIST_AFFECT = [
    'head', 'sternum',
    'shoulder_las', 'shoulder_mas',
    'elbow_las', 'elbow_mas',
    'wrist_las', 'wrist_mas',
    'hand_las', 'hand_mas',
    'asis_las', 'asis_mas',
    'psis_las', 'psis_mas',
    'thigh_las', 'thigh_mas',
    'shank_las', 'shank_mas',
    'ankle_las', 'ankle_mas',
    'toe_las', 'toe_mas',
]

# More-affected side when no UPDRS III scores are available (e.g. controls):
# "left" or "right". With UPDRS III scores, the side with the higher score
# is more affected.
AFFECTED_SIDE_DEFAULT = "left"

# Markers left out of the analyses, per task (names from MARKER_LIST_AFFECT).
# Kinectomes are always saved with all markers; the exclusion happens at
# analysis time, so changing this never requires Step 1 again.
EXCLUDE_MARKERS_BY_TASK = {
    "walkStroop":   ["elbow_las", "elbow_mas", "wrist_las", "wrist_mas",
                     "hand_las",  "hand_mas"],
    "walkReact":    ["elbow_las", "elbow_mas", "wrist_las", "wrist_mas",
                     "hand_las",  "hand_mas"],
    "walkReaction": ["elbow_las", "elbow_mas", "wrist_las", "wrist_mas",
                     "hand_las",  "hand_mas"],
}

# Same markers in every task? None = every task uses its own list above.
# A task name (e.g. "walkStroop") = EVERY task uses that task's list, so tasks
# can be compared on the same marker set (needed for task comparisons).
# Outputs then go to a separate exclLike-<task>/ folder.
EXCLUDE_LIKE_TASK = None


# =============================================================================
# 6. STEP 1 — KINECTOME COMPUTATION
# =============================================================================
# Preprocessing (fixed in src/preprocessing/): trimming to the walkway, gaps of
# up to 271 frames filled, 6 Hz low-pass filter, rotation to the walking
# direction, acceleration low-pass filtered at 4 Hz. Every window from a right
# initial contact to the second following left initial contact is resampled
# to 500 samples and gives one kinectome.

# Walking window: "cone" = between the walkway cone markers (start_1/2,
# end_1/2; Bonci et al. 2022); "none" = the whole recording.
TRIM_MODE = "cone"

# True  -> one full kinectome per window (all markers x AP/ML/V: 66 x 66).
# False -> three directional kinectomes per window (AP, ML, V: 22 x 22 each).
FULL = True

# "pears" = Pearson correlation; "cross" = maximum cross-correlation (also
# saves the time lags); "dcor" = distance correlation.
CORRELATION = "pears"


# =============================================================================
# 7. STEP 1b — EXAMPLE KINECTOME PLOT
# =============================================================================
# One participant's single-gait-cycle kinectome as a graph and a heatmap
# (full kinectomes only). Markers in EXCLUDE_MARKERS_BY_TASK are left out.
PLOT_SUB_ID = "pp139"        # participant ID
PLOT_TASK = "walkPreferred"  # one of TASK_NAMES
PLOT_CYCLE = 0               # gait-cycle index (0 = first); None = every cycle
PLOT_EDGE_THRESHOLD = 0.3    # graph only: hide edges with |r| below this; 0 = all


# =============================================================================
# 8. STATISTICS (shared by all analyses)
# =============================================================================
# Before every test that compares participant-level values, outliers are
# removed for each tested variable, within each group: values outside
# [Q1 - k*IQR, Q3 + k*IQR] (nothing is removed if the IQR is 0).
REMOVE_OUTLIERS = True
OUTLIER_IQR_K = 1.5


# =============================================================================
# 9. GRAPHS (patterns, modularity, centrality)
# =============================================================================
# Edge weight = correlation + GRAPH_WEIGHT_OFFSET, the same for every
# participant, gait cycle and task. Must be >= 1 so that all weights are >= 0
# (needed for Louvain and modularity); anti-phase segments (negative r) keep
# weak edges. Group comparisons of sums or means of edge weights are the same
# as on the raw correlations.
GRAPH_WEIGHT_OFFSET = 1.0


# =============================================================================
# 10. STEP 2 — KINECTOME CHARACTERISTICS
# =============================================================================
# Group kinectomes (average of the participants' average or std kinectomes)
# are compared with Spearman's rho; the null distribution comes from shuffling
# the marker labels of one group kinectome, within upper and lower body.
N_PERMUTATIONS = 10000

# Stability across sample sizes: for each fraction, N_SUBSAMPLES random subsets
# of each group (without replacement) give a distribution of rho.
SUBSAMPLE_FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_SUBSAMPLES = 5000


# =============================================================================
# 11. STEP 3 — COORDINATION PATTERNS
# =============================================================================

# How the path is built from the start node: at each step, the unvisited
# neighbour with the highest edge weight ("max_weight"), the 2nd / 3rd highest
# ("max_weight_2nd" / "max_weight_3rd") or the lowest ("min_weight").
# One type, or a list to run several (separate output files per type).
PATTERN_TYPE = ["max_weight"]

# Group whose most common (modal) pattern is the reference: "Control" or the
# clinical group name (e.g. "Parkinson").
PATTERN_REFERENCE_GROUP = "Control"

# Every task in TASK_NAMES is analysed separately (own reference patterns and
# output files).

# Kinectome the patterns are built on: "avg" or "std"
PATTERN_MATRIX_TYPE = "avg"

# Pattern lengths (number of body segments in the path)
PATTERN_MIN_LENGTH = 2
PATTERN_MAX_LENGTH = 8

# Multiple-comparison correction(s); family = all start nodes of one length
# and direction. Every method gets its own columns in the summary CSV, and the
# number of significant patterns per method is saved side by side
# (correction_comparison_<...>.csv). Options: "bonferroni", "holm", "sidak",
# "holm-sidak", "simes-hochberg", "hommel", "fdr_bh", "fdr_by", "fdr_tsbh",
# "fdr_tsbky".
PATTERN_CORRECTION_METHODS = ["bonferroni", "holm", "fdr_bh"]

# Agreement = share of the reference group whose own pattern equals the
# reference pattern. The longest length (from the shortest up) whose mean
# agreement stays >= this value is reported as the suggested maximum length.
PATTERN_AGREEMENT_THRESHOLD = 0.4

# Step 3b — paired task comparison (RUN_PATTERN_TASK_COMPARISON): pattern
# strength in TASK_COMPARE_A minus TASK_COMPARE_B, within participants, for the
# reference patterns of PATTERN_TASK_TEMPLATE (one of the two). All three must
# be in TASK_NAMES (checked at start-up). Needs
# MATCH_SUBJECTS_ACROSS_TASKS = True and the same markers in both tasks
# (EXCLUDE_LIKE_TASK).
TASK_COMPARE_A = "walkStroop"
TASK_COMPARE_B = "walkPreferred"
PATTERN_TASK_TEMPLATE = "walkPreferred"
TASK_COMPARE_N_PERMUTATIONS = 10000   # sign-flip permutations of the omnibus test
TASK_COMPARE_SEED = 42                # seed of the sign-flip permutations


# =============================================================================
# 12. STEP 4 — MODULARITY
# =============================================================================

# Literature communities of body segments during walking (Kluge et al. 2021,
# Warmerdam et al. 2021, Meyns et al. 2013); names from MARKER_LIST_AFFECT.
CONSENSUS_COMMUNITIES = [
    {'head', 'sternum', 'shoulder_las', 'shoulder_mas',
     'asis_las', 'asis_mas', 'psis_las', 'psis_mas'},
    {'elbow_las', 'wrist_las', 'hand_las',
     'thigh_mas', 'shank_mas', 'ankle_mas', 'toe_mas'},
    {'elbow_mas', 'wrist_mas', 'hand_mas',
     'thigh_las', 'shank_las', 'ankle_las', 'toe_las'},
]

# Community detection (only "louvain" is supported)
CLUSTERING_METHOD = "louvain"

# Louvain runs per gait cycle for the allegiance matrices (10 for testing,
# 100 for the final analysis)
LOUVAIN_ITERATIONS = 10

# Seed for Louvain. Every gait cycle gets its own random stream derived from
# this seed, the participant, task, cycle and direction: results are
# reproducible and don't depend on which other participants are analysed.
LOUVAIN_SEED = 42

# Resolution values; the resolution-dependent analyses run once per value
# (< 1 favours larger communities, > 1 smaller ones).
MODULARITY_RESOLUTION_LIST = [1.0, 1.5, 2.0]

# Two segments belong to the same community if their allegiance is >= this
COMMUNITY_THRESHOLD = 0.7

# Threshold analysis: share of intra-community edges with weight >= threshold.
# Weights are r + GRAPH_WEIGHT_OFFSET, so with the default offset 1.5 means r >= 0.5.
MODULARITY_THRESHOLD_LIST = [1.1, 1.3, 1.5, 1.7, 1.9]

# Multiple-comparison correction of the intra-community strength and
# threshold tests: a statsmodels method ("fdr_bh", "bonferroni", "holm", ...)
# or "none"
MODULARITY_CORRECTION_METHOD = "fdr_bh"

# Permutations for comparing the two group allegiance matrices
MODULARITY_N_PERMUTATIONS = 5000


# =============================================================================
# 13. STEP 5 — CENTRALITY
# =============================================================================
# Centrality of a segment = sum of its edge weights, averaged across its gait
# cycles.

# Count only edges to segments of the same literature community
CENTRALITY_WITHIN_COMMUNITY = False

# Tasks that form a repeated-measures factor (e.g. walking speeds), each with a
# short label (no "_"). Compared between groups per condition and across
# conditions within each group; plots show them in this order. Every other
# task in TASK_NAMES is compared between groups only. Entries whose task is not
# in TASK_NAMES are ignored, so this list can stay complete.
CENTRALITY_CONDITION_TASKS = {"walkPreferred": "pref", "walkFast": "fast", "walkSlow": "slow"}

# Multiple-comparison correction(s) within each community (statsmodels
# methods); the first one marks significance in the plots.
CENTRALITY_CORRECTION_METHODS = ["fdr_bh"]

# y-axis range of the condition plots (min, max); None = from the data
CENTRALITY_PLOT_YLIM = None


# =============================================================================
# 14. STEP 6 — TOPOLOGICAL DATA ANALYSIS (TDA)
# =============================================================================
# Persistent homology with giotto-tda. Edges are filtered by |r|: at threshold
# t only edges with |r| >= t are kept (distance d = 1 - |r|).

# --- Step 6a: persistent homology and group comparison (RUN_TDA) ---

# 'subject' = one averaged kinectome per participant (group comparison);
# 'cycle'   = every single-gait-cycle kinectome (adds the cross-cycle analysis).
TDA_LEVELS = ['subject']

# Homology dimensions (higher dimensions are much slower)
TDA_HOMOLOGY_DIMENSIONS = (0, 1, 2)

# Thresholds t at which the Betti numbers are read: start, stop (inclusive), step
TDA_THRESHOLD_START = 0.0
TDA_THRESHOLD_STOP = 1.0
TDA_THRESHOLD_STEP = 0.05

# Death value for features that never die (must be > 1)
TDA_INFINITY_SENTINEL = 1.5

TDA_PI_BINS = 20                  # persistence-image resolution (bins per axis)
TDA_N_PERMUTATIONS = 1000         # permutations for the classifier AUC and landscape tests
TDA_LANDSCAPE_LAYERS = 3          # persistence-landscape layers
TDA_LANDSCAPE_BINS = 100          # persistence-landscape sampling points
TDA_CV_FOLDS = 5                  # cross-validation folds of the classifier
TDA_CROSS_CYCLE_THRESHOLD = 0.5   # threshold t of the cross-cycle Betti counts ('cycle' level)
TDA_RANDOM_SEED = 0               # seed of cross-validation, permutations and classifiers

# --- Step 6b: topological fingerprinting (RUN_TDA_FINGERPRINT) ---

# Runs on every task in TASK_NAMES, each task separately.
TDA_FP_PI_BINS = 12                 # persistence-image resolution
TDA_FP_USE_SCALARS = True           # add scalar summaries (counts, persistence, entropy)
TDA_FP_NORMALIZE_MODES = [False, True]   # raw and magnitude-normalised kinectomes
TDA_FP_IDENTIFY = True              # also run the split-half identification
TDA_FP_LOGREG_C = 0.1               # regularisation of the leave-one-out logistic regression
TDA_FP_MIN_SUBJECTS = 4             # minimum participants per task (classification)
TDA_FP_MIN_CYCLES = 4               # minimum gait cycles per participant (identification)
TDA_FP_MIN_IDENTIFY_SUBJECTS = 3    # minimum participants (identification)


# =============================================================================
# 15. DERIVED SETTINGS (do not edit)
# =============================================================================

class _TaskExclusionMap(dict):
    """Task -> markers to exclude, honouring EXCLUDE_LIKE_TASK.

    ``get(task)`` returns the task's own list, or, if EXCLUDE_LIKE_TASK is set,
    the list of that task for every task. ``raw(task)`` always returns the
    task's own list.
    """
    like_task = None

    def raw(self, task):
        """The task's own exclusion list, ignoring EXCLUDE_LIKE_TASK."""
        return list(dict.get(self, task, []))

    def get(self, task, default=None):
        src = self.like_task if self.like_task else task
        return list(dict.get(self, src, [] if default is None else default))


EXCLUDE_MARKERS_BY_TASK = _TaskExclusionMap(EXCLUDE_MARKERS_BY_TASK)

if EXCLUDE_LIKE_TASK is not None and EXCLUDE_LIKE_TASK not in EXCLUDE_MARKERS_BY_TASK:
    raise ValueError(
        f"config.EXCLUDE_LIKE_TASK = '{EXCLUDE_LIKE_TASK}' is not a key in "
        f"EXCLUDE_MARKERS_BY_TASK (choices: {sorted(EXCLUDE_MARKERS_BY_TASK)}). "
        f"Set it to a task with an exclusion list, or to None."
    )
EXCLUDE_MARKERS_BY_TASK.like_task = EXCLUDE_LIKE_TASK
if EXCLUDE_LIKE_TASK:
    print(f"[config] Same markers in every task: all tasks exclude "
          f"{EXCLUDE_MARKERS_BY_TASK.raw(EXCLUDE_LIKE_TASK)} "
          f"(as '{EXCLUDE_LIKE_TASK}'); outputs -> exclLike-{EXCLUDE_LIKE_TASK}/")

# Results folder: full/ or directional/, plus exclLike-<task>/ when all tasks
# use the same marker set
RESULT_BASE_PATH = _RESULT_ROOT / ("full" if FULL else "directional")
if EXCLUDE_LIKE_TASK:
    RESULT_BASE_PATH = RESULT_BASE_PATH / f"exclLike-{EXCLUDE_LIKE_TASK}"