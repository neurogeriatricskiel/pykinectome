"""
main.py — Run the pykinectome pipeline.
========================================

All settings, including which steps run, are in ``config.py``:

    uv run python main.py

Steps
-----
1   Kinectomes: one correlation matrix per gait-cycle window and participant
1b  Example kinectome: graph and heatmap of one participant's kinectome
    Demographics: group characteristics per task
2   Kinectome characteristics: average and std kinectomes, permutation test,
    stability across sample sizes
3   Coordination patterns: reference patterns and group comparison
3b  Paired task comparison of the patterns
4   Modularity: communities, allegiance, intra-community strength
5   Centrality: weighted degree centrality per body segment
6a  TDA: persistent homology and group comparison
6b  TDA fingerprinting: group classification and individual identification

Step 1 only needs to run once per kinectome type; all other steps read the
saved kinectomes and can run in any combination.
"""

import sys
from pathlib import Path

# Console output contains non-ASCII characters (arrows, dashes); make sure
# printing them never fails on Windows consoles or redirected output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from config import (
    CLUSTERING_METHOD,
    COMMUNITY_THRESHOLD,
    CONSENSUS_COMMUNITIES,
    CORRELATION,
    DIAGNOSIS,
    EXCLUDE_MARKERS_BY_TASK,
    FS,
    FULL,
    KINECTOME_SAVE_PATH,
    KINEMATICS,
    MARKER_LIST,
    MARKER_LIST_AFFECT,
    PATTERN_TASK_TEMPLATE,
    PD_ON,
    PLOT_CYCLE,
    PLOT_EDGE_THRESHOLD,
    PLOT_SUB_ID,
    PLOT_TASK,
    RAW_DATA_PATH,
    RESULT_BASE_PATH,
    RUN,
    RUN_CENTRALITY,
    RUN_DEMOGRAPHICS,
    RUN_EXAMPLE_KINECTOME,
    RUN_KINECTOME_CHARACTERISTICS,
    RUN_KINECTOMES,
    RUN_MODULARITY,
    RUN_PATTERN_TASK_COMPARISON,
    RUN_PATTERNS,
    RUN_TDA,
    RUN_TDA_FINGERPRINT,
    TASK_COMPARE_A,
    TASK_COMPARE_B,
    TASK_COMPARE_N_PERMUTATIONS,
    TASK_COMPARE_SEED,
    TASK_NAMES,
    TRACKING_SYSTEMS,
)
from src import (
    centrality,
    kinectome,
    kinectome_characteristics,
    modularity,
    patterns,
    tda_kinectome,
)
from src.data_utils import plotting
from src.data_utils.demographics_statistics import compare_group_demographics
from src.data_utils.groups import CONTROL_GROUP, clinical_group_name


def _header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def check_settings():
    """Stop before any computation if the settings in config.py do not fit
    together. Collects every problem and raises one ValueError listing them."""
    problems = []
    analyses = (RUN_EXAMPLE_KINECTOME or RUN_DEMOGRAPHICS or RUN_KINECTOME_CHARACTERISTICS
                or RUN_PATTERNS or RUN_PATTERN_TASK_COMPARISON or RUN_MODULARITY
                or RUN_CENTRALITY or RUN_TDA or RUN_TDA_FINGERPRINT)

    # ── Paths ────────────────────────────────────────────────────────────────
    if not Path(config.DEMOGRAPHICS_PATH).exists():
        problems.append(f"DEMOGRAPHICS_PATH does not exist: {config.DEMOGRAPHICS_PATH}")
    if RUN_KINECTOMES and not Path(RAW_DATA_PATH).exists():
        problems.append(f"RAW_DATA_PATH does not exist: {RAW_DATA_PATH}")
    if analyses and not RUN_KINECTOMES and not Path(KINECTOME_SAVE_PATH).exists():
        problems.append(f"KINECTOME_SAVE_PATH does not exist: {KINECTOME_SAVE_PATH} "
                        f"(run Step 1 first)")

    # ── Choices ──────────────────────────────────────────────────────────────
    choices = {
        "GROUP_MODE": (config.GROUP_MODE, ("auto", "manual")),
        "TRIM_MODE": (config.TRIM_MODE, ("cone", "none")),
        "CORRELATION": (CORRELATION, ("pears", "cross", "dcor")),
        "POSITION_UNITS": (config.POSITION_UNITS, ("mm", "m")),
        "AFFECTED_SIDE_DEFAULT": (config.AFFECTED_SIDE_DEFAULT, ("left", "right")),
        "CLUSTERING_METHOD": (CLUSTERING_METHOD, ("louvain",)),
    }
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            problems.append(f"{name} = {value!r}; choose one of {allowed}")
    for k in KINEMATICS:
        if k not in ("pos", "vel", "acc"):
            problems.append(f"KINEMATICS contains {k!r}; choose from 'pos', 'vel', 'acc'")

    # ── One kinematic signal / run / tracking system per analysis ───────────
    if analyses:
        for name, value in (("RUN", RUN), ("KINEMATICS", KINEMATICS),
                            ("TRACKING_SYSTEMS", TRACKING_SYSTEMS)):
            if len(value) != 1:
                problems.append(f"{name} = {value}: the analysis steps need exactly one entry "
                                f"(Step 1 alone may use several)")

    # ── Tasks ────────────────────────────────────────────────────────────────
    for t in TASK_NAMES:
        if "_" in t or "-" in t:
            problems.append(f"Task name {t!r} contains '_' or '-' (not allowed in file names)")
    if RUN_EXAMPLE_KINECTOME and PLOT_TASK not in TASK_NAMES:
        problems.append(f"PLOT_TASK = '{PLOT_TASK}' (Step 1b) is not in TASK_NAMES")
    if RUN_PATTERN_TASK_COMPARISON:
        for name, task in (("TASK_COMPARE_A", TASK_COMPARE_A), ("TASK_COMPARE_B", TASK_COMPARE_B),
                           ("PATTERN_TASK_TEMPLATE", PATTERN_TASK_TEMPLATE)):
            if task not in TASK_NAMES:
                problems.append(f"{name} = '{task}' (Step 3b) is not in TASK_NAMES")
        if not config.MATCH_SUBJECTS_ACROSS_TASKS:
            problems.append("Step 3b needs MATCH_SUBJECTS_ACROSS_TASKS = True")
        if (sorted(EXCLUDE_MARKERS_BY_TASK.get(TASK_COMPARE_A))
                != sorted(EXCLUDE_MARKERS_BY_TASK.get(TASK_COMPARE_B))):
            problems.append(f"Step 3b needs the same markers in {TASK_COMPARE_A} and "
                            f"{TASK_COMPARE_B}: set EXCLUDE_LIKE_TASK")

    # ── Markers ──────────────────────────────────────────────────────────────
    if len(MARKER_LIST_AFFECT) != len(MARKER_LIST):
        problems.append(f"MARKER_LIST_AFFECT has {len(MARKER_LIST_AFFECT)} names but MARKER_LIST "
                        f"has {len(MARKER_LIST)} markers")
    if len(set(MARKER_LIST_AFFECT)) != len(MARKER_LIST_AFFECT):
        problems.append("MARKER_LIST_AFFECT contains duplicate names")
    for m in MARKER_LIST:
        if m[:2] in ("l_", "r_") and ("r_" if m[:2] == "l_" else "l_") + m[2:] not in MARKER_LIST:
            problems.append(f"MARKER_LIST: '{m}' has no partner on the other side")
    known = set(MARKER_LIST_AFFECT)
    named = {"EXCLUDE_MARKERS_BY_TASK": {m for t in EXCLUDE_MARKERS_BY_TASK
                                         for m in EXCLUDE_MARKERS_BY_TASK.raw(t)},
             "CONSENSUS_COMMUNITIES": set().union(*CONSENSUS_COMMUNITIES),
             "PERMUTATION_BODY_PARTS": set().union(*map(set, config.PERMUTATION_BODY_PARTS.values()))}
    for name, markers in named.items():
        unknown = sorted(markers - known)
        if unknown:
            problems.append(f"{name} uses names that are not in MARKER_LIST_AFFECT: {unknown}")

    # ── Analysis settings ────────────────────────────────────────────────────
    if config.GRAPH_WEIGHT_OFFSET < 1:
        problems.append("GRAPH_WEIGHT_OFFSET must be >= 1 (all edge weights >= 0)")
    if config.TDA_INFINITY_SENTINEL <= 1:
        problems.append("TDA_INFINITY_SENTINEL must be > 1")
    if RUN_PATTERNS or RUN_PATTERN_TASK_COMPARISON:
        valid = (CONTROL_GROUP, clinical_group_name(DIAGNOSIS))
        if config.PATTERN_REFERENCE_GROUP not in valid:
            problems.append(f"PATTERN_REFERENCE_GROUP = '{config.PATTERN_REFERENCE_GROUP}'; "
                            f"choose one of {valid}")

    if problems:
        raise ValueError("Please fix these settings in config.py:\n  - " + "\n  - ".join(problems))


def main() -> None:

    check_settings()
    print(f"Results folder: {RESULT_BASE_PATH.resolve()}")

    # ── Step 1: kinectomes ───────────────────────────────────────────────────
    if RUN_KINECTOMES:
        _header("Step 1 — Kinectomes")
        kinectome.calculate_all_kinectomes(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            RAW_DATA_PATH, FS, MARKER_LIST, FULL, CORRELATION,
        )

    # ── Step 1b: example kinectome ───────────────────────────────────────────
    if RUN_EXAMPLE_KINECTOME:
        _header("Step 1b — Example kinectome")
        plotting.plot_example_kinectome(
            PLOT_SUB_ID, PLOT_TASK, PLOT_CYCLE, KINECTOME_SAVE_PATH,
            TRACKING_SYSTEMS[0], RUN, PD_ON, KINEMATICS[0], MARKER_LIST_AFFECT,
            FULL, CORRELATION, RESULT_BASE_PATH,
            exclude_markers=EXCLUDE_MARKERS_BY_TASK.get(PLOT_TASK, []),
            edge_threshold=PLOT_EDGE_THRESHOLD,
        )

    # ── Demographics ─────────────────────────────────────────────────────────
    if RUN_DEMOGRAPHICS:
        _header("Demographics")
        compare_group_demographics(DIAGNOSIS, TASK_NAMES, RESULT_BASE_PATH)

    # ── Step 2: kinectome characteristics ────────────────────────────────────
    if RUN_KINECTOME_CHARACTERISTICS:
        _header("Step 2 — Kinectome characteristics")
        kinectome_characteristics.compare_between_groups(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 3: coordination patterns ────────────────────────────────────────
    if RUN_PATTERNS:
        _header("Step 3 — Coordination patterns")
        patterns.patterns_main(
            MARKER_LIST_AFFECT, DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS,
            RUN, PD_ON, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 3b: paired task comparison of the patterns ──────────────────────
    if RUN_PATTERN_TASK_COMPARISON:
        _header(f"Step 3b — Patterns: {TASK_COMPARE_A} vs {TASK_COMPARE_B}")
        patterns.compare_patterns_between_tasks(
            MARKER_LIST_AFFECT, DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS,
            RUN, PD_ON, RESULT_BASE_PATH, FULL, CORRELATION,
            task_a=TASK_COMPARE_A, task_b=TASK_COMPARE_B,
            template_task=PATTERN_TASK_TEMPLATE,
            n_permutations=TASK_COMPARE_N_PERMUTATIONS, random_seed=TASK_COMPARE_SEED,
        )

    # ── Step 4: modularity ───────────────────────────────────────────────────
    if RUN_MODULARITY:
        _header("Step 4 — Modularity")
        modularity.modularity_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
            COMMUNITY_THRESHOLD, CLUSTERING_METHOD, CONSENSUS_COMMUNITIES,
        )

    # ── Step 5: centrality ───────────────────────────────────────────────────
    if RUN_CENTRALITY:
        _header("Step 5 — Centrality")
        centrality.centrality_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION, CONSENSUS_COMMUNITIES,
        )

    # ── Step 6a: TDA — persistent homology and group comparison ──────────────
    if RUN_TDA:
        _header("Step 6a — TDA: persistent homology")
        tda_kinectome.tda_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 6b: TDA — fingerprinting ────────────────────────────────────────
    if RUN_TDA_FINGERPRINT:
        _header("Step 6b — TDA: fingerprinting")
        tda_kinectome.tda_fingerprint_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )


if __name__ == "__main__":
    main()
