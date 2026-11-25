"""
main.py — Run the pykinectome pipeline.
========================================

All settings, including which steps run, are in ``config.py``:

    python main.py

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

from config import (
    BASE_PATH,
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


def _header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _check_task_settings():
    """Stop before any computation if an enabled step names a task that is not
    in TASK_NAMES (every analysis uses only the tasks in TASK_NAMES)."""
    problems = []
    if RUN_EXAMPLE_KINECTOME and PLOT_TASK not in TASK_NAMES:
        problems.append(f"PLOT_TASK = '{PLOT_TASK}' (Step 1b)")
    if RUN_PATTERN_TASK_COMPARISON:
        for name, task in (("TASK_COMPARE_A", TASK_COMPARE_A),
                           ("TASK_COMPARE_B", TASK_COMPARE_B),
                           ("PATTERN_TASK_TEMPLATE", PATTERN_TASK_TEMPLATE)):
            if task is not None and task not in TASK_NAMES:
                problems.append(f"{name} = '{task}' (Step 3b)")
    if problems:
        raise ValueError(
            f"These settings name tasks that are not in TASK_NAMES {TASK_NAMES}:\n  "
            + "\n  ".join(problems)
            + "\nAdd the task to TASK_NAMES, pick another task, or switch the step off."
        )


def main() -> None:

    _check_task_settings()

    # ── Step 1: kinectomes ───────────────────────────────────────────────────
    if RUN_KINECTOMES:
        _header("Step 1 — Kinectomes")
        kinectome.calculate_all_kinectomes(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            RAW_DATA_PATH, FS, BASE_PATH, MARKER_LIST, FULL, CORRELATION,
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
            BASE_PATH, MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 3: coordination patterns ────────────────────────────────────────
    if RUN_PATTERNS:
        _header("Step 3 — Coordination patterns")
        patterns.patterns_main(
            MARKER_LIST_AFFECT, DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS,
            RUN, PD_ON, BASE_PATH, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 3b: paired task comparison of the patterns ──────────────────────
    if RUN_PATTERN_TASK_COMPARISON:
        _header(f"Step 3b — Patterns: {TASK_COMPARE_A} vs {TASK_COMPARE_B}")
        patterns.compare_patterns_between_tasks(
            MARKER_LIST_AFFECT, DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS,
            RUN, PD_ON, BASE_PATH, RESULT_BASE_PATH, FULL, CORRELATION,
            task_a=TASK_COMPARE_A, task_b=TASK_COMPARE_B,
            template_task=PATTERN_TASK_TEMPLATE,
            n_permutations=TASK_COMPARE_N_PERMUTATIONS, random_seed=TASK_COMPARE_SEED,
        )

    # ── Step 4: modularity ───────────────────────────────────────────────────
    if RUN_MODULARITY:
        _header("Step 4 — Modularity")
        modularity.modularity_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            BASE_PATH, MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
            COMMUNITY_THRESHOLD, CLUSTERING_METHOD, CONSENSUS_COMMUNITIES,
        )

    # ── Step 5: centrality ───────────────────────────────────────────────────
    if RUN_CENTRALITY:
        _header("Step 5 — Centrality")
        centrality.centrality_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            BASE_PATH, MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL,
            CORRELATION, CONSENSUS_COMMUNITIES,
        )

    # ── Step 6a: TDA — persistent homology and group comparison ──────────────
    if RUN_TDA:
        _header("Step 6a — TDA: persistent homology")
        tda_kinectome.tda_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            BASE_PATH, MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )

    # ── Step 6b: TDA — fingerprinting ────────────────────────────────────────
    if RUN_TDA_FINGERPRINT:
        _header("Ste p 6b — TDA: fingerprinting")
        tda_kinectome.tda_fingerprint_main(
            DIAGNOSIS, KINEMATICS, TASK_NAMES, TRACKING_SYSTEMS, RUN, PD_ON,
            BASE_PATH, MARKER_LIST_AFFECT, RESULT_BASE_PATH, FULL, CORRELATION,
        )


if __name__ == "__main__":
    main()