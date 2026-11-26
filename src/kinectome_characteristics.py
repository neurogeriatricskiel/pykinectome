"""
kinectome_characteristics.py — Average and std kinectomes, group comparison.
=============================================================================

Pipeline Step 2:

1. ``calc_std_avg_matrices``: for every participant, task and direction, the
   average (``'avg'``) and standard deviation (``'std'``) of their
   single-gait-cycle kinectomes.
2. ``compare_between_groups``:
   a. the participant-specific matrices are averaged within each group, and
      the two group kinectomes are compared with a permutation test
      (``permutation.permutation_test_one_p``);
   b. the stability of that comparison across sample sizes is assessed by
      random subsampling (``sample_size_adequacy_analysis``).

Results are saved under ``RESULT_BASE_PATH/kinectome_characteristics/``.
"""

import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data_utils import plotting
from src.data_utils.data_loader import (exclude_markers_from_kinectome, expand_marker_list,
                                        load_kinectomes)
from src.data_utils.groups import (CONTROL_GROUP, clinical_group_name, get_matched_groups_for_task,
                                   run_for_subject)
from src.data_utils.permutation import _infer_directions, permutation_test_one_p


# =============================================================================
# Participant-specific average and std kinectomes
# =============================================================================

def calc_std_avg_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, full, correlation_method,
                          marker_list=None):
    """Compute the average and std kinectome of every participant.

    For each participant, task, kinematic signal and direction, the
    single-gait-cycle kinectomes are loaded from ``KINECTOME_SAVE_PATH`` and
    reduced to their element-wise mean (``'avg'``) and standard deviation
    (``'std'``), ignoring NaN entries (``np.nanmean``/``np.nanstd``). Markers
    listed in ``EXCLUDE_MARKERS_BY_TASK`` are removed first. Each task holds
    only the participants of that task's age-matched groups
    (``groups.get_matched_groups_for_task``); entries of participants who
    are not in a task's groups, or have no kinectomes, stay None.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list : list[str]
        Kinematic signals (e.g. ``['acc']``).
    task_names : list[str]
        Tasks to load.
    tracking_systems : list[str]
        Tracking system; only the first entry is used (e.g. ``['omc']``).
    runs : list[str]
        Medication condition of the clinical group; only the first entry is
        used (e.g. ``['on']``).
    pd_on : list[str]
        Clinical-group subject IDs measured in the medication-ON condition.
    full : bool
        True for full kinectomes, False for directional (AP, ML, V).
    correlation_method : str
        Correlation method of the kinectomes (e.g. ``'pears'``).
    marker_list : list[str], optional
        Names of the kinectome rows/columns in their saved order; default
        ``MARKER_LIST_AFFECT``.

    Returns
    -------
    variability_scores : dict
        ``{group: {sub_id: {task: {kinematic: {direction: {'avg': array, 'std': array} or None}}}}}``.
        ``direction`` is ``'full'`` for full kinectomes, otherwise ``'AP'``,
        ``'ML'``, ``'V'``.
    marker_lists_per_task : dict[str, list[str]]
        Row/column labels of the matrices for each task (after marker
        exclusion; per-direction labels for full kinectomes).
    task_disease_ids, task_control_ids : dict[str, list[str]]
        Matched subject IDs per task, as returned by
        ``get_matched_groups_for_task``.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH, MARKER_LIST_AFFECT

    if marker_list is None:
        marker_list = MARKER_LIST_AFFECT
    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)
    disease_label = clinical_group_name(diagnosis)
    run = runs[0]
    tracksys = tracking_systems[0]

    # Every participant of any task gets an entry; a task only holds data for
    # the participants of THAT task's matched groups (task_disease_ids[task],
    # task_control_ids[task]) and stays None for everyone else. With
    # MATCH_SUBJECTS_ACROSS_TASKS the rosters are the same in every task.
    def _all_ids(id_map):
        ids = []
        for t in task_names:
            for sub_id in id_map.get(t, []):
                if sub_id not in ids:
                    ids.append(sub_id)
        return ids

    all_disease_ids = _all_ids(task_disease_ids)
    all_control_ids = _all_ids(task_control_ids)

    # What to store per subject/task/kinematic, based on the `full` flag
    directions = ['full'] if full else ['AP', 'ML', 'V']

    def _empty():
        return {task: {kinematics: {d: None for d in directions} for kinematics in kinematics_list}
                for task in task_names}

    variability_scores = {
        disease_label: {sub_id: _empty() for sub_id in all_disease_ids},
        CONTROL_GROUP: {sub_id: _empty() for sub_id in all_control_ids},
    }

    # Per-task marker labels after marker exclusion (EXCLUDE_MARKERS_BY_TASK).
    # For full kinectomes, labels span the three directions (marker_AP/ML/V)
    # so they match the (n_markers*3) matrix; for directional, they are the
    # base markers.
    marker_lists_per_task = {}
    for task in task_names:
        exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])
        base = [m for m in marker_list if m not in exclude]
        marker_lists_per_task[task] = expand_marker_list(base) if full else base

    # --- Kinectome accounting ---------------------------------------------
    # Report where kinectomes are loaded from and how many are used per
    # group/task, plus a grand total, so it's clear what feeds the analysis.
    print(f"\nLoading kinectomes from: {KINECTOME_SAVE_PATH}")
    print(f"Kinectome type: {'FULL' if full else 'DIRECTIONAL'} | correlation: {correlation_method}\n")
    # kinectome_counts[group][task] = [n_subjects_with_data, n_kinectomes_total]
    kinectome_counts = {}
    missing = []

    for kinematics in kinematics_list:
        for task_name in task_names:
            exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
            roster = ([(disease_label, s) for s in task_disease_ids.get(task_name, [])]
                      + [(CONTROL_GROUP, s) for s in task_control_ids.get(task_name, [])])
            for group, sub_id in roster:
                sub_run = run_for_subject(sub_id, run, all_disease_ids, pd_on)
                kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, sub_run,
                                             kinematics, full, correlation_method)
                if not kinectomes:
                    missing.append(f"{group}/{sub_id}/{task_name}/run={sub_run}")
                    continue

                # Tally how many kinectomes (gait cycles) this subject contributes
                n_this = len(kinectomes)
                kinectome_counts.setdefault(group, {}).setdefault(task_name, [0, 0])
                kinectome_counts[group][task_name][0] += 1
                kinectome_counts[group][task_name][1] += n_this
                print(f"  {group:>10} | {sub_id} | {task_name} | run={sub_run} | {n_this} kinectomes")

                # Strip excluded markers (e.g. upper limb for dual tasks). Every
                # kinectome is reduced with the ORIGINAL marker list.
                if exclude:
                    kinectomes = [exclude_markers_from_kinectome(k, marker_list, exclude)[0]
                                  for k in kinectomes]

                # Stack the gait cycles: (cycles x n x n [x 3])
                stack = np.stack(kinectomes, axis=0)
                n_nan = int(np.isnan(stack).sum())
                if n_nan:
                    print(f"    {sub_id}/{task_name}: {n_nan} NaN entries across {n_this} kinectomes "
                          f"(ignored in the average and std)")
                for idx, direction in enumerate(directions):
                    direction_stack = stack if full else stack[..., idx]
                    variability_scores[group][sub_id][task_name][kinematics][direction] = {
                        "avg": np.nanmean(direction_stack, axis=0),
                        "std": np.nanstd(direction_stack, axis=0),
                    }

    if missing:
        print(f"\n  WARNING: no kinectomes found for {len(missing)} matched participant/task "
              f"combination(s); they are left out: {missing}")

    # --- Kinectome count summary ------------------------------------------
    print("\n" + "=" * 60)
    print("KINECTOME COUNT SUMMARY")
    print(f"Source folder: {KINECTOME_SAVE_PATH}")
    print(f"Type: {'FULL' if full else 'DIRECTIONAL'}")
    print("-" * 60)
    grand_subjects, grand_kinectomes = 0, 0
    for group in sorted(kinectome_counts):
        for task in sorted(kinectome_counts[group]):
            n_subj, n_kin = kinectome_counts[group][task]
            grand_subjects += n_subj
            grand_kinectomes += n_kin
            print(f"  {group:>10} | {task:<14} | {n_subj} subjects | {n_kin} kinectomes "
                  f"| {len(marker_lists_per_task[task])} matrix rows")
    print("-" * 60)
    print(f"  TOTAL: {grand_subjects} subject-sessions | {grand_kinectomes} kinectomes")
    print("=" * 60 + "\n")

    return variability_scores, marker_lists_per_task, task_disease_ids, task_control_ids


# =============================================================================
# Group comparison
# =============================================================================

def compare_between_groups(diagnosis_list, kinematics_list, task_names, tracking_systems, runs, pd_on, marker_list_affect, result_base_path, full, correlation_method):
    """Compare the average and std group kinectomes (pipeline Step 2).

    1. Participant-specific average and std kinectomes
       (``calc_std_avg_matrices``).
    2. Permutation test between the two group kinectomes, for ``'avg'`` and
       ``'std'`` (``N_PERMUTATIONS`` permutations, seed
       ``PERMUTATION_SEED``). rho and the permutation p of every comparison
       are saved to
       ``result_base_path/kinectome_characteristics/group_kinectome_comparison.csv``.
    3. Sample-size stability of the group comparison by random subsampling,
       for ``'avg'`` and ``'std'`` (``SUBSAMPLE_FRACTIONS``,
       ``N_SUBSAMPLES``, seed ``SUBSAMPLE_SEED``).

    Kinectomes are read from ``KINECTOME_SAVE_PATH``.

    Parameters
    ----------
    diagnosis_list : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list, task_names, tracking_systems, runs, pd_on :
        See ``calc_std_avg_matrices``.
    marker_list_affect : list[str]
        Names of the kinectome rows/columns in their saved order
        (``MARKER_LIST_AFFECT``).
    result_base_path : str or Path
        Results folder.
    full : bool
        True for full kinectomes, False for directional.
    correlation_method : str
        Correlation method of the kinectomes.

    Returns
    -------
    dict
        The participant-specific matrices from ``calc_std_avg_matrices``.
    """
    from config import N_PERMUTATIONS, N_SUBSAMPLES, SUBSAMPLE_FRACTIONS, SUBSAMPLE_SEED

    matrices, marker_lists_per_task, _, _ = calc_std_avg_matrices(
        diagnosis_list, kinematics_list, task_names, tracking_systems, runs, pd_on, full,
        correlation_method, marker_list=marker_list_affect)
    group1, group2 = list(matrices.keys())

    # Permutation test of the group kinectomes (also plots the group kinectomes)
    rows = []
    for matrix_type in ('avg', 'std'):
        results = permutation_test_one_p(
            matrices, task_names, kinematics_list, marker_lists_per_task,
            result_base_path, correlation_method,
            n_permutations=N_PERMUTATIONS, matrix_type=matrix_type
        )
        for task, kin_results in results.items():
            for kinematic, dir_results in kin_results.items():
                for direction, res in dir_results.items():
                    rows.append({
                        'task': task,
                        'matrix_type': matrix_type,
                        'kinematics': kinematic,
                        'direction': direction,
                        f'n_{group1}': res[f'{group1}_n'],
                        f'n_{group2}': res[f'{group2}_n'],
                        'rho': res['observed_rho'],
                        'p_permutation': res['p_permutation'],
                        'n_permutations': res['n_permutations'],
                    })
    if rows:
        save_path = Path(result_base_path) / "kinectome_characteristics" / "group_kinectome_comparison.csv"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(save_path, index=False)
        print(f"  Saved: {save_path}")

    # Stability of the group comparison across sample sizes
    for matrix_type in ('avg', 'std'):
        sample_size_adequacy_analysis(
            matrices, task_names, kinematics_list, result_base_path,
            n_subsamples=N_SUBSAMPLES, subset_fractions=SUBSAMPLE_FRACTIONS,
            matrix_type=matrix_type, random_seed=SUBSAMPLE_SEED
        )

    print()

    return matrices


def _subsample_rng(random_seed, *names):
    """Random generator of one subsampling condition.

    Derived from ``random_seed`` and a CRC32 checksum of ``names`` (task,
    kinematic signal, direction, matrix type, fraction), so the draws of one
    condition don't depend on which other conditions are analysed (unlike
    Python's ``hash()``, CRC32 is the same in every session).
    """
    key = zlib.crc32("|".join(str(n) for n in names).encode("utf-8"))
    return np.random.default_rng([int(random_seed), key])


# =============================================================================
# Sample-size stability (random subsampling)
# =============================================================================

def sample_size_adequacy_analysis(variability_scores, task_names, kinematics_list, result_base_path,
                                  n_subsamples, subset_fractions, matrix_type='std', random_seed=None):
    """Assess how stable the group comparison is across sample sizes.

    For each fraction in ``subset_fractions``, ``n_subsamples`` random
    subsets of each group are drawn without replacement (at least two
    participants per group). Every task / kinematic signal / direction /
    matrix type / fraction has its own random stream derived from
    ``random_seed`` (``_subsample_rng``), so the draws don't depend on which
    other conditions are analysed. For each subset, the group kinectomes are
    recomputed and Spearman's rho between their upper triangles is
    calculated. The distributions of rho are compared with rho from the full
    sample, plotted (``plotting.create_sample_size_plots``) and summarised in
    a CSV table (``create_summary_table``).

    Parameters
    ----------
    variability_scores : dict
        Output of ``calc_std_avg_matrices`` (exactly two groups).
    task_names : list[str]
        Tasks to analyse.
    kinematics_list : list[str]
        Kinematic signals to analyse.
    result_base_path : str or Path
        Results folder; output goes to
        ``kinectome_characteristics/sample_size_analysis/``.
    n_subsamples : int
        Number of random subsets per fraction.
    subset_fractions : list[float]
        Fractions of each group to sample (e.g. 0.1 to 0.9).
    matrix_type : str
        ``'avg'`` or ``'std'``.
    random_seed : int, optional
        Seed for reproducibility; default ``SUBSAMPLE_SEED``.

    Returns
    -------
    sample_size_results : dict
        ``{fraction: {task: {kinematic: {direction: [rho, ...]}}}}``.
    observed_rhos : dict
        ``{task: {kinematic: {direction: rho}}}`` from the full sample.
    """
    if random_seed is None:
        from config import SUBSAMPLE_SEED
        random_seed = SUBSAMPLE_SEED

    group_names = list(variability_scores.keys())
    if len(group_names) != 2:
        raise ValueError("This function currently supports comparisons between exactly 2 groups")

    group1, group2 = group_names

    # Derive direction keys from the data itself so this works for both
    # directional ({'AP','ML','V'}) and full ({'full'}) kinectomes.
    directions = _infer_directions(variability_scores)

    sample_size_results = {frac: {} for frac in subset_fractions}
    observed_rhos = {}

    # Observed rhos from the full sample
    print(f"Computing observed correlations using full datasets ({matrix_type})...")
    for task in task_names:
        observed_rhos[task] = {}

        for kinematic in kinematics_list:
            observed_rhos[task][kinematic] = {}

            for direction in directions:
                group1_matrices = []
                group2_matrices = []

                for sub_id, sub_data in variability_scores[group1].items():
                    if (task in sub_data and kinematic in sub_data[task] and
                        sub_data[task][kinematic] is not None and
                        direction in sub_data[task][kinematic] and
                        sub_data[task][kinematic][direction] is not None and
                        matrix_type in sub_data[task][kinematic][direction]):
                        group1_matrices.append(sub_data[task][kinematic][direction][matrix_type])

                for sub_id, sub_data in variability_scores[group2].items():
                    if (task in sub_data and kinematic in sub_data[task] and
                        sub_data[task][kinematic] is not None and
                        direction in sub_data[task][kinematic] and
                        sub_data[task][kinematic][direction] is not None and
                        matrix_type in sub_data[task][kinematic][direction]):
                        group2_matrices.append(sub_data[task][kinematic][direction][matrix_type])

                if len(group1_matrices) == 0 or len(group2_matrices) == 0:
                    observed_rhos[task][kinematic][direction] = None
                    continue

                group1_matrices = np.array(group1_matrices)
                group2_matrices = np.array(group2_matrices)
                avg_group1 = np.mean(group1_matrices, axis=0)
                avg_group2 = np.mean(group2_matrices, axis=0)

                # Spearman's rho between the upper triangles
                upper_tri_mask = np.triu(np.ones(avg_group1.shape), k=1).astype(bool)
                rho_observed, _ = stats.spearmanr(avg_group1[upper_tri_mask], avg_group2[upper_tri_mask])
                observed_rhos[task][kinematic][direction] = rho_observed

                print(f"Observed rho = {rho_observed:.3f} for {task} {kinematic} {direction}")

    # Participants with data, per condition (the same for every fraction)
    def _subjects(group, task, kinematic, direction):
        ids = []
        for sub_id, sub_data in variability_scores[group].items():
            entry = sub_data.get(task, {}).get(kinematic, {}).get(direction)
            if entry is not None and matrix_type in entry:
                ids.append(sub_id)
        return ids

    # Random subsampling at each fraction
    for subset_fraction in subset_fractions:
        print(f"\n{'='*60}")
        print(f"Analyzing subset fraction: {subset_fraction:.1%} ({matrix_type})")
        print(f"{'='*60}")

        for task in task_names:
            sample_size_results[subset_fraction][task] = {}
            for kinematic in kinematics_list:
                sample_size_results[subset_fraction][task][kinematic] = {}
                for direction in directions:
                    rhos = []
                    sample_size_results[subset_fraction][task][kinematic][direction] = rhos

                    group1_subjects = _subjects(group1, task, kinematic, direction)
                    group2_subjects = _subjects(group2, task, kinematic, direction)
                    if len(group1_subjects) == 0 or len(group2_subjects) == 0:
                        continue

                    # Subset size per group
                    n_group1_sample = max(1, int(len(group1_subjects) * subset_fraction))
                    n_group2_sample = max(1, int(len(group2_subjects) * subset_fraction))

                    # Skip if a subset would have fewer than 2 participants
                    if n_group1_sample < 2 or n_group2_sample < 2:
                        continue

                    stack1 = np.array([variability_scores[group1][s][task][kinematic][direction][matrix_type]
                                       for s in group1_subjects])
                    stack2 = np.array([variability_scores[group2][s][task][kinematic][direction][matrix_type]
                                       for s in group2_subjects])
                    upper_tri_mask = np.triu(np.ones(stack1.shape[1:]), k=1).astype(bool)

                    rng = _subsample_rng(random_seed, task, kinematic, direction, matrix_type, subset_fraction)
                    for _ in range(n_subsamples):
                        # Draw without replacement
                        idx1 = rng.choice(len(group1_subjects), n_group1_sample, replace=False)
                        idx2 = rng.choice(len(group2_subjects), n_group2_sample, replace=False)

                        # Subset group kinectomes and their correlation
                        avg_group1 = np.mean(stack1[idx1], axis=0)
                        avg_group2 = np.mean(stack2[idx2], axis=0)
                        rho_subsample, _ = stats.spearmanr(avg_group1[upper_tri_mask], avg_group2[upper_tri_mask])
                        rhos.append(rho_subsample)

    # Plots and summary table
    print("\nCreating sample size stability plots...")
    plotting.create_sample_size_plots(sample_size_results, observed_rhos, task_names, kinematics_list,
                                      matrix_type, subset_fractions, group1, group2,
                                      result_base_path=result_base_path)

    output_dir = Path(result_base_path) / "kinectome_characteristics" / "sample_size_analysis"
    for kinematic in kinematics_list:
        create_summary_table(sample_size_results, observed_rhos, task_names, directions,
                             kinematic, matrix_type, subset_fractions, output_dir)

    return sample_size_results, observed_rhos


def create_summary_table(sample_size_results, observed_rhos, task_names, directions,
                         kinematic, matrix_type, subset_fractions, output_dir):
    """Save a CSV summary of the sample-size analysis.

    One row per task, direction and subset fraction, with the full-sample
    rho and the mean, SD, coefficient of variation and bias of the
    subsample rhos.

    Parameters
    ----------
    sample_size_results, observed_rhos : dict
        Output of ``sample_size_adequacy_analysis``.
    task_names : list[str]
        Tasks to include.
    directions : list[str]
        Direction keys (``['full']`` or ``['AP', 'ML', 'V']``).
    kinematic : str
        Kinematic signal.
    matrix_type : str
        ``'avg'`` or ``'std'``.
    subset_fractions : list[float]
        Subset fractions.
    output_dir : str or Path
        Folder for the CSV file.
    """
    summary_data = []

    for task in task_names:
        for direction in directions:
            observed_rho = observed_rhos[task][kinematic][direction]

            for frac in subset_fractions:
                subsample_rhos = sample_size_results[frac][task][kinematic][direction]

                if len(subsample_rhos) > 0 and observed_rho is not None:
                    mean_rho = np.mean(subsample_rhos)
                    std_rho = np.std(subsample_rhos)
                    cv = (std_rho / mean_rho) * 100 if mean_rho != 0 else np.nan
                    bias = mean_rho - observed_rho

                    summary_data.append({
                        'Task': task,
                        'Direction': direction,
                        'Sample_Size_Pct': int(frac * 100),
                        'Observed_Rho': observed_rho,
                        'Subsample_Mean': mean_rho,
                        'Subsample_SD': std_rho,
                        'CV_Percent': cv,
                        'Bias': bias,
                        'N_Subsamples': len(subsample_rhos)
                    })

    if summary_data:
        df = pd.DataFrame(summary_data)
        df = df.round(4)

        os.makedirs(output_dir, exist_ok=True)
        filename = f'sample_size_summary_{kinematic}_{matrix_type}.csv'
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=False)

        print(f"  - Summary table: {filepath}")