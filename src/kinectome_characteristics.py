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
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data_utils import plotting
from src.data_utils.data_loader import exclude_markers_from_kinectome, load_kinectomes
from src.data_utils.groups import get_matched_groups_for_task
from src.data_utils.permutation import _infer_directions, permutation_test_one_p


# =============================================================================
# Participant-specific average and std kinectomes
# =============================================================================

def calc_std_avg_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, full, correlation_method):
    """Compute the average and std kinectome of every participant.

    For each participant, task, kinematic signal and direction, the
    single-gait-cycle kinectomes are loaded from ``KINECTOME_SAVE_PATH`` and
    reduced to their element-wise mean (``'avg'``) and standard deviation
    (``'std'``). Markers listed in ``EXCLUDE_MARKERS_BY_TASK`` are removed
    first. Participants are the age-matched groups from
    ``groups.get_matched_groups_for_task``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list : list[str]
        Kinematic signals (e.g. ``['acc']``).
    task_names : list[str]
        Tasks to load.
    tracking_systems : list[str]
        Tracking systems (e.g. ``['omc']``).
    runs : list[str]
        Medication conditions of the clinical group (e.g. ``['on']``).
    pd_on : list[str]
        Clinical-group subject IDs measured in the medication-ON condition.
    base_path : str or Path
        Root data directory (kinectomes are read from ``KINECTOME_SAVE_PATH``).
    full : bool
        True for full kinectomes, False for directional (AP, ML, V).
    correlation_method : str
        Correlation method of the kinectomes (e.g. ``'pears'``).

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
    from config import (EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH,
                        MARKER_LIST_AFFECT, MATCH_SUBJECTS_ACROSS_TASKS)

    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)

    # Baseline subject set for the variability_scores structure.
    # Default: UNION across tasks (any subject with any task; per-task filtering
    # happens in the loop below). For a cross-task comparison (e.g. walkStroop
    # vs walkPreferred) the SAME people must appear in every task, so switch to
    # the INTERSECTION across task_names. No-op when only one task is analysed.
    def _combine_ids(id_map):
        per_task = [set(id_map.get(t, [])) for t in task_names]
        if MATCH_SUBJECTS_ACROSS_TASKS and len(task_names) > 1:
            return sorted(set.intersection(*per_task)) if per_task else []
        return sorted(set().union(*per_task)) if per_task else []

    all_disease_ids = _combine_ids(task_disease_ids)
    all_control_ids = _combine_ids(task_control_ids)
    if MATCH_SUBJECTS_ACROSS_TASKS and len(task_names) > 1:
        print(f"  [subject matching] {len(all_disease_ids)} disease + "
              f"{len(all_control_ids)} control subjects present in ALL tasks "
              f"{task_names}")

    # What to store per subject/task/kinematic, based on the `full` flag
    direction_template = {"full": None} if full else {"AP": None, "ML": None, "V": None}

    variability_scores = {
        f"{diagnosis[0][10:].capitalize()}": {sub_id: {task: {kinematics: direction_template.copy() for kinematics in kinematics_list}
                                                       for task in task_names}
                                                       for sub_id in all_disease_ids},
        "Control": {sub_id: {task: {kinematics: direction_template.copy() for kinematics in kinematics_list}
                             for task in task_names}
                             for sub_id in all_control_ids},
    }

    # Per-task marker labels (reduced if EXCLUDE_MARKERS_BY_TASK is set).
    # For full kinectomes, labels span the three directions (marker_AP/ML/V) so
    # they match the (n_markers*3) matrix; for directional, they are the base markers.
    if full:
        _default_labels = [f"{m}_{d}" for m in MARKER_LIST_AFFECT for d in ['AP', 'ML', 'V']]
    else:
        _default_labels = MARKER_LIST_AFFECT.copy()
    marker_lists_per_task = {task: _default_labels.copy() for task in task_names}

    # --- Kinectome accounting ---------------------------------------------
    # Report where kinectomes are loaded from and how many are used per
    # group/task, plus a grand total, so it's clear what feeds the analysis.
    print(f"\nLoading kinectomes from: {KINECTOME_SAVE_PATH}")
    print(f"Kinectome type: {'FULL' if full else 'DIRECTIONAL'} | correlation: {correlation_method}\n")
    # kinectome_counts[group][task] = [n_subjects_with_data, n_kinectomes_total]
    kinectome_counts = {}

    for kinematics in kinematics_list:
        for sub_id in all_disease_ids + all_control_ids:
            group = f"{diagnosis[0][10:].capitalize()}" if sub_id in all_disease_ids else "Control"

            for tracksys in tracking_systems:
                for task_name in task_names:
                    for run in runs:
                        if sub_id in pd_on:  # measured 'on', but without 'run-on' in the raw file name
                            run = 'on'
                        elif sub_id not in all_disease_ids:  # controls have no run
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        # Tally how many kinectomes (gait cycles) this subject contributes
                        n_this = len(kinectomes) if kinectomes else 0
                        if n_this > 0:
                            kinectome_counts.setdefault(group, {}).setdefault(task_name, [0, 0])
                            kinectome_counts[group][task_name][0] += 1
                            kinectome_counts[group][task_name][1] += n_this
                            print(f"  {group:>10} | {sub_id} | {task_name} | run={run} | {n_this} kinectomes")

                        # Strip excluded markers (e.g. upper limb for dual tasks)
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        if kinectomes and exclude:
                            if full:
                                # Full kinectome: rows/cols are markers expanded over the
                                # three directions (marker_AP, marker_ML, marker_V), so both
                                # the label list and the exclude list must be expanded to
                                # match the (n_markers*3) matrix dimension.
                                _dirs = ['AP', 'ML', 'V']
                                base_markers = MARKER_LIST_AFFECT.copy()
                                expanded_markers = [f"{m}_{d}" for m in base_markers for d in _dirs]
                                expanded_exclude = [f"{m}_{d}" for m in exclude for d in _dirs]
                                reduced = []
                                current_markers = expanded_markers
                                for k in kinectomes:
                                    k_reduced, current_markers = exclude_markers_from_kinectome(
                                        k, current_markers, expanded_exclude)
                                    reduced.append(k_reduced)
                                kinectomes = reduced
                                marker_lists_per_task[task_name] = current_markers
                            else:
                                reduced = []
                                current_markers = MARKER_LIST_AFFECT.copy()
                                for k in kinectomes:
                                    k_reduced, current_markers = exclude_markers_from_kinectome(k, current_markers, exclude)
                                    reduced.append(k_reduced)
                                kinectomes = reduced
                                marker_lists_per_task[task_name] = current_markers

                        # kinectomes is None when the subject has no files for
                        # this task; iterating it raises TypeError -> skip.
                        try:
                            directions = ['full'] if full else ['AP', 'ML', 'V']

                            # Collect kinectomes by direction
                            all_kinectomes = {d: [] for d in directions}
                            for kinectome in kinectomes:
                                if full:
                                    all_kinectomes['full'].append(kinectome)
                                else:
                                    for idx, direction in enumerate(directions):
                                        all_kinectomes[direction].append(kinectome[:, :, idx])

                            # Average and standard deviation kinectome per direction
                            for direction in directions:
                                if all_kinectomes[direction]:
                                    # Stack the 2D arrays into a 3D array (cycles x n x n)
                                    direction_stack = np.stack(all_kinectomes[direction], axis=0)

                                    avg_kinectome = np.mean(direction_stack, axis=0)
                                    std_kinectome = np.std(direction_stack, axis=0)

                                    # Keep the first result if several runs/tracking
                                    # systems map onto the same entry
                                    current_value = variability_scores[group][sub_id][task_name][kinematics][direction]
                                    if current_value is None:
                                        variability_scores[group][sub_id][task_name][kinematics][direction] = {
                                            "avg": avg_kinectome,
                                            "std": std_kinectome,
                                        }
                        except TypeError:
                            continue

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
            print(f"  {group:>10} | {task:<14} | {n_subj} subjects | {n_kin} kinectomes")
    print("-" * 60)
    print(f"  TOTAL: {grand_subjects} subject-sessions | {grand_kinectomes} kinectomes")
    print("=" * 60 + "\n")

    # Quick shape check — print matrix size for the first subject of each group
    for group in variability_scores:
        for sub_id, sub_data in variability_scores[group].items():
            for task in sub_data:
                for kin in sub_data[task]:
                    for direction, val in sub_data[task][kin].items():
                        if val is not None and 'avg' in val:
                            print(f"  Matrix shape check: {group}/{sub_id}/{task}/{direction} = {val['avg'].shape}, markers={len(marker_lists_per_task[task])}")
                            break
                    break
                break
            break

    return variability_scores, marker_lists_per_task, task_disease_ids, task_control_ids


# =============================================================================
# Group comparison
# =============================================================================

def compare_between_groups(diagnosis_list, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list_affect, result_base_path, full, correlation_method):
    """Compare the average and std group kinectomes (pipeline Step 2).

    1. Participant-specific average and std kinectomes
       (``calc_std_avg_matrices``).
    2. Permutation test between the two group kinectomes, for ``'avg'`` and
       ``'std'`` (``N_PERMUTATIONS`` permutations).
    3. Sample-size stability of the group comparison by random subsampling,
       for ``'avg'`` and ``'std'`` (``SUBSAMPLE_FRACTIONS``,
       ``N_SUBSAMPLES``).

    Parameters
    ----------
    diagnosis_list : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list, task_names, tracking_systems, runs, pd_on :
        See ``calc_std_avg_matrices``.
    base_path : str or Path
        Root data directory.
    marker_list_affect : list[str]
        Marker list in more-/less-affected order (``MARKER_LIST_AFFECT``).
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
    from config import N_PERMUTATIONS, N_SUBSAMPLES, SUBSAMPLE_FRACTIONS

    matrices, marker_lists_per_task, _, _ = calc_std_avg_matrices(diagnosis_list, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, full, correlation_method)

    # Permutation test of the group kinectomes (also plots the group kinectomes)
    for matrix_type in ('avg', 'std'):
        permutation_test_one_p(
            matrices, task_names, kinematics_list, marker_lists_per_task,
            result_base_path, correlation_method,
            n_permutations=N_PERMUTATIONS, matrix_type=matrix_type
        )

    # Stability of the group comparison across sample sizes
    for matrix_type in ('avg', 'std'):
        sample_size_adequacy_analysis(
            matrices, task_names, kinematics_list, result_base_path,
            n_subsamples=N_SUBSAMPLES, subset_fractions=SUBSAMPLE_FRACTIONS,
            matrix_type=matrix_type, random_seed=42
        )

    print()

    return matrices


# =============================================================================
# Sample-size stability (random subsampling)
# =============================================================================

def sample_size_adequacy_analysis(variability_scores, task_names, kinematics_list, result_base_path,
                                  n_subsamples, subset_fractions, matrix_type='std', random_seed=42):
    """Assess how stable the group comparison is across sample sizes.

    For each fraction in ``subset_fractions``, ``n_subsamples`` random
    subsets of each group are drawn without replacement (at least two
    participants per group). For each subset, the group kinectomes are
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
    random_seed : int
        Seed for reproducibility.

    Returns
    -------
    sample_size_results : dict
        ``{fraction: {task: {kinematic: {direction: [rho, ...]}}}}``.
    observed_rhos : dict
        ``{task: {kinematic: {direction: rho}}}`` from the full sample.
    """
    # Set random seed for reproducibility
    np.random.seed(random_seed)
    random.seed(random_seed)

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
                    sample_size_results[subset_fraction][task][kinematic][direction] = []

        for subsample_iter in range(n_subsamples):
            if (subsample_iter + 1) % 200 == 0:
                print(f"Subsample {subsample_iter + 1}/{n_subsamples} for {subset_fraction:.1%}")

            for task in task_names:
                for kinematic in kinematics_list:
                    for direction in directions:
                        # Subjects with data for this condition
                        group1_subjects = []
                        group2_subjects = []

                        for sub_id, sub_data in variability_scores[group1].items():
                            if (task in sub_data and kinematic in sub_data[task] and
                                sub_data[task][kinematic] is not None and
                                direction in sub_data[task][kinematic] and
                                sub_data[task][kinematic][direction] is not None and
                                matrix_type in sub_data[task][kinematic][direction]):
                                group1_subjects.append(sub_id)

                        for sub_id, sub_data in variability_scores[group2].items():
                            if (task in sub_data and kinematic in sub_data[task] and
                                sub_data[task][kinematic] is not None and
                                direction in sub_data[task][kinematic] and
                                sub_data[task][kinematic][direction] is not None and
                                matrix_type in sub_data[task][kinematic][direction]):
                                group2_subjects.append(sub_id)

                        if len(group1_subjects) == 0 or len(group2_subjects) == 0:
                            continue

                        # Subset size per group
                        n_group1_sample = max(1, int(len(group1_subjects) * subset_fraction))
                        n_group2_sample = max(1, int(len(group2_subjects) * subset_fraction))

                        # Skip if a subset would have fewer than 2 participants
                        if n_group1_sample < 2 or n_group2_sample < 2:
                            continue

                        # Draw without replacement
                        sampled_group1_subjects = random.sample(group1_subjects, n_group1_sample)
                        sampled_group2_subjects = random.sample(group2_subjects, n_group2_sample)

                        group1_matrices = []
                        group2_matrices = []

                        for sub_id in sampled_group1_subjects:
                            group1_matrices.append(variability_scores[group1][sub_id][task][kinematic][direction][matrix_type])

                        for sub_id in sampled_group2_subjects:
                            group2_matrices.append(variability_scores[group2][sub_id][task][kinematic][direction][matrix_type])

                        # Subset group kinectomes and their correlation
                        group1_matrices = np.array(group1_matrices)
                        group2_matrices = np.array(group2_matrices)
                        avg_group1 = np.mean(group1_matrices, axis=0)
                        avg_group2 = np.mean(group2_matrices, axis=0)

                        upper_tri_mask = np.triu(np.ones(avg_group1.shape), k=1).astype(bool)
                        rho_subsample, _ = stats.spearmanr(avg_group1[upper_tri_mask], avg_group2[upper_tri_mask])

                        sample_size_results[subset_fraction][task][kinematic][direction].append(rho_subsample)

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