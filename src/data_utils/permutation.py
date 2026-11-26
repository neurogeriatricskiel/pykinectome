"""
permutation.py — Permutation test for comparing two group kinectomes.
======================================================================

Two group kinectomes (e.g. the average kinectome of the clinical group and
of the control group) are compared with Spearman's rho between their
off-diagonal (upper-triangle) elements. The null distribution is built by
randomly shuffling the marker labels of one group kinectome, separately
within each body part of ``PERMUTATION_BODY_PARTS`` (``config.py``).
Whole markers are shuffled: in full kinectomes the AP, ML and V rows of a
marker move together and keep their direction (``head_AP`` can only take
the place of another marker's AP row). The same test compares the group
allegiance matrices in Step 4.

- ``permutation_test_one_p``: run the test for every task / kinematic signal
  / direction and plot the group kinectomes (used by
  ``kinectome_characteristics.compare_between_groups``).
- ``permute``: the permutation test for one pair of matrices (also used by
  ``modularity.py`` for allegiance matrices).
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.data_utils import plotting
from src.data_utils.data_loader import expand_marker_list


def _infer_directions(variability_scores):
    """Return the direction keys present in the data: ['full'] for full
    kinectomes, ['AP','ML','V'] for directional ones. Falls back to the
    directional default if the structure can't be inspected."""
    for group in variability_scores.values():
        for sub_data in group.values():
            for task_data in sub_data.values():
                for kin_data in task_data.values():
                    if kin_data:
                        return list(kin_data.keys())
    return ['AP', 'ML', 'V']


def _base_name(label):
    """Marker name without a trailing direction suffix (``'head_AP'`` -> ``'head'``)."""
    for d in ('_AP', '_ML', '_V'):
        if label.endswith(d):
            return label[:-len(d)]
    return label


def get_adaptive_subgroups(marker_list, warn=True):
    """Split the markers into the body parts within which labels are shuffled.

    The body parts are ``PERMUTATION_BODY_PARTS`` in ``config.py``. Markers
    excluded from the kinectome are automatically left out of the body parts.

    Works whether ``marker_list`` is a base list (e.g. ``'head'``) or an
    already-expanded per-direction list (e.g. ``'head_AP'``, ``'head_ML'``,
    ``'head_V'``): membership is decided by the base marker name, so expanded
    labels are grouped correctly.

    Parameters
    ----------
    marker_list : list[str]
        Marker labels of the kinectome rows/columns.
    warn : bool
        Print a warning if some markers are in no body part (they are then
        never shuffled).

    Returns
    -------
    dict[str, list[str]]
        ``{body_part: [labels]}``, using the labels exactly as they appear in
        ``marker_list``.
    """
    from config import PERMUTATION_BODY_PARTS

    base_to_group = {}
    for group, markers in PERMUTATION_BODY_PARTS.items():
        for m in markers:
            base_to_group[m] = group

    subgroups = {group: [] for group in PERMUTATION_BODY_PARTS}
    unassigned = []
    for m in marker_list:
        group = base_to_group.get(_base_name(m))
        if group is None:
            unassigned.append(m)
        else:
            subgroups[group].append(m)

    if unassigned and warn:
        print(f"  WARNING: {len(unassigned)} marker label(s) are in no body part of "
              f"PERMUTATION_BODY_PARTS and are never shuffled: {unassigned}")

    return subgroups


def permute(matrix1, matrix2, marker_list, task, matrix_type, kinematic, direction, result_base_path, correlation_method, n_iter):
    """Permutation test of the similarity between two matrices.

    The observed statistic is Spearman's rho between the upper triangles of
    ``matrix1`` and ``matrix2``. The null distribution is built by
    shuffling the marker labels of ``matrix1`` ``n_iter`` times, separately
    within each body part of ``PERMUTATION_BODY_PARTS``
    (``get_adaptive_subgroups``); every shuffle is a uniformly random
    permutation of the markers within each body part. In a full kinectome a
    marker's AP, ML and V rows move together and keep their direction (whole
    markers are shuffled, not single rows). The random stream is seeded with
    ``PERMUTATION_SEED``. A histogram of the null distribution is saved.

    Parameters
    ----------
    matrix1, matrix2 : np.ndarray
        Square matrices to compare (e.g. two group kinectomes).
    marker_list : list[str]
        Marker labels. Expanded to per-direction labels automatically if the
        matrices are full kinectomes.
    task, matrix_type, kinematic, direction, correlation_method : str
        Used for logging and the figure file name.
    result_base_path : str or Path
        Results folder.
    n_iter : int
        Number of permutations.

    Returns
    -------
    true_rho : float
        Observed Spearman's rho.
    perm_p : float
        Two-tailed permutation p-value,
        ``(#{|rho_perm| >= |rho_obs|} + 1) / (n_iter + 1)``.
    """
    from config import PERMUTATION_SEED

    matrix1 = np.asarray(matrix1)
    matrix2 = np.asarray(matrix2)

    # Expand the marker list to per-direction labels FIRST if the matrix is a
    # full kinectome (nodes are head_AP, head_ML, ...), so the body parts are
    # built from labels that match the matrix rows.
    if matrix1.shape != (len(marker_list), len(marker_list)):
        marker_list = expand_marker_list(marker_list)
    if matrix1.shape != (len(marker_list), len(marker_list)) or matrix2.shape != matrix1.shape:
        raise ValueError(f"Matrices of shape {matrix1.shape} and {matrix2.shape} do not match "
                         f"{len(marker_list)} marker labels.")

    # Whole markers are shuffled: in a full kinectome the AP, ML and V rows of a
    # marker always move together and keep their direction, so 'head_AP' can
    # only take the place of another marker's AP row, never of an ML or V row.
    # rows_of[base] = matrix rows of that marker, in direction order.
    rows_of = {}
    for i, label in enumerate(marker_list):
        rows_of.setdefault(_base_name(label), []).append(i)
    subgroups = get_adaptive_subgroups(list(rows_of))
    # One (n_markers, n_rows_per_marker) array of row positions per body part
    group_rows = [np.array([rows_of[m] for m in members], dtype=int)
                  for members in subgroups.values() if len(members) > 1]

    # Observed similarity
    m2_v = upper(matrix2)
    true_rho, _ = stats.spearmanr(upper(matrix1), m2_v)

    # Nonparametric permutation testing (Monte Carlo)
    rng = np.random.default_rng(PERMUTATION_SEED)
    rhos = np.empty(n_iter)
    for it in range(n_iter):
        # order[i] = row of matrix1 placed at position i. Within each body part
        # the markers are reassigned by a uniform random permutation; each
        # marker's rows go to the same directions of the new marker.
        order = np.arange(len(marker_list))
        for rows in group_rows:
            order[rows] = rows[rng.permutation(len(rows))]
        shuffled1 = matrix1[np.ix_(order, order)]
        rhos[it], _ = stats.spearmanr(upper(shuffled1), m2_v)

    # Two-tailed p-value
    perm_p = (np.sum(np.abs(rhos) >= np.abs(true_rho)) + 1) / (n_iter + 1)

    print(f'rho = {np.round(true_rho, 2)}, permutation p = {perm_p:.4f} ({n_iter} permutations) '
          f'during {task} ({matrix_type}) for {kinematic} in {direction} direction')

    plotting.plot_permutation_histogram(list(rhos), true_rho, perm_p, result_base_path, task, kinematic, direction, matrix_type, correlation_method)
    return true_rho, perm_p


def upper(df):
    """Return the upper triangle (without the diagonal) of a square matrix.

    Parameters
    ----------
    df : np.ndarray or pd.DataFrame
        Square matrix.

    Returns
    -------
    np.ndarray
        Values above the diagonal (use ``scipy.spatial.distance.squareform``
        to rebuild the matrix).
    """
    if isinstance(df, pd.DataFrame):
        df = df.values
    elif not isinstance(df, np.ndarray):
        raise TypeError('Must be np.ndarray or pd.DataFrame')
    mask = np.triu_indices(df.shape[0], k=1)
    return df[mask]


def permutation_test_one_p(variability_scores, task_names, kinematics_list, marker_list, result_base_path, correlation_method, n_permutations, matrix_type):
    """Compare the two group kinectomes with a permutation test.

    For every task, kinematic signal and direction, the participant-specific
    matrices (``matrix_type``: ``'avg'`` or ``'std'``) are averaged within
    each group, and the two group kinectomes are compared with ``permute``.
    The group kinectomes are plotted side by side with rho and p.

    Parameters
    ----------
    variability_scores : dict
        Output of ``calc_std_avg_matrices``:
        ``{group: {sub_id: {task: {kinematic: {direction: {'avg': ..., 'std': ...}}}}}}``.
        Must contain exactly two groups.
    task_names : list[str]
        Tasks to analyse.
    kinematics_list : list[str]
        Kinematic signals to analyse.
    marker_list : list[str] or dict[str, list[str]]
        Marker labels, or one list per task (after marker exclusion).
    result_base_path : str or Path
        Results folder.
    correlation_method : str
        Correlation method of the kinectomes (used in file names).
    n_permutations : int
        Number of permutations.
    matrix_type : str
        ``'avg'`` or ``'std'``.

    Returns
    -------
    dict
        ``{task: {kinematic: {direction: {'observed_rho', 'p_permutation',
        'n_permutations', '<group>_n', ...}}}}`` (rho and p are None if a
        group has no data).
    """
    results = {}

    group_names = list(variability_scores.keys())
    if len(group_names) != 2:
        raise ValueError("This function currently supports comparisons between exactly 2 groups")

    group1, group2 = group_names

    # Direction keys derived from the data: ['full'] or ['AP','ML','V'].
    directions = _infer_directions(variability_scores)

    for task in task_names:
        results[task] = {}
        for kinematic in kinematics_list:
            results[task][kinematic] = {}

            for direction in directions:
                # Collect matrices for each group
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

                # Skip if not enough data
                if len(group1_matrices) == 0 or len(group2_matrices) == 0:
                    results[task][kinematic][direction] = {
                        'observed_rho': None,
                        'p_permutation': None,
                        'n_permutations': n_permutations,
                        f'{group1}_n': len(group1_matrices),
                        f'{group2}_n': len(group2_matrices)
                    }
                    continue

                # Per-task marker list (a dict if markers were excluded per task)
                task_markers = marker_list[task] if isinstance(marker_list, dict) else marker_list

                # Group kinectomes
                avg_group1 = np.mean(np.array(group1_matrices), axis=0)
                avg_group2 = np.mean(np.array(group2_matrices), axis=0)

                observed_rho, p_permutation = permute(
                    avg_group1, avg_group2, task_markers, task, matrix_type,
                    kinematic, direction, result_base_path, correlation_method,
                    n_permutations
                )

                # Plot the two group kinectomes
                matrix_label = "Standard deviation" if matrix_type == "std" else "Average"
                suptitle = f'{matrix_label} kinectomes — {direction} direction — {task}'
                fig_name = f'{matrix_type}_matrices_{direction}_{task}.png'
                plotting.plot_avg_matrices(avg_group1, avg_group2, group1, group2, task_markers,
                                           task, direction, matrix_type, result_base_path,
                                           observed_rho, p_permutation, suptitle, fig_name)

                results[task][kinematic][direction] = {
                    'observed_rho': observed_rho,
                    'p_permutation': p_permutation,
                    'n_permutations': n_permutations,
                    f'{group1}_n': len(group1_matrices),
                    f'{group2}_n': len(group2_matrices)
                }

    return results