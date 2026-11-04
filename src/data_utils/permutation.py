"""
permutation.py — Permutation test for comparing two group kinectomes.
======================================================================

Two group kinectomes (e.g. the average kinectome of the clinical group and
of the control group) are compared with Spearman's rho between their
off-diagonal (upper-triangle) elements. The null distribution is built by
randomly shuffling the marker labels of one group kinectome, separately
within the upper body and within the lower body.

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


def get_adaptive_subgroups(marker_list):
    """Split the markers into the upper- and lower-body shuffling subgroups.

    Markers excluded from the kinectome are automatically left out of the
    subgroups.

    Works whether ``marker_list`` is a base list (e.g. ``'head'``) or an
    already-expanded per-direction list (e.g. ``'head_AP'``, ``'head_ML'``,
    ``'head_V'``): subgroup membership is decided by the base marker name,
    so expanded labels are grouped correctly.

    Parameters
    ----------
    marker_list : list[str]
        Marker labels of the kinectome rows/columns.

    Returns
    -------
    dict[str, list[str]]
        ``{'upper_body': [...], 'lower_body': [...]}``, using the labels
        exactly as they appear in ``marker_list``.
    """
    base_subgroups = {
        "upper_body": ['head', 'sternum', 'shoulder_las', 'shoulder_mas', 'asis_las', 'asis_mas', 'psis_las', 'psis_mas',
                    'elbow_las', 'wrist_las', 'hand_las', 'elbow_mas', 'wrist_mas', 'hand_mas'],
        "lower_body": ['thigh_las', 'shank_las', 'ankle_las', 'toe_las', 'thigh_mas', 'shank_mas', 'ankle_mas', 'toe_mas']
    }

    def _base_name(m):
        # Strip a trailing direction suffix (_AP/_ML/_V) if present.
        for d in ('_AP', '_ML', '_V'):
            if m.endswith(d):
                return m[:-len(d)]
        return m

    base_to_group = {}
    for group, markers in base_subgroups.items():
        for m in markers:
            base_to_group[m] = group

    subgroups = {group: [] for group in base_subgroups}
    for m in marker_list:
        group = base_to_group.get(_base_name(m))
        if group is not None:
            subgroups[group].append(m)

    return subgroups


def permute(matrix1, matrix2, marker_list, task, matrix_type, kinematic, direction, result_base_path, correlation_method, n_iter):
    """Permutation test of the similarity between two matrices.

    The observed statistic is Spearman's rho between the upper triangles of
    ``matrix1`` and ``matrix2``. The null distribution is built by
    shuffling the marker labels of ``matrix1`` ``n_iter`` times, separately
    within the upper body and within the lower body
    (``get_adaptive_subgroups``). A histogram of the null distribution is
    saved.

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
    # Expand the marker list to per-direction labels FIRST if the matrix is a
    # full kinectome (nodes are head_AP, head_ML, ...). Subgroups must then be
    # built from this same (possibly expanded) list so the shuffle can locate
    # each member in shuffled_markers.
    if matrix1.shape != (len(marker_list), len(marker_list)):
        marker_list = expand_marker_list(marker_list)

    # Subgroups of body segments (marker labels) for shuffling
    subgroups = get_adaptive_subgroups(marker_list)

    df_group1 = pd.DataFrame(matrix1, index=marker_list, columns=marker_list)
    df_group2 = pd.DataFrame(matrix2, index=marker_list, columns=marker_list)

    # Observed similarity
    rho, p_value = stats.spearmanr(upper(df_group1), upper(df_group2))
    print(f'rho = {np.round(rho, 2)} p_value = {p_value}  during {task} ({matrix_type}) for {kinematic} in {direction} direction')

    # Nonparametric permutation testing (Monte Carlo)
    np.random.seed(0)
    rhos = []
    true_rho = rho

    # Upper triangle of the (fixed) second matrix
    m2_v = upper(df_group2)

    for _ in range(n_iter):
        shuffled_markers = marker_list.copy()

        # Shuffle **within** each broader subgroup
        for group in subgroups.values():
            shuffled_group = np.random.permutation(group)
            for original, shuffled in zip(group, shuffled_group):
                shuffled_markers[shuffled_markers.index(original)] = shuffled

        # Apply shuffled marker order
        shuffled_df1 = df_group1.loc[shuffled_markers, shuffled_markers]

        r, _ = stats.spearmanr(upper(shuffled_df1), m2_v)
        rhos.append(r)

    # Two-tailed p-value
    perm_p = ((np.sum(np.abs(true_rho) <= np.abs(rhos))) + 1) / (n_iter + 1)

    plotting.plot_permutation_histogram(rhos, true_rho, perm_p, result_base_path, task, kinematic, direction, matrix_type, correlation_method)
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
    try:
        assert(type(df)==np.ndarray)
    except:
        if type(df)==pd.DataFrame:
            df = df.values
        else:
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
        ``{task: {kinematic: {direction: {'observed_rho', 'observed_p',
        '<group>_n', ...}}}}``.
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
                        'observed_p': None,
                        f'{group1}_n': len(group1_matrices),
                        f'{group2}_n': len(group2_matrices)
                    }
                    continue

                # Per-task marker list (a dict if markers were excluded per task)
                task_markers = marker_list[task] if isinstance(marker_list, dict) else marker_list

                # Group kinectomes
                avg_group1 = np.mean(np.array(group1_matrices), axis=0)
                avg_group2 = np.mean(np.array(group2_matrices), axis=0)

                observed_rho, observed_p = permute(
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
                                           observed_rho, observed_p, suptitle, fig_name)

                results[task][kinematic][direction] = {
                    'observed_rho': observed_rho,
                    'observed_p': observed_p,
                    f'{group1}_n': len(group1_matrices),
                    f'{group2}_n': len(group2_matrices)
                }

    return results