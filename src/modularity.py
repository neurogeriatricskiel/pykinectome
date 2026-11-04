"""
modularity.py — Community structure of kinectome graphs.
=========================================================

Pipeline Step 4. Each kinectome is represented as a complete weighted graph
(body segments = nodes, edge weight = correlation + ``GRAPH_WEIGHT_OFFSET``,
see ``graphs.build_graph``). For every value in ``MODULARITY_RESOLUTION_LIST``:

1. **Allegiance matrices.** Louvain community detection is run
   ``LOUVAIN_ITERATIONS`` times on every single-gait-cycle kinectome
   (reproducible via ``LOUVAIN_SEED``). The share of runs in which two
   segments end up in the same community gives an allegiance matrix, which is
   averaged per participant and then per group.
2. **Communities.** Segments whose allegiance is >= ``COMMUNITY_THRESHOLD``
   are linked; the connected components are the communities (per participant
   and per group).
3. **Intra-community strength.** Mean edge weight within each community, for
   (a) the literature communities ``CONSENSUS_COMMUNITIES`` and (b) each
   group's own communities (aligned between groups), compared between groups
   (Mann-Whitney U, outliers removed within each group, ``MODULARITY_CORRECTION_METHOD``).
4. **Modularity Q** per participant, for both community sets, plotted against
   the resolution.
5. **Permutation test** between the two group allegiance matrices
   (``MODULARITY_N_PERMUTATIONS``).

Independently of the resolution, the **threshold analysis** compares, per
literature community, the share of intra-community edges above each value of
``MODULARITY_THRESHOLD_LIST``.

Outputs go to ``RESULT_BASE_PATH/modularity/``.
"""

import pickle
import random
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.data_utils import permutation, plotting
from src.data_utils.data_loader import (exclude_markers_from_kinectome, expand_marker_list,
                                        load_kinectomes)
from src.data_utils.groups import get_matched_groups_for_task
from src.data_utils.statistics import iqr_keep_mask
from src.graph_utils.graphs import build_graph, jaccard_complete_communities


# ── Helpers for full vs directional kinectome support ────────────────────────
_DIRS3 = ['AP', 'ML', 'V']


def _disease_label(diagnosis):
    """Group name of the clinical group, e.g. 'diagnosis_parkinson' -> 'Parkinson'."""
    return f"{diagnosis[0][10:].capitalize()}"


def _matched_groups(diagnosis, task_names):
    """Age-matched groups per task, and all participants across tasks.

    Returns
    -------
    task_disease_ids, task_control_ids : dict[str, list[str]]
        Matched participants per task (``groups.get_matched_groups_for_task``).
    disease_ids, control_ids : list[str]
        All participants of each group across the tasks, in first-seen order.
    """
    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)

    def _all_ids(id_map):
        ids = []
        for task in task_names:
            for sub_id in id_map.get(task, []):
                if sub_id not in ids:
                    ids.append(sub_id)
        return ids

    return task_disease_ids, task_control_ids, _all_ids(task_disease_ids), _all_ids(task_control_ids)


def _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
    """True if the participant belongs to the matched group of this task."""
    roster = task_disease_ids if is_disease else task_control_ids
    return sub_id in roster.get(task_name, [])


def _empty_scores(diagnosis, disease_ids, control_ids, task_names, kinematics_list, full):
    """Nested ``{group: {sub_id: {task: {kinematic: {direction: None}}}}}`` dict."""
    _dir_init = {"full": None} if full else {"AP": None, "ML": None, "V": None}
    return {
        _disease_label(diagnosis): {sub_id: {task: {kinematics: dict(_dir_init)
                                                    for kinematics in kinematics_list}
                                             for task in task_names}
                                    for sub_id in disease_ids},
        "Control": {sub_id: {task: {kinematics: dict(_dir_init)
                                    for kinematics in kinematics_list}
                             for task in task_names}
                    for sub_id in control_ids},
    }


def _group_colors(groups):
    """Plot colours: blue for controls, red for the clinical group."""
    return {g: '#3498DB' if g == 'Control' else '#E74C3C' for g in groups}


def _direction_labels_for_graphs(graphs):
    """Return the direction key for each graph produced by build_graph:
    ['full'] when there is a single (full) graph, ['AP','ML','V'] otherwise."""
    return ['full'] if len(graphs) == 1 else list(_DIRS3)


def _expand_markers(marker_list):
    """Expand base marker names to per-direction labels (head -> head_AP/ML/V)."""
    return [f"{m}_{d}" for m in marker_list for d in _DIRS3]


def _exclude_markers_full_aware(matrix, marker_list, exclude, full):
    """Marker exclusion that works for both directional and full kinectomes.

    For full kinectomes the matrix is (n*3)x(n*3) with per-direction rows/cols,
    so both the label list and the exclude list are expanded to per-direction
    labels before slicing. Returns (reduced_matrix, reduced_label_list) where
    the label list is expanded (length n*3) for full and base (length n) for
    directional — matching the matrix dimension either way.
    """
    if full:
        labels = _expand_markers(marker_list)
        excl = [f"{m}_{d}" for m in exclude for d in _DIRS3]
        return exclude_markers_from_kinectome(matrix, labels, excl)
    return exclude_markers_from_kinectome(matrix, marker_list, exclude)


def _consensus_for_graph(consensus_communities, full, exclude=None, node_labels=None):
    """Return consensus communities whose node labels match the graph nodes:
    expanded per-direction labels for full kinectomes, base names otherwise.
    Each input community is a set of base marker names.

    ``exclude``     : BASE marker names removed from the graph for this task.
                      They are dropped from the communities first, so the
                      partition matches the (possibly reduced) graph.
    ``node_labels`` : the graph's actual node labels. If given, communities are
                      intersected with them and any uncovered node is placed in
                      a final community, guaranteeing a valid partition.
    """
    exclude = set(exclude or ())
    communities = [{m for m in community if m not in exclude}
                   for community in consensus_communities]
    communities = [c for c in communities if c]          # drop emptied communities
    if full:
        communities = [{f"{m}_{d}" for m in c for d in _DIRS3} for c in communities]
    if node_labels is not None:
        nodes = set(node_labels)
        communities = [c & nodes for c in communities]
        communities = [c for c in communities if c]
        covered = set().union(*communities) if communities else set()
        leftover = nodes - covered
        if leftover:                                      # graph nodes in no community
            communities.append(leftover)
    return communities


def _reduce_and_build_graphs(matrix, marker_list, exclude, full):
    """Apply marker exclusion (if any) and build graphs, handling full and
    directional kinectomes uniformly.

    Returns (graphs, base_marker_list, node_label_list) where:
      - graphs is the list from build_graph (1 for full, 3 for directional),
      - base_marker_list is the reduced BASE marker list (what build_graph was
        given; length n),
      - node_label_list is the list of actual graph-node labels: expanded
        per-direction labels (length n*3) for full, base names (length n) for
        directional. Use node_label_list to map community indices back to names.
    """
    # Reduced base marker list (used as build_graph input; it expands internally
    # for a 2D full matrix, and labels nodes directly for directional slices).
    base_markers = [m for m in marker_list if m not in exclude] if exclude else list(marker_list)

    if exclude:
        reduced_matrix, _ = _exclude_markers_full_aware(matrix, marker_list, exclude, full)
    else:
        reduced_matrix = matrix

    graphs = build_graph(reduced_matrix, base_markers)
    node_labels = _expand_markers(base_markers) if full else base_markers
    return graphs, base_markers, node_labels


# =============================================================================
# Allegiance matrices
# =============================================================================

def run_louvain(G, clustering_method, num_iterations=100, resolution=1.0, seed=None):
    """Run community detection ``num_iterations`` times and return all partitions.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.
    clustering_method : str
        ``'louvain'`` (``'leiden'`` needs a networkx backend that provides it).
    num_iterations : int
        Number of runs.
    resolution : float
        Resolution parameter.
    seed : random.Random or int or None
        Random state. With a ``random.Random`` instance the runs differ from
        each other but the whole sequence is reproducible.

    Returns
    -------
    list[list[set]]
        One partition (list of node sets) per run.
    """
    partitions = []

    for _ in range(num_iterations):
        if clustering_method == 'louvain':
            partition = nx.community.louvain_communities(G, weight='weight', resolution=resolution, seed=seed)
        elif clustering_method == 'leiden':
            partition = nx.community.leiden_communities(G, weight='weight', resolution=resolution, seed=seed)
        else:
            raise ValueError(f"Unknown CLUSTERING_METHOD '{clustering_method}'. Expected 'louvain'.")
        partitions.append(partition)

    return partitions


def compute_allegiance_matrix(partitions, marker_list, num_nodes):
    """Allegiance matrix: share of partitions in which two nodes share a community."""
    allegiance_matrix = np.zeros((num_nodes, num_nodes))

    for partition in partitions:
        node_to_community = {}
        for comm_idx, community in enumerate(partition):
            for node in community:
                node_to_community[node] = comm_idx  # Map each marker name to its community index

        for i, marker_i in enumerate(marker_list):
            for j, marker_j in enumerate(marker_list):
                if node_to_community.get(marker_i) == node_to_community.get(marker_j):  
                    allegiance_matrix[i, j] += 1

    allegiance_matrix /= len(partitions)  # Normalize by number of iterations
    
    return allegiance_matrix


def all_allegiance_matrices_for_subject(kinectomes, marker_list, clustering_method, resolution=1.0, seed_key=()):
    """Allegiance matrix of every gait-cycle kinectome of one participant/task.

    Each gait cycle (and direction) gets its own random stream, derived from
    ``LOUVAIN_SEED``, ``seed_key`` (participant, task, kinematic), the cycle
    index and the direction. Results are therefore reproducible and do not
    depend on which other participants are analysed.

    Parameters
    ----------
    kinectomes : list[np.ndarray]
        Gait-cycle kinectomes (after marker exclusion).
    marker_list : list[str]
        Base marker names matching the kinectomes.
    clustering_method : str
        Community detection method (``CLUSTERING_METHOD``).
    resolution : float
        Resolution parameter.
    seed_key : tuple
        Identifies the participant/task/kinematic for the random streams.

    Returns
    -------
    dict[str, list[np.ndarray]]
        ``{'full': [...]}`` for full kinectomes, ``{'AP': [...], 'ML': [...],
        'V': [...]}`` for directional ones; one allegiance matrix per cycle.
    """
    from config import LOUVAIN_ITERATIONS, LOUVAIN_SEED

    def _rng(cycle_idx, direction):
        key = "|".join(str(k) for k in (LOUVAIN_SEED, *seed_key, cycle_idx, direction))
        return random.Random(key)

    # Direction keys from the first kinectome's graph count:
    # 'full' for full (2D) kinectomes, 'AP'/'ML'/'V' for directional (3D) ones.
    if not kinectomes:
        return {}
    n_graphs = len(build_graph(kinectomes[0], marker_list))
    if n_graphs == 1:
        all_allegiance_matrices = {"full": []}
    else:
        all_allegiance_matrices = {"AP": [], "ML": [], "V": []}

    for cycle_idx, kinectome in enumerate(kinectomes):
        graphs = build_graph(kinectome, marker_list)

        if len(graphs) == 1:
            # Single (full) graph: nodes are the expanded per-direction labels.
            G = graphs[0]
            partitions = run_louvain(G, clustering_method, num_iterations=LOUVAIN_ITERATIONS,
                                     resolution=resolution, seed=_rng(cycle_idx, "full"))
            marker_list_exp = expand_marker_list(marker_list)
            allegiance_matrix = compute_allegiance_matrix(partitions, marker_list_exp, num_nodes=G.number_of_nodes())
            all_allegiance_matrices["full"].append(np.array(allegiance_matrix))
        else:
            # Three graphs (AP, ML, V)
            for idx, direction in enumerate(["AP", "ML", "V"]):
                G = graphs[idx]
                partitions = run_louvain(G, clustering_method, num_iterations=LOUVAIN_ITERATIONS,
                                         resolution=resolution, seed=_rng(cycle_idx, direction))
                allegiance_matrix = compute_allegiance_matrix(partitions, marker_list, num_nodes=G.number_of_nodes())
                all_allegiance_matrices[direction].append(np.array(allegiance_matrix))

    return all_allegiance_matrices


def compute_allegiance_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                                marker_list, full, correlation_method, clustering_method, resolution,
                                matched_groups):
    """Average allegiance matrix of every participant (across gait cycles).

    Markers in ``EXCLUDE_MARKERS_BY_TASK`` are removed from the kinectomes
    before community detection.

    Parameters
    ----------
    diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on :
        See :func:`modularity_main`.
    marker_list : list[str]
        Marker names (``MARKER_LIST_AFFECT``).
    full : bool
        Full or directional kinectomes.
    correlation_method : str
        Correlation method of the kinectomes.
    clustering_method : str
        Community detection method.
    resolution : float
        Resolution parameter.
    matched_groups : tuple
        Output of :func:`_matched_groups`.

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: matrix or None}}}}}``.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = matched_groups
    disease_label = _disease_label(diagnosis)

    all_avg_allegiance = _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                       task_names, kinematics_list, full)

    _all_subs = disease_sub_ids + matched_control_sub_ids
    print(f"  modularity_analysis: Louvain on {len(_all_subs)} subjects × gait cycles...")
    for kinematics in kinematics_list:
        for _sub_idx, sub_id in enumerate(_all_subs):
            is_disease = sub_id in disease_sub_ids
            group = disease_label if is_disease else "Control"
            print(f"  [{_sub_idx+1}/{len(_all_subs)}] {sub_id} ({group})", flush=True)

            for tracksys in tracking_systems:
                for task_name in task_names:
                    if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                        continue
                    for run in runs:
                        if sub_id in pd_on:  # measured 'on', but without 'run-on' in the file name
                            run = 'on'
                        elif not is_disease:  # controls have no run
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        if kinectomes is None:
                            continue

                        # Strip excluded markers (e.g. upper limb for dual tasks) BEFORE
                        # community detection, so they never influence the allegiance matrices.
                        # For full kinectomes the matrix is reduced in the expanded label
                        # space, but all_allegiance_matrices_for_subject/build_graph expects
                        # the reduced BASE marker list (it expands internally for 2D full
                        # matrices), so the base list is tracked separately.
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        effective_marker_list = [m for m in marker_list if m not in exclude] if exclude else marker_list
                        if exclude:
                            reduced_kinectomes = []
                            for k in kinectomes:
                                k_reduced, _ = _exclude_markers_full_aware(k, marker_list, exclude, full)
                                reduced_kinectomes.append(k_reduced)
                            kinectomes = reduced_kinectomes

                        allegiance_matrices = all_allegiance_matrices_for_subject(
                            kinectomes, effective_marker_list, clustering_method, resolution,
                            seed_key=(sub_id, task_name, kinematics))

                        # Average allegiance matrix of this participant, per direction
                        for direction in allegiance_matrices.keys():
                            all_avg_allegiance[group][sub_id][task_name][kinematics][direction] = \
                                np.mean(allegiance_matrices[direction], axis=0)

    return all_avg_allegiance


def load_allegiance_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_path, full, correlation_method, clustering_method, resolution=1.0):
    """Load the participants' average allegiance matrices, computing them if needed.

    Allegiance matrices are saved in
    ``result_path/modularity/allegiance_matrices/`` together with the settings
    they were computed with, and recomputed whenever those settings change
    (participants, tasks, excluded markers, ``LOUVAIN_ITERATIONS``,
    ``LOUVAIN_SEED``, ...).

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: matrix or None}}}}}``.
    """
    from config import (EXCLUDE_MARKERS_BY_TASK, GRAPH_WEIGHT_OFFSET, LOUVAIN_ITERATIONS,
                        LOUVAIN_SEED, MATCH_SUBJECTS_ACROSS_TASKS)

    result_folder = Path(result_path) / "modularity" / "allegiance_matrices"
    result_folder.mkdir(parents=True, exist_ok=True)

    # Resolution is in the file name so the values of MODULARITY_RESOLUTION_LIST
    # don't overwrite each other
    avg_save_path = result_folder / f"avg_allegiance_matrices_{'full_' if full else ''}{correlation_method}_{clustering_method}_reso_{resolution}.pkl"

    matched_groups = _matched_groups(diagnosis, task_names)
    task_disease_ids, task_control_ids, _, _ = matched_groups

    # Settings that change the allegiance matrices but are not in the file name
    settings = {
        'format': 3,
        'graph_weight_offset': GRAPH_WEIGHT_OFFSET,
        'task_names': list(task_names),
        'kinematics': list(kinematics_list),
        'tracking_systems': list(tracking_systems),
        'run': list(runs),
        'pd_on': list(pd_on),
        'match_subjects_across_tasks': MATCH_SUBJECTS_ACROSS_TASKS,
        'disease_ids': {t: list(task_disease_ids.get(t, [])) for t in task_names},
        'control_ids': {t: list(task_control_ids.get(t, [])) for t in task_names},
        'marker_list': list(marker_list),
        'excluded_markers': {t: list(EXCLUDE_MARKERS_BY_TASK.get(t, [])) for t in task_names},
        'louvain_iterations': LOUVAIN_ITERATIONS,
        'louvain_seed': LOUVAIN_SEED,
    }

    if avg_save_path.exists():
        with open(avg_save_path, 'rb') as avg_file:
            saved = pickle.load(avg_file)
        saved_settings = saved.get('settings') if isinstance(saved, dict) else None
        if saved_settings == settings:
            return saved['avg']
        if saved_settings is None:
            reason = "saved in an older format"
        else:
            changed = sorted(k for k in set(settings) | set(saved_settings)
                             if settings.get(k) != saved_settings.get(k))
            reason = f"settings changed: {', '.join(changed)}"
        print(f"  Saved allegiance matrices in {avg_save_path.name} are out of date ({reason}) — recomputing.")

    avg_allegiance_matrices = compute_allegiance_matrices(
        diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
        marker_list, full, correlation_method, clustering_method, resolution, matched_groups)

    with open(avg_save_path, "wb") as f:
        pickle.dump({'settings': settings, 'avg': avg_allegiance_matrices}, f)

    return avg_allegiance_matrices


def calculate_avg_allg_mtrx(avg_allegiance_matrices, full):

    """Average the participants' allegiance matrices within each group.

    Parameters
    ----------
    avg_allegiance_matrices : dict
        Output of :func:`load_allegiance_matrices`.
    full : bool
        Full or directional kinectomes.

    Returns
    -------
    dict
        ``{group: {task: {kinematic: {direction: avg_matrix}}}}``.
    """
    group_avg_matrices = {}
    
    # Iterate through each group
    for group, participants in avg_allegiance_matrices.items():
        group_avg_matrices[group] = {}
        
        # Find all unique tasks across all participants
        all_tasks = set()
        for participant_data in participants.values():
            all_tasks.update(participant_data.keys())
        
        # Initialize task dictionaries
        for task in all_tasks:
            group_avg_matrices[group][task] = {}
        
        # Find all unique kinematic types and directions
        all_kinematics = {}
        for participant_id, participant_data in participants.items():
            for task in participant_data:
                if task not in all_kinematics:
                    all_kinematics[task] = {}
                
                for kinematic, direction_data in participant_data[task].items():
                    if kinematic not in all_kinematics[task]:
                        all_kinematics[task][kinematic] = set()
                    
                    all_kinematics[task][kinematic].update(direction_data.keys())

        # Compute averages for each task, kinematic, direction combination
        for task in all_tasks:
            for kinematic in all_kinematics.get(task, {}):
                group_avg_matrices[group][task][kinematic] = {}
                
                if full:
                    # Handle full (e.g. 66x66) matrices — stored under the 'full' key
                    valid_matrices = []
                    
                    for participant_id, participant_data in participants.items():
                        if (task in participant_data and
                            kinematic in participant_data[task] and
                            'full' in participant_data[task][kinematic]):
                            
                            matrix = participant_data[task][kinematic]['full']
                            
                            # Check if matrix is valid (square, non-empty)
                            if (matrix is not None and 
                                hasattr(matrix, 'shape') and 
                                matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and
                                matrix.shape[0] > 0 and
                                not np.isnan(matrix).all()):
                                valid_matrices.append(matrix)
                    
                    # Compute average if we have valid matrices
                    if valid_matrices:
                        avg_matrix = np.nanmean(valid_matrices, axis=0)
                        group_avg_matrices[group][task][kinematic]['full'] = avg_matrix
                
                else:
                    # Directional (n x n) matrices
                    for direction in all_kinematics[task][kinematic]:
                        # Collect matrices for this combination
                        valid_matrices = []
                       
                        for participant_id, participant_data in participants.items():
                            if (task in participant_data and
                                kinematic in participant_data[task] and
                                direction in participant_data[task][kinematic]):
                                # Get the matrix
                                matrix = participant_data[task][kinematic][direction]
                               
                                # Only include non-None matrices with actual content and a valid square shape
                                # (shape varies by task once EXCLUDE_MARKERS_BY_TASK removes markers)
                                if (matrix is not None and 
                                    hasattr(matrix, 'shape') and 
                                    matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and
                                    matrix.shape[0] > 0 and
                                    not np.isnan(matrix).all()):
                                    valid_matrices.append(matrix)
                       
                        # Compute average if we have valid matrices
                        if valid_matrices:
                            avg_matrix = np.nanmean(valid_matrices, axis=0)
                            group_avg_matrices[group][task][kinematic][direction] = avg_matrix
   
    return group_avg_matrices


# =============================================================================
# Communities from allegiance matrices
# =============================================================================

def plot_all_allegiance_matrices_with_communities(allegiance_matrices, group_communities, marker_list, result_base_path, correlation_method, full, resolution=None):
    """Plot every group allegiance matrix, ordered and outlined by community.

    The marker list is reduced per task (``EXCLUDE_MARKERS_BY_TASK``) so the
    labels always match the matrix. ``resolution`` is added to the file-name
    label so the plots of different resolutions don't overwrite each other.
    """
    from config import EXCLUDE_MARKERS_BY_TASK

    for group in allegiance_matrices.keys():
        for task in allegiance_matrices[group].keys():
            exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])
            effective_marker_list = [m for m in marker_list if m not in exclude] if exclude else marker_list
            for kinematic in allegiance_matrices[group][task].keys():
                for direction in allegiance_matrices[group][task][kinematic].keys():
                    matrix = allegiance_matrices[group][task][kinematic][direction]
                    communities = group_communities[group][task][kinematic][direction]
                    if matrix is None or not communities:
                        continue
                    correlation_method_label = (
                        f"{correlation_method}_reso{resolution}" if resolution is not None else correlation_method
                    )
                    plotting.visualise_allegiance_matrix_with_communities(matrix, communities, effective_marker_list, group, task, kinematic, direction, result_base_path, correlation_method_label, full)

def extract_communities_threshold(allegiance_matrix, threshold):
    """Communities = connected components of the allegiance matrix >= threshold.

    Parameters
    ----------
    allegiance_matrix : np.ndarray
        Allegiance matrix.
    threshold : float
        Allegiance threshold (``COMMUNITY_THRESHOLD``).

    Returns
    -------
    list[set[int]]
        Communities as sets of row indices.
    """
    n_nodes = allegiance_matrix.shape[0]
    
    # Create adjacency matrix based on threshold
    adj_matrix = (allegiance_matrix >= threshold).astype(int)
    np.fill_diagonal(adj_matrix, 0)  # Remove self-loops
    
    # Create graph and find connected components
    G = nx.from_numpy_array(adj_matrix)
    communities = list(nx.connected_components(G))
    
    return communities

def calc_subject_communities(avg_subject_allegience_matrices, threshold):
    """Communities of every participant (threshold method), ``{group: {sub_id: {task: {kinematic: {direction: [set]}}}}}``."""
    all_subject_communities = {}

    for group in avg_subject_allegience_matrices.keys():
        all_subject_communities[group] = {}

        for sub_id in avg_subject_allegience_matrices[group].keys():
            all_subject_communities[group][sub_id] = {}

            for task in avg_subject_allegience_matrices[group][sub_id].keys():
                all_subject_communities[group][sub_id][task] = {}

                for kinematics in avg_subject_allegience_matrices[group][sub_id][task].keys():
                    all_subject_communities[group][sub_id][task][kinematics] = {}

                    for direction in avg_subject_allegience_matrices[group][sub_id][task][kinematics].keys():
                        all_subject_communities[group][sub_id][task][kinematics][direction] = {}

                        allegiance_matrix = avg_subject_allegience_matrices[group][sub_id][task][kinematics][direction]

                        if allegiance_matrix is None:
                            continue
                        else:
                            communities = extract_communities_threshold(allegiance_matrix, threshold)
                            all_subject_communities[group][sub_id][task][kinematics][direction] = communities
    
    return all_subject_communities

def calc_group_communities(average_group_allegiance_matrices, threshold):
    """Communities of every group (threshold method), ``{group: {task: {kinematic: {direction: [set]}}}}``."""

    group_communities = {}

    for group in average_group_allegiance_matrices.keys():
        group_communities[group] = {}
    
        for task in average_group_allegiance_matrices[group].keys():
            group_communities[group][task] = {}

            for kinematics in average_group_allegiance_matrices[group][task]:
                group_communities[group][task][kinematics] = {}

                for direction in average_group_allegiance_matrices[group][task][kinematics].keys():
                    group_communities[group][task][kinematics][direction] = {}

                    allegiance_matrix = average_group_allegiance_matrices[group][task][kinematics][direction]
                    communities = extract_communities_threshold(allegiance_matrix, threshold)

                    group_communities[group][task][kinematics][direction] = communities
    
    return group_communities


# =============================================================================
# Modularity Q
# =============================================================================

def calculate_modularity(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_base_path, full,
                         correlation_method, consensus_communities, resolution):
    """Modularity Q of every participant for the literature communities.

    Q is computed (``nx.community.modularity``) on the graph of the
    participant's average kinectome, with ``CONSENSUS_COMMUNITIES`` as the
    partition (excluded markers removed).

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: Q}}}}}`` (Q rounded
        to 2 decimals).
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = _matched_groups(diagnosis, task_names)
    disease_label = _disease_label(diagnosis)

    modularity_scores = _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                      task_names, kinematics_list, full)

    all_sub_ids = disease_sub_ids + matched_control_sub_ids
    n_total = len(all_sub_ids)
    print(f"  modularity_analysis: processing {n_total} subjects...")

    for kinematics in kinematics_list:
        for sub_idx, sub_id in enumerate(all_sub_ids):
            is_disease = sub_id in disease_sub_ids
            group = disease_label if is_disease else "Control"
            print(f"  [{sub_idx+1}/{n_total}] {sub_id} ({group})", flush=True)

            for tracksys in tracking_systems:
                for task_name in task_names:
                    if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                        continue
                    for run in runs:
                        if sub_id in pd_on:
                            run = 'on'
                        elif not is_disease:
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        if kinectomes is None:
                            print(f"    No kinectomes for {sub_id}/{task_name}. Skipping.")
                            continue

                        # Average kinectome (across gait cycles)
                        avg_kinectomes = np.mean(kinectomes, axis=0)

                        # Apply marker exclusion + build graphs (full/directional uniform)
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        graphs, effective_marker_list, _node_labels = _reduce_and_build_graphs(
                            avg_kinectomes, marker_list, exclude, full
                        )

                        # Consensus communities relabelled to match the graph nodes
                        graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, _node_labels)

                        # Modularity per direction
                        modularity_per_subject = []
                        for G in graphs:
                            modularity_per_dir = nx.community.modularity(G, graph_consensus, weight='weight', resolution=resolution)
                            modularity_per_subject.append(np.round(modularity_per_dir, 2))

                        directions = _direction_labels_for_graphs(graphs)
                        for i, direction in enumerate(directions):
                            modularity_scores[group][sub_id][task_name][kinematics][direction] = modularity_per_subject[i]

    return modularity_scores


def calc_modularity_per_subject(subject_communities, marker_list, diagnosis, kinematics_list, task_names, base_path, tracking_systems, runs, pd_on, full, correlation_method, resolution):
    """Modularity Q of every participant for their own communities.

    The partition is the participant's own community structure
    (:func:`calc_subject_communities`: Louvain allegiance, thresholded).

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: Q}}}}}`` (Q rounded
        to 2 decimals).
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = _matched_groups(diagnosis, task_names)
    disease_label = _disease_label(diagnosis)

    modularity_subject_scores = _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                              task_names, kinematics_list, full)

    all_sub_ids = disease_sub_ids + matched_control_sub_ids
    n_total = len(all_sub_ids)
    print(f"  modularity_analysis: processing {n_total} subjects...")

    for kinematics in kinematics_list:
        for sub_idx, sub_id in enumerate(all_sub_ids):
            is_disease = sub_id in disease_sub_ids
            group = disease_label if is_disease else "Control"
            print(f"  [{sub_idx+1}/{n_total}] {sub_id} ({group})", flush=True)

            for tracksys in tracking_systems:
                for task_name in task_names:
                    if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                        continue
                    for run in runs:
                        if sub_id in pd_on:
                            run = 'on'
                        elif not is_disease:
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        if kinectomes is None:
                            print(f"    No kinectomes for {sub_id}/{task_name}. Skipping.")
                            continue

                        # Average kinectome (across gait cycles)
                        avg_kinectomes = np.mean(kinectomes, axis=0)

                        # Strip excluded markers + build graphs (full/directional uniform).
                        # node_labels are the graph-node names, used to map the community
                        # indices back to node names.
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        graphs, effective_marker_list, node_labels = _reduce_and_build_graphs(
                            avg_kinectomes, marker_list, exclude, full
                        )

                        for i, direction in enumerate(subject_communities[group][sub_id][task_name][kinematics].keys()):
                            G = graphs[i]
                            subject_community_structure = subject_communities[group][sub_id][task_name][kinematics][direction]

                            # Participant's community structure with node names
                            mapped_structure = [{node_labels[idx] for idx in community} for community in subject_community_structure]

                            subject_modularity = np.round(nx.community.modularity(G, mapped_structure, weight='weight', resolution=resolution), 2)
                            modularity_subject_scores[group][sub_id][task_name][kinematics][direction] = subject_modularity

    return modularity_subject_scores


def plot_modularity_vs_resolution(q_by_resolution, task_names, kinematics_list, result_base_path, label):
    """
    Plot mean modularity (Q) vs resolution — one figure per task/kinematic, with
    one subplot per direction and one line per group (mean ± SEM).

    Parameters
    ----------
    q_by_resolution : dict
        {resolution: {group: {sub_id: {task: {kinematics: {direction: Q}}}}}}
        i.e. one entry per resolution value tested, each holding the full
        modularity_scores dict returned by calculate_modularity() or
        calc_modularity_per_subject() for that resolution.
    label : str
        'CONSENSUS' or 'LOUVAIN' — used only in the title/filename, to keep the
        two modularity-scoring pathways in separate files.
    """
    resolutions = sorted(q_by_resolution.keys())
    if not resolutions:
        return

    groups = list(q_by_resolution[resolutions[0]].keys())

    # Derive directions from the data: 'full' for full kinectomes, AP/ML/V otherwise.
    directions = None
    for _res in resolutions:
        for _grp in q_by_resolution[_res].values():
            for _sub in _grp.values():
                for _taskd in _sub.values():
                    for _kind in _taskd.values():
                        if isinstance(_kind, dict) and _kind:
                            directions = list(_kind.keys())
                            break
                    if directions: break
                if directions: break
            if directions: break
        if directions: break
    if not directions:
        directions = ["AP", "ML", "V"]
    n_dir = len(directions)

    result_folder = Path(result_base_path) / "modularity"
    result_folder.mkdir(parents=True, exist_ok=True)

    for task in task_names:
        for kinematics in kinematics_list:
            fig, axes = plt.subplots(1, n_dir, figsize=(6 * n_dir, 5), squeeze=False)
            axes = axes[0]
            any_data = False

            for ax, direction in zip(axes, directions):
                for group in groups:
                    color = 'tab:blue' if group == 'Control' else 'tab:red'
                    xs, means, sems = [], [], []
                    for resolution in resolutions:
                        vals = []
                        subs = q_by_resolution[resolution].get(group, {})
                        for sub_id in subs:
                            q = subs[sub_id].get(task, {}).get(kinematics, {}).get(direction)
                            if q is not None:
                                vals.append(q)
                        if vals:
                            xs.append(resolution)
                            means.append(np.mean(vals))
                            sems.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
                    if xs:
                        any_data = True
                        ax.errorbar(xs, means, yerr=sems, marker='o', label=group, color=color, capsize=3)

                ax.set_title(f'{task} - {direction}')
                ax.set_xlabel('Resolution')
                ax.set_ylabel('Modularity (Q)')
                ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
                ax.legend()
                ax.grid(alpha=0.3)

            if not any_data:
                plt.close(fig)
                continue

            fig.suptitle(f'Modularity vs Resolution ({label} communities) — {task} ({kinematics})',
                         fontsize=14, fontweight='bold')
            plt.tight_layout()

            save_path = result_folder / f"modularity_vs_resolution_{label}_{task}_{kinematics}.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved: {save_path}")


def save_modularity_scores(q_by_resolution, result_base_path, label):
    """Save every participant's modularity Q as a long-format CSV.

    Parameters
    ----------
    q_by_resolution : dict
        ``{resolution: {group: {sub_id: {task: {kinematic: {direction: Q}}}}}}``.
    result_base_path : str or Path
        Results folder; the file is ``modularity/modularity_scores_<label>.csv``.
    label : str
        ``'CONSENSUS'`` or ``'LOUVAIN'``.
    """
    rows = []
    for resolution, scores in q_by_resolution.items():
        for group, subjects in scores.items():
            for sub_id, tasks in subjects.items():
                for task, kins in tasks.items():
                    for kinematics, dirs in kins.items():
                        for direction, q in dirs.items():
                            if q is not None:
                                rows.append({'resolution': resolution, 'group': group, 'subject': sub_id,
                                             'task': task, 'kinematics': kinematics,
                                             'direction': direction, 'Q': float(q)})
    if rows:
        save_path = Path(result_base_path) / "modularity" / f"modularity_scores_{label}.csv"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(save_path, index=False)
        print(f"  Saved: {save_path}")


# =============================================================================
# Intra-community strength
# =============================================================================

def calculate_intra_community_strength_per_community(G, communities):
    """Mean edge weight within each community.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.
    communities : list[set]
        Communities (sets of node names).

    Returns
    -------
    list[float]
        One value per community (0 for a community without internal edges).
    """
    # Create node to community mapping
    node_to_community = {}
    for i, community in enumerate(communities):
        for node in community:
            node_to_community[node] = i

    # Initialize lists for each community's intra-weights
    community_weights = [[] for _ in range(len(communities))]

    for edge in G.edges(data=True):
        node1, node2, data = edge
        weight = abs(data['weight'])  # Use absolute correlation strength

        comm1 = node_to_community.get(node1, -1)
        comm2 = node_to_community.get(node2, -1)

        # Only count intra-community connections
        if comm1 == comm2 and comm1 != -1:
            community_weights[comm1].append(weight)

    # Calculate mean strength for each community
    community_strengths = []
    for weights in community_weights:
        if weights:
            community_strengths.append(np.mean(weights))
        else:
            community_strengths.append(0)

    return community_strengths


def calculate_community_strength_metrics(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_base_path, full,
                                         correlation_method, consensus_communities, resolution):
    """Intra-community strength of every participant for the literature communities.

    Every participant is scored against the same partition,
    ``CONSENSUS_COMMUNITIES`` (excluded markers removed), on the graph of
    their average kinectome. Because the partition is fixed, the values do
    not depend on ``resolution``.

    Returns
    -------
    dict
        ``{'intra_community_strength': {group: {sub_id: {task: {kinematic:
        {direction: [strength per community]}}}}}}``.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = _matched_groups(diagnosis, task_names)
    disease_label = _disease_label(diagnosis)

    metrics = {'intra_community_strength': _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                                         task_names, kinematics_list, full)}

    _csm_ids = disease_sub_ids + matched_control_sub_ids
    print(f"  calculate_community_strength_metrics: processing {len(_csm_ids)} subjects...")
    for kinematics in kinematics_list:
        for _csm_idx, sub_id in enumerate(_csm_ids):
            is_disease = sub_id in disease_sub_ids
            group = disease_label if is_disease else "Control"
            print(f"  [{_csm_idx+1}/{len(_csm_ids)}] {sub_id} ({group})", flush=True)

            for tracksys in tracking_systems:
                for task_name in task_names:
                    if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                        continue
                    for run in runs:
                        if sub_id in pd_on:
                            run = 'on'
                        elif not is_disease:
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        if kinectomes is None:
                            continue

                        # Average kinectome (across gait cycles)
                        avg_kinectomes = np.mean(kinectomes, axis=0)

                        # Strip excluded markers + build graphs (full/directional uniform)
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        graphs, effective_marker_list, _node_labels = _reduce_and_build_graphs(
                            avg_kinectomes, marker_list, exclude, full
                        )

                        # Consensus communities relabelled to match the graph nodes
                        graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, _node_labels)

                        directions = _direction_labels_for_graphs(graphs)
                        for i, direction in enumerate(directions):
                            intra_strength = calculate_intra_community_strength_per_community(graphs[i], graph_consensus)
                            metrics['intra_community_strength'][group][sub_id][task_name][kinematics][direction] = np.round(intra_strength, 4)

    return metrics


def align_communities_across_groups(reference_communities, other_communities):
    """
    Align two independently-Louvain-detected community structures so that the
    same index in both refers to the best-corresponding (most similar) grouping,
    rather than whatever order each group's own Louvain run happened to produce.

    Without this, "community 0" for one group and "community 0" for the other
    are not guaranteed to contain the same (or even similar) markers — comparing
    them directly conflates two unrelated groupings under the same label.

    Parameters
    ----------
    reference_communities : list[set]
        Community structure to use as the reference ordering (e.g. Control's).
        Sorted largest-first internally for a stable, reproducible ordering.
    other_communities : list[set]
        Community structure to align to the reference (e.g. the disease group's).

    Returns
    -------
    aligned_reference, aligned_other : list[set], list[set]
        Same-length lists where index i is the best-matched pair. A reference
        community with no good match in `other` (or vice versa) is paired with
        an empty set at that index, rather than force-matching unrelated groups.
    valid_mask : list[bool]
        True at index i only when BOTH aligned_reference[i] and aligned_other[i]
        are real (non-empty) communities — i.e. a genuine two-sided match.
        False marks a one-sided padding slot (a community that exists in only
        one group, with no counterpart in the other). Callers should EXCLUDE
        False slots from any between-group comparison: comparing a group's
        real distribution against the other group's empty-placeholder "0 for
        every subject" is not a biological finding, it's an artifact of the
        two groups having different numbers/compositions of communities.
    """
    ref_sorted = sorted(reference_communities, key=len, reverse=True)
    used = set()
    aligned_other = []

    for ref_comm in ref_sorted:
        best_j, best_score = None, -1
        for j, comm in enumerate(other_communities):
            if j in used:
                continue
            score = jaccard_complete_communities(ref_comm, comm)
            if score > best_score:
                best_score, best_j = score, j
        if best_j is not None and best_score > 0:
            aligned_other.append(other_communities[best_j])
            used.add(best_j)
        else:
            aligned_other.append(set())  # no overlapping community found in `other`

    # Any of `other`'s communities that never matched anything get appended as
    # new trailing indices, with the reference padded by an empty set there
    leftovers = [c for j, c in enumerate(other_communities) if j not in used]
    aligned_reference = list(ref_sorted) + [set() for _ in leftovers]
    aligned_other = aligned_other + leftovers

    valid_mask = [bool(r) and bool(o) for r, o in zip(aligned_reference, aligned_other)]

    return aligned_reference, aligned_other, valid_mask


def calculate_community_strength_metrics_own(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_base_path, full,
                                             correlation_method, group_communities, resolution):
    """Intra-community strength of every participant for their group's own communities.

    Each participant is scored against their OWN group's communities
    (:func:`calc_group_communities` at this resolution), so the values depend
    on ``resolution``.

    The two groups' communities are detected independently, so "community 0"
    is not automatically the same set of markers in both. Before scoring, the
    clinical group's communities are aligned to the controls' by best Jaccard
    match (:func:`align_communities_across_groups`); a community without a
    counterpart in the other group is left out of the comparison.

    Returns
    -------
    metrics : dict
        ``{'intra_community_strength': {group: {sub_id: {task: {kinematic:
        {direction: [strength per community]}}}}}}``.
    community_sizes : dict
        ``{task: {direction: [(control_size, disease_size), ...]}}`` of the
        matched communities.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = _matched_groups(diagnosis, task_names)

    # Align each group's independently detected communities to the controls'
    # ordering (controls are the reference; sorted largest-first)
    disease_group_label = _disease_label(diagnosis)
    aligned_group_communities = {"Control": {}, disease_group_label: {}}
    # (control_size, disease_size) per matched community, so the plot can mark
    # genuine singletons (strength 0 by definition)
    community_sizes = {}
    for task in task_names:
        aligned_group_communities["Control"][task] = {}
        aligned_group_communities[disease_group_label][task] = {}
        community_sizes[task] = {}
        for kinematics in kinematics_list:
            aligned_group_communities["Control"][task][kinematics] = {}
            aligned_group_communities[disease_group_label][task][kinematics] = {}
            for direction in (['full'] if full else ["AP", "ML", "V"]):
                control_comms = group_communities.get("Control", {}).get(task, {}).get(kinematics, {}).get(direction)
                disease_comms = group_communities.get(disease_group_label, {}).get(task, {}).get(kinematics, {}).get(direction)
                if not control_comms or not disease_comms:
                    aligned_group_communities["Control"][task][kinematics][direction] = control_comms
                    aligned_group_communities[disease_group_label][task][kinematics][direction] = disease_comms
                    continue
                aligned_ref, aligned_dis, valid_mask = align_communities_across_groups(control_comms, disease_comms)
                # Drop one-sided slots (a community without a counterpart in the
                # other group) instead of comparing real values against zeros
                n_dropped = sum(1 for v in valid_mask if not v)
                if n_dropped:
                    print(f"    [{task}/{kinematics}/{direction}] dropped {n_dropped} community(ies) "
                          f"with no counterpart in the other group (one-sided match)")
                kept_ref = [c for c, v in zip(aligned_ref, valid_mask) if v]
                kept_dis = [c for c, v in zip(aligned_dis, valid_mask) if v]
                aligned_group_communities["Control"][task][kinematics][direction] = kept_ref
                aligned_group_communities[disease_group_label][task][kinematics][direction] = kept_dis
                # Keyed by direction only (one kinematic signal in practice),
                # matching the subplots of create_community_strength_plot
                community_sizes[task][direction] = [(len(r), len(d)) for r, d in zip(kept_ref, kept_dis)]

    metrics = {'intra_community_strength': _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                                         task_names, kinematics_list, full)}

    _csm_ids = disease_sub_ids + matched_control_sub_ids
    print(f"  calculate_community_strength_metrics_own: processing {len(_csm_ids)} subjects...")
    for kinematics in kinematics_list:
        for _csm_idx, sub_id in enumerate(_csm_ids):
            is_disease = sub_id in disease_sub_ids
            group = disease_group_label if is_disease else "Control"
            print(f"  [{_csm_idx+1}/{len(_csm_ids)}] {sub_id} ({group})", flush=True)

            for tracksys in tracking_systems:
                for task_name in task_names:
                    if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                        continue
                    for run in runs:
                        if sub_id in pd_on:
                            run = 'on'
                        elif not is_disease:
                            run = None

                        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)

                        if kinectomes is None:
                            continue

                        # Average kinectome (across gait cycles)
                        avg_kinectomes = np.mean(kinectomes, axis=0)

                        # Strip excluded markers + build graphs (full/directional uniform)
                        exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                        graphs, effective_marker_list, node_labels = _reduce_and_build_graphs(
                            avg_kinectomes, marker_list, exclude, full
                        )

                        # Score against this participant's group communities
                        # (indices into node_labels -> node names)
                        directions = _direction_labels_for_graphs(graphs)
                        for i, direction in enumerate(directions):
                            own_structure = aligned_group_communities.get(group, {}).get(task_name, {}).get(kinematics, {}).get(direction)
                            if not own_structure:
                                continue
                            own_communities = [{node_labels[idx] for idx in community} for community in own_structure]

                            intra_strength = calculate_intra_community_strength_per_community(graphs[i], own_communities)
                            metrics['intra_community_strength'][group][sub_id][task_name][kinematics][direction] = np.round(intra_strength, 4)

    return metrics, community_sizes


# =============================================================================
# Group comparison of intra-community strength
# =============================================================================

def _correct(p_values, correction_method):
    """Multiple-comparison correction; returns (rejected, p_corrected)."""
    if correction_method == 'none':
        return [p < 0.05 for p in p_values], list(p_values)
    rejected, p_corrected, _, _ = multipletests(p_values, alpha=0.05, method=correction_method)
    return rejected, p_corrected


def stats_to_csv(stats_results, save_path, correction_method, **extra_columns):
    """Save a ``{task: {direction: {community: result}}}`` table as CSV.

    Parameters
    ----------
    stats_results : dict
        Output of :func:`perform_statistical_tests` (or one threshold of
        :func:`perform_threshold_statistics`).
    save_path : str or Path
        CSV file.
    correction_method : str
        Correction method, written into every row.
    **extra_columns :
        Constant columns added to every row (e.g. ``resolution=1.0``).
    """
    rows = []
    for task, dirs in stats_results.items():
        for direction, comms in dirs.items():
            for community, result in comms.items():
                row = {**extra_columns, 'task': task, 'direction': direction, 'community': community}
                row.update({k: v for k, v in result.items() if k != 'groups'})
                row['correction_method'] = correction_method
                rows.append(row)
    if rows:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(save_path, index=False)


def analyze_community_strength_data(metrics_dict, resolution, save_path=None, correction_method='fdr_bh', community_sizes=None):
    """Compare intra-community strength between the groups, plot and save the results.

    Parameters
    ----------
    metrics_dict : dict
        ``{group: {subject: {task: {kinematics: {direction: [strength per community]}}}}}``.
    resolution : float
        Resolution parameter (for titles and the CSV).
    save_path : str or Path, optional
        Figure path; the test results are saved next to it as ``.csv``.
    correction_method : str
        Multiple-comparison correction (``MODULARITY_CORRECTION_METHOD``).
    community_sizes : dict, optional
        ``{task: {direction: [(control_size, disease_size), ...]}}`` (own
        communities only); marks genuine singletons in the plot.

    Returns
    -------
    df : pd.DataFrame
        All values in long format.
    stats_results : dict
        ``{task: {direction: {community: result}}}``.
    """
    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS

    df = convert_to_dataframe(metrics_dict)
    stats_results = perform_statistical_tests(df, correction_method, REMOVE_OUTLIERS, OUTLIER_IQR_K)
    create_community_strength_plot(df, stats_results, resolution, save_path, community_sizes)
    if save_path:
        stats_to_csv(stats_results, Path(save_path).with_suffix('.csv'), correction_method,
                     resolution=resolution)
    return df, stats_results


def convert_to_dataframe(metrics_dict):
    """Nested metrics dict -> long DataFrame (one row per participant and community)."""
    
    data_rows = []
    
    for group, subjects in metrics_dict.items():
        for subject_id, tasks in subjects.items():
            for task, kinematics_dict in tasks.items():
                for kinematics, directions in kinematics_dict.items():
                    for direction, community_values in directions.items():
                        if community_values is not None:
                            # Handle both array and list inputs
                            if hasattr(community_values, '__len__'):
                                for community_idx, value in enumerate(community_values):
                                    if value is not None:
                                        data_rows.append({
                                            'group': group,
                                            'subject_id': subject_id,
                                            'task': task,
                                            'kinematics': kinematics,
                                            'direction': direction,
                                            'community': f'Community_{community_idx + 1}',
                                            'community_idx': community_idx,
                                            'strength': float(value)
                                        })
    
    return pd.DataFrame(data_rows)


def perform_statistical_tests(df, correction_method='fdr_bh', remove_outliers=True, outlier_k=1.5):
    """Mann-Whitney U test between the groups for each task, direction and community.

    Outliers are removed within each group first (``remove_outliers``,
    ``outlier_k``). The p-values of all tests are corrected together
    (``correction_method``: any ``statsmodels`` ``multipletests`` method, or
    ``'none'``). Effect size: Cohen's d (pooled SD).

    Returns
    -------
    dict
        ``{task: {direction: {community: {'statistic', 'p_value',
        'p_corrected', 'significant', group means/SDs/n, 'cohens_d'}}}}``.
    """
    
    if df.empty:
        return {}
    
    # Get unique conditions
    tasks = df['task'].unique()
    directions = df['direction'].unique()
    communities = df['community'].unique()
    groups = df['group'].unique()
    
    if len(groups) != 2:
        print(f"Warning: Expected 2 groups, found {len(groups)}: {groups}")
        return {}
    
    group1, group2 = groups
    
    results = {}
    all_p_values = []
    comparison_info = []
    
    for task in tasks:
        results[task] = {}
        for direction in directions:
            results[task][direction] = {}
            for community in communities:
                # Filter data for this specific condition
                mask = (df['task'] == task) & (df['direction'] == direction) & (df['community'] == community)
                condition_data = df[mask]
                
                if condition_data.empty:
                    continue
                
                # Split by group
                group1_data = condition_data[condition_data['group'] == group1]['strength'].values
                group2_data = condition_data[condition_data['group'] == group2]['strength'].values

                # Outliers within each group
                n_out1 = n_out2 = 0
                if remove_outliers:
                    keep1, keep2 = iqr_keep_mask(group1_data, outlier_k), iqr_keep_mask(group2_data, outlier_k)
                    n_out1, n_out2 = int((~keep1).sum()), int((~keep2).sum())
                    group1_data, group2_data = group1_data[keep1], group2_data[keep2]

                if len(group1_data) > 0 and len(group2_data) > 0:
                    # Perform Mann-Whitney U test
                    try:
                        statistic, p_value = stats.mannwhitneyu(
                            group1_data, group2_data, alternative='two-sided'
                        )
                        
                        # Calculate effect size (Cohen's d approximation)
                        pooled_std = np.sqrt((np.var(group1_data) + np.var(group2_data)) / 2)
                        if pooled_std > 0:
                            cohens_d = (np.mean(group1_data) - np.mean(group2_data)) / pooled_std
                        else:
                            cohens_d = 0
                        
                        results[task][direction][community] = {
                            'statistic': statistic,
                            'p_value': p_value,
                            f'{group1}_mean': np.mean(group1_data),
                            f'{group1}_std': np.std(group1_data),
                            f'{group1}_n': len(group1_data),
                            f'{group2}_mean': np.mean(group2_data),
                            f'{group2}_std': np.std(group2_data),
                            f'{group2}_n': len(group2_data),
                            f'{group1}_n_outliers': n_out1,
                            f'{group2}_n_outliers': n_out2,
                            'cohens_d': cohens_d,
                            'groups': (group1, group2)
                        }
                        
                        all_p_values.append(p_value)
                        comparison_info.append({
                            'task': task,
                            'direction': direction,
                            'community': community
                        })
                        
                    except Exception as e:
                        print(f"Statistical test failed for {task}-{direction}-{community}: {e}")
    
    # Multiple comparison correction
    if all_p_values:
        rejected, p_corrected = _correct(all_p_values, correction_method)
        
        # Update results with corrected p-values
        for i, (p_corr, is_significant) in enumerate(zip(p_corrected, rejected)):
            info = comparison_info[i]
            task, direction, community = info['task'], info['direction'], info['community']
            results[task][direction][community]['p_corrected'] = p_corr
            results[task][direction][community]['significant'] = is_significant
    
    return results

def create_community_strength_plot(df, stats_results, resolution, save_path=None, community_sizes=None):
    """Create the community strength visualization.

    community_sizes, if given: {task: {direction: [(control_size, disease_size), ...]}}
    indexed by the same 0-based community_idx stored in df — used to label a
    community's x-tick when one side is a genuine singleton (size 1), so a 0
    value there reads as "mathematically expected" rather than "unexplained".
    """
    
    if df.empty:
        print("No data to plot")
        return None
    
    # Get unique values
    tasks = sorted(df['task'].unique())
    directions = ['full', 'AP', 'ML', 'V']  # Fixed order (full for full kinectomes)
    groups = sorted(df['group'].unique())
    
    # Filter directions that exist in data
    existing_directions = [d for d in directions if d in df['direction'].unique()]
    
    if len(existing_directions) == 0:
        print("No valid directions found in data")
        return None
    
    # Create figure
    fig, axes = plt.subplots(len(tasks), len(existing_directions), 
                            figsize=(5 * len(existing_directions), 4 * len(tasks)),
                            squeeze=False)
    # squeeze=False guarantees axes is always a 2D array (handles single
    # task/direction, e.g. the single 'full' direction case).
    
    # Color scheme
    group_colors = _group_colors(groups)
    
    fig.suptitle(f'Intra-Community Strength Analysis (Resolution = {resolution})', 
                 fontsize=16, fontweight='bold')
    
    for task_idx, task in enumerate(tasks):
        for dir_idx, direction in enumerate(existing_directions):
            ax = axes[task_idx, dir_idx]
            
            # Filter data for this subplot
            subset = df[(df['task'] == task) & (df['direction'] == direction)]
            
            if subset.empty:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task} - {direction}')
                continue
            
            # Filter out communities where every value (both groups) is exactly 0.
            # These are singleton communities (a single marker on its own) — they
            # have no possible intra-community edges, so their "strength" is always
            # trivially 0 for every subject. That's mathematically correct, not
            # missing data, but it clutters the plot with an uninformative flat box.
            _all_communities = sorted(subset['community'].unique())
            _informative_communities = [
                c for c in _all_communities
                if not np.allclose(subset[subset['community'] == c]['strength'].values, 0)
            ]
            n_dropped = len(_all_communities) - len(_informative_communities)
            subset = subset[subset['community'].isin(_informative_communities)]

            if subset.empty:
                ax.text(0.5, 0.5, 'All communities are singletons\n(no intra-community edges)',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task} - {direction}')
                continue

            # Create boxplot
            communities = sorted(subset['community'].unique())
            positions = []
            data_for_box = []
            colors_for_box = []
            
            pos_offset = 0
            for comm_idx, community in enumerate(communities):
                for group_idx, group in enumerate(groups):
                    group_data = subset[(subset['community'] == community) & 
                                      (subset['group'] == group)]['strength'].values
                    
                    if len(group_data) > 0:
                        data_for_box.append(group_data)
                        positions.append(pos_offset + group_idx * 0.4)
                        colors_for_box.append(group_colors.get(group, f'C{group_idx}'))
                
                pos_offset += 1.2  # Space between communities
            
            if data_for_box:
                bp = ax.boxplot(data_for_box, positions=positions, patch_artist=True,
                               widths=0.3, showfliers=True)
                
                # Color the boxes
                for patch, color in zip(bp['boxes'], colors_for_box):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
            
            # Add significance markers — star and p-value combined into a single
            # compact text element (rather than two separately-placed pieces) so
            # they can't visually collide with each other
            y_max = ax.get_ylim()[1]
            y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
            
            n_sig_shown = 0
            for comm_idx, community in enumerate(communities):
                if (task in stats_results and direction in stats_results[task] and 
                    community in stats_results[task][direction]):
                    
                    result = stats_results[task][direction][community]
                    if result.get('significant', False):
                        x_pos = comm_idx * 1.2 + 0.2  # Center between the two group positions
                        label_y = y_max + 0.06 * y_range

                        p_val = result['p_corrected']
                        p_text = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'

                        ax.text(x_pos, label_y, f'* {p_text}', ha='center', va='bottom',
                               fontsize=9, fontweight='bold', color='red')
                        n_sig_shown += 1
            
            # Give the annotations room so they don't collide with the subplot title
            if n_sig_shown > 0:
                ax.set_ylim(top=y_max + 0.22 * y_range)
            
            # Customize subplot
            ax.set_title(f'{task} - {direction}'
                         + (f'  ({n_dropped} singleton community skipped)' if n_dropped == 1
                            else f'  ({n_dropped} singleton communities skipped)' if n_dropped > 1
                            else ''),
                         pad=16 if n_sig_shown > 0 else 6, fontsize=11)
            ax.set_ylabel('Intra-Community Strength')
            ax.grid(True, alpha=0.3)
            
            # Set x-axis labels — annotate singleton sides using community_sizes
            # (Louvain/"own" path only) so a 0 there reads as expected, not a bug
            community_labels = []
            for i, community in enumerate(communities):
                label = f'C{i+1}'
                if community_sizes is not None:
                    idx_vals = subset[subset['community'] == community]['community_idx'].values
                    if len(idx_vals) > 0:
                        orig_idx = int(idx_vals[0])
                        sizes_for_dir = community_sizes.get(task, {}).get(direction, [])
                        if 0 <= orig_idx < len(sizes_for_dir):
                            control_size, disease_size = sizes_for_dir[orig_idx]
                            singleton_note = []
                            if control_size == 1:
                                singleton_note.append('Ctrl')
                            if disease_size == 1:
                                singleton_note.append(list(groups)[1] if len(groups) > 1 and groups[0] == 'Control' else 'PD')
                            if singleton_note:
                                label += f"\n({'+'.join(singleton_note)} singleton)"
                community_labels.append(label)
            ax.set_xticks([i * 1.2 + 0.2 for i in range(len(communities))])
            ax.set_xticklabels(community_labels, fontsize=8)
            
            # Add legend only to the first subplot
            if task_idx == 0 and dir_idx == 0:
                legend_elements = [plt.Rectangle((0,0),1,1, facecolor=group_colors.get(group, f'C{i}'), 
                                                alpha=0.7, label=group) 
                                 for i, group in enumerate(groups)]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.close(fig)


# =============================================================================
# Threshold analysis (literature communities)
# =============================================================================

def analyze_threshold_ratios(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                             base_path, marker_list, full, correlation_method, consensus_communities,
                             threshold_list):
    """Share of intra-community edges above each threshold, per literature community.

    For every participant (average kinectome graph) and every value in
    ``threshold_list``, the share of edges within each community of
    ``CONSENSUS_COMMUNITIES`` whose weight (r + ``GRAPH_WEIGHT_OFFSET``) is
    >= the threshold.

    Returns
    -------
    dict
        ``{threshold: {group: {sub_id: {task: {kinematic: {direction:
        np.array(share per community)}}}}}}``.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    task_disease_ids, task_control_ids, disease_sub_ids, matched_control_sub_ids = _matched_groups(diagnosis, task_names)
    disease_label = _disease_label(diagnosis)
    print(f"  analyze_threshold_ratios: {len(disease_sub_ids)} disease, {len(matched_control_sub_ids)} controls")

    def calculate_community_threshold_ratios(G, communities, threshold):
        """Share of intra-community edges with weight >= threshold, per community."""
        node_to_community = {}
        for i, community in enumerate(communities):
            for node in community:
                node_to_community[node] = i

        community_ratios = []

        for comm_idx in range(len(communities)):
            above_threshold = 0
            total_edges = 0

            for edge in G.edges(data=True):
                node1, node2, data = edge
                comm1 = node_to_community.get(node1, -1)
                comm2 = node_to_community.get(node2, -1)

                # Only count intra-community edges
                if comm1 == comm2 == comm_idx:
                    total_edges += 1
                    if abs(data['weight']) >= threshold:
                        above_threshold += 1

            ratio = above_threshold / total_edges if total_edges > 0 else 0
            community_ratios.append(ratio)

        return community_ratios

    # Results for all thresholds
    all_results = {}

    for threshold in threshold_list:
        print(f"Processing threshold: {threshold}")

        metrics = _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                task_names, kinematics_list, full)

        for kinematics in kinematics_list:
            for sub_id in disease_sub_ids + matched_control_sub_ids:
                is_disease = sub_id in disease_sub_ids
                group = disease_label if is_disease else "Control"

                for tracksys in tracking_systems:
                    for task_name in task_names:
                        if not _in_task_group(sub_id, task_name, is_disease, task_disease_ids, task_control_ids):
                            continue
                        for run in runs:
                            if sub_id in pd_on:
                                run = 'on'
                            elif not is_disease:
                                run = None

                            kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, run, kinematics, full, correlation_method)
                            if kinectomes is None:
                                print(f"    No kinectomes: {sub_id}/{task_name}/run={run}")
                                continue

                            # Average kinectome (across gait cycles)
                            avg_kinectomes = np.mean(kinectomes, axis=0)

                            # Strip excluded markers + build graphs (full/directional uniform)
                            exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                            graphs, effective_marker_list, _node_labels = _reduce_and_build_graphs(
                                avg_kinectomes, marker_list, exclude, full
                            )

                            # Consensus communities relabelled to match the graph nodes
                            graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, _node_labels)

                            directions = _direction_labels_for_graphs(graphs)
                            for i, direction in enumerate(directions):
                                ratios = calculate_community_threshold_ratios(graphs[i], graph_consensus, threshold)
                                metrics[group][sub_id][task_name][kinematics][direction] = np.array(ratios)

        all_results[threshold] = metrics

    return all_results


def perform_threshold_statistics(all_results, correction_method='fdr_bh', remove_outliers=True, outlier_k=1.5):
    """Mann-Whitney U test between the groups for every threshold, task, direction and community.

    Outliers are removed within each group first (``remove_outliers``,
    ``outlier_k``). The p-values are corrected within each threshold, task and direction
    (``correction_method``: any ``statsmodels`` ``multipletests`` method, or
    ``'none'``).

    Returns
    -------
    dict
        ``{threshold: {task: {direction: {community: result}}}}``.
    """
    
    stats_results = {}
    
    for threshold, metrics in all_results.items():
        # Convert to DataFrame
        df = convert_to_dataframe(metrics)
        
        # Perform tests
        results = {}
        
        tasks = df['task'].unique()
        directions = df['direction'].unique()
        communities = df['community'].unique()
        groups = df['group'].unique()
        
        if len(groups) != 2:
            continue
        
        group1, group2 = groups
        
        for task in tasks:
            results[task] = {}
            for direction in directions:
                results[task][direction] = {}
                
                # Collect p-values for this specific task-direction combination
                task_dir_p_values = []
                task_dir_results = []
                
                for community in communities:
                    mask = (df['task'] == task) & (df['direction'] == direction) & (df['community'] == community)
                    condition_data = df[mask]
                    
                    if condition_data.empty:
                        continue
                    
                    group1_data = condition_data[condition_data['group'] == group1]['strength'].values
                    group2_data = condition_data[condition_data['group'] == group2]['strength'].values

                    # Outliers within each group
                    n_out1 = n_out2 = 0
                    if remove_outliers:
                        keep1, keep2 = iqr_keep_mask(group1_data, outlier_k), iqr_keep_mask(group2_data, outlier_k)
                        n_out1, n_out2 = int((~keep1).sum()), int((~keep2).sum())
                        group1_data, group2_data = group1_data[keep1], group2_data[keep2]

                    if len(group1_data) > 0 and len(group2_data) > 0:
                        statistic, p_value = stats.mannwhitneyu(group1_data, group2_data, alternative='two-sided')

                        result = {
                            'p_value': p_value,
                            f'{group1}_mean': np.mean(group1_data),
                            f'{group1}_std': np.std(group1_data),
                            f'{group1}_n': len(group1_data),
                            f'{group1}_n_outliers': n_out1,
                            f'{group2}_mean': np.mean(group2_data),
                            f'{group2}_std': np.std(group2_data),
                            f'{group2}_n': len(group2_data),
                            f'{group2}_n_outliers': n_out2,
                            'groups': (group1, group2),
                            'community': community
                        }
                        
                        task_dir_p_values.append(p_value)
                        task_dir_results.append(result)
                
                # Correction within this task-direction combination only
                if task_dir_p_values:
                    rejected, p_corrected = _correct(task_dir_p_values, correction_method)
                    
                    # Store corrected results
                    for i, result in enumerate(task_dir_results):
                        community = result['community']
                        result['p_corrected'] = p_corrected[i]
                        result['significant'] = rejected[i]
                        # Remove the temporary community key
                        del result['community']
                        results[task][direction][community] = result
        
        stats_results[threshold] = results
    
    return stats_results

def convert_to_dataframe_threshold(metrics):
    """Threshold metrics -> long DataFrame (used by :func:`plot_threshold_results`)."""
    data_rows = []
    
    for group, subjects in metrics.items():
        for subject_id, tasks in subjects.items():
            for task, kinematics_dict in tasks.items():
                for kinematics, directions in kinematics_dict.items():
                    for direction, community_values in directions.items():
                        if community_values is not None:
                            for community_idx, value in enumerate(community_values):
                                if value is not None:
                                    data_rows.append({
                                        'group': group,
                                        'subject_id': subject_id,
                                        'task': task,
                                        'direction': direction,
                                        'community': f'Community_{community_idx + 1}',
                                        'strength': float(value)
                                    })
    
    return pd.DataFrame(data_rows)

def plot_threshold_results(all_results, stats_results, save_dir):
    """One figure per threshold: threshold ratio per community and group, with significance."""
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    for threshold, metrics in all_results.items():
        df = convert_to_dataframe_threshold(metrics)
        
        if df.empty:
            continue
        
        # Create plot
        tasks = sorted(df['task'].unique())
        directions = ['full', 'AP', 'ML', 'V']
        existing_directions = [d for d in directions if d in df['direction'].unique()]
        
        fig, axes = plt.subplots(len(tasks), len(existing_directions), 
                                figsize=(5 * len(existing_directions), 4 * len(tasks)),
                                squeeze=False)
        # squeeze=False guarantees axes is always a 2D array, so indexing
        # axes[task_idx, dir_idx] works even for a single task/direction (full).
        
        groups = sorted(df['group'].unique())
        group_colors = _group_colors(groups)
        
        fig.suptitle(f'Community Threshold Ratio Analysis (Threshold = {threshold})', 
                     fontsize=16, fontweight='bold')
        
        for task_idx, task in enumerate(tasks):
            for dir_idx, direction in enumerate(existing_directions):
                ax = axes[task_idx, dir_idx]
                
                subset = df[(df['task'] == task) & (df['direction'] == direction)]
                
                if subset.empty:
                    ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{task} - {direction}')
                    continue
                
                communities = sorted(subset['community'].unique())
                positions = []
                data_for_box = []
                colors_for_box = []
                
                pos_offset = 0
                for comm_idx, community in enumerate(communities):
                    for group_idx, group in enumerate(groups):
                        group_data = subset[(subset['community'] == community) & 
                                          (subset['group'] == group)]['strength'].values
                        
                        if len(group_data) > 0:
                            data_for_box.append(group_data)
                            positions.append(pos_offset + group_idx * 0.4)
                            colors_for_box.append(group_colors.get(group, f'C{group_idx}'))
                    
                    pos_offset += 1.2
                
                if data_for_box:
                    bp = ax.boxplot(data_for_box, positions=positions, patch_artist=True,
                                   widths=0.3, showfliers=True)
                    
                    for patch, color in zip(bp['boxes'], colors_for_box):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)
                
                # Add significance markers
                if threshold in stats_results:
                    y_max = ax.get_ylim()[1]
                    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
                    
                    for comm_idx, community in enumerate(communities):
                        if (task in stats_results[threshold] and 
                            direction in stats_results[threshold][task] and 
                            community in stats_results[threshold][task][direction]):
                            
                            result = stats_results[threshold][task][direction][community]
                            if result.get('significant', False):
                                x_pos = comm_idx * 1.2 + 0.2
                                y_pos = y_max + 0.02 * y_range
                                
                                ax.text(x_pos, y_pos, '*', ha='center', va='bottom', 
                                       fontsize=16, fontweight='bold', color='red')
                                
                                p_val = result['p_corrected']
                                p_text = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'
                                ax.text(x_pos, y_pos + 0.03 * y_range, p_text, ha='center', va='bottom', 
                                       fontsize=8, color='red')
                
                ax.set_title(f'{task} - {direction}')
                ax.set_ylabel('Threshold Ratio')
                ax.grid(True, alpha=0.3)
                
                community_labels = [f'C{i+1}' for i in range(len(communities))]
                ax.set_xticks([i * 1.2 + 0.2 for i in range(len(communities))])
                ax.set_xticklabels(community_labels)
                
                if task_idx == 0 and dir_idx == 0:
                    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=group_colors.get(group, f'C{i}'), 
                                                    alpha=0.7, label=group) 
                                     for i, group in enumerate(groups)]
                    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.tight_layout()
        
        save_path = Path(save_dir) / f'threshold_ratio_{threshold}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot for threshold {threshold}")

def check_community_consistency(consensus_communities, marker_list):
    """Print which body segments belong to each literature community."""
    print("Community Composition:")
    print("=" * 50)
    
    for i, community in enumerate(consensus_communities):
        print(f"\nCommunity {i+1}:")
        community_markers = [marker for marker in marker_list if marker in community]
        for marker in sorted(community_markers):
            print(f"  - {marker}")
    
    print(f"\nTotal markers in communities: {sum(len(comm) for comm in consensus_communities)}")
    print(f"Total markers in marker_list: {len(marker_list)}")
    
    # Check for markers not in any community
    all_community_markers = set()
    for community in consensus_communities:
        all_community_markers.update(community)
    
    missing_markers = set(marker_list) - all_community_markers
    if missing_markers:
        print(f"\nMarkers not in any community: {sorted(missing_markers)}")
    
    return consensus_communities


def run_threshold_analysis(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                           base_path, marker_list, full, correlation_method, consensus_communities,
                           threshold_list, result_base_path, correction_method='fdr_bh'):
    """Threshold analysis: ratios, group statistics, plots and CSV.

    Outputs go to ``result_base_path/modularity/threshold_ratio_plots/``.

    Returns
    -------
    all_results, stats_results : dict
        See :func:`analyze_threshold_ratios` and :func:`perform_threshold_statistics`.
    """
    print("Checking community composition...")
    check_community_consistency(consensus_communities, marker_list)

    print("\nAnalyzing threshold ratios...")
    all_results = analyze_threshold_ratios(diagnosis, kinematics_list, task_names, tracking_systems,
                                           runs, pd_on, base_path, marker_list, full, correlation_method,
                                           consensus_communities, threshold_list)

    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS

    print("Performing statistical analysis...")
    stats_results = perform_threshold_statistics(all_results, correction_method, REMOVE_OUTLIERS, OUTLIER_IQR_K)

    print("Creating plots...")
    save_dir = Path(result_base_path) / "modularity" / "threshold_ratio_plots"
    plot_threshold_results(all_results, stats_results, save_dir)

    rows = []
    for threshold, threshold_stats in stats_results.items():
        for task, dirs in threshold_stats.items():
            for direction, comms in dirs.items():
                for community, result in comms.items():
                    row = {'threshold': threshold, 'task': task, 'direction': direction, 'community': community}
                    row.update({k: v for k, v in result.items() if k != 'groups'})
                    row['correction_method'] = correction_method
                    rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(save_dir / "threshold_ratio_statistics.csv", index=False)

    print(f"\nAnalysis complete! Results saved to: {save_dir}")

    return all_results, stats_results


# =============================================================================
# Permutation test of the group allegiance matrices
# =============================================================================

def allegiance_permutation_tests(average_group_allegiance_matrices, diagnosis, task_names, kinematics_list,
                                 marker_list, result_base_path, correlation_method, resolution, n_permutations):
    """Compare the two group allegiance matrices with a permutation test.

    Uses ``permutation.permute`` (Spearman's rho between the upper triangles;
    marker labels shuffled within upper and lower body). Histograms go to
    ``modularity/allegiance_matrices/``; rho and p of all comparisons are
    saved to ``modularity/allegiance_permutation_reso_<resolution>.csv``.

    Returns
    -------
    list[dict]
        One row per task, kinematic signal and direction.
    """
    from config import EXCLUDE_MARKERS_BY_TASK

    disease_label = _disease_label(diagnosis)
    rows = []
    for task in task_names:
        exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])
        effective_marker_list = [m for m in marker_list if m not in exclude] if exclude else marker_list
        for kinematic in kinematics_list:
            disease_data = average_group_allegiance_matrices.get(disease_label, {}).get(task, {}).get(kinematic, {})
            control_data = average_group_allegiance_matrices.get('Control', {}).get(task, {}).get(kinematic, {})
            if not disease_data or not control_data:
                print(f"  Skipping permutation for {task}-{kinematic}: no data for one or both groups")
                continue
            # Only directions present in BOTH groups
            directions = sorted(set(disease_data.keys()) & set(control_data.keys()))
            for direction in directions:
                matrix1 = disease_data[direction]
                matrix2 = control_data[direction]

                # Degenerate matrices (e.g. everything in one community at an
                # extreme resolution) make Spearman's rho undefined: skip them.
                if np.isnan(matrix1).any() or np.isnan(matrix2).any():
                    print(f"  Skipping permutation for {task}-{kinematic}-{direction} "
                          f"(resolution={resolution}): NaN values in allegiance matrix")
                    continue
                if np.nanstd(matrix1) == 0 or np.nanstd(matrix2) == 0:
                    print(f"  Skipping permutation for {task}-{kinematic}-{direction} "
                          f"(resolution={resolution}): constant allegiance matrix — Louvain "
                          f"likely collapsed to a single community (or all singletons) at this resolution")
                    continue

                # Resolution is part of matrix_type, which is part of the histogram
                # file name, so the resolutions don't overwrite each other
                matrix_type = f'allegiance_avg_reso_{resolution}'
                print(f"  Running permutation: {task} - {kinematic} - {direction} (resolution={resolution})")
                rho, p = permutation.permute(matrix1, matrix2, effective_marker_list, task, matrix_type, kinematic,
                                             direction, result_base_path, correlation_method, n_iter=n_permutations)
                rows.append({'resolution': resolution, 'task': task, 'kinematics': kinematic,
                             'direction': direction, 'rho': rho, 'p_permutation': p,
                             'n_permutations': n_permutations})

    if rows:
        save_path = Path(result_base_path) / "modularity" / f"allegiance_permutation_reso_{resolution}.csv"
        pd.DataFrame(rows).to_csv(save_path, index=False)
    return rows


# =============================================================================
# Main entry point
# =============================================================================

def modularity_main(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path,
                    marker_list, result_base_path, full,
                    correlation_method, threshold, clustering_method, consensus_communities):
    """Run the modularity analysis (pipeline Step 4).

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list, task_names, tracking_systems, runs, pd_on :
        Kinematic signals, tasks, tracking systems, medication conditions and
        medication-ON participants (see ``config.py``).
    base_path : str or Path
        Root data directory.
    marker_list : list[str]
        Marker names in more-/less-affected order (``MARKER_LIST_AFFECT``).
    result_base_path : str or Path
        Results folder; outputs go to ``result_base_path/modularity/``.
    full : bool
        Full or directional kinectomes.
    correlation_method : str
        Correlation method of the kinectomes.
    threshold : float
        Allegiance threshold for communities (``COMMUNITY_THRESHOLD``).
    clustering_method : str
        Community detection method (``CLUSTERING_METHOD``).
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``). Excluded markers
        are removed per task.
    """
    from config import (MODULARITY_CORRECTION_METHOD, MODULARITY_N_PERMUTATIONS,
                        MODULARITY_RESOLUTION_LIST, MODULARITY_THRESHOLD_LIST)

    correction_method = MODULARITY_CORRECTION_METHOD
    _valid_methods = ('none', 'bonferroni', 'sidak', 'holm-sidak', 'holm', 'simes-hochberg', 'hommel',
                      'fdr_bh', 'fdr_by', 'fdr_tsbh', 'fdr_tsbky')
    if correction_method not in _valid_methods:
        raise ValueError(f"config.MODULARITY_CORRECTION_METHOD = '{correction_method}' is not valid. "
                         f"Choose one of: {list(_valid_methods)}.")

    # Threshold analysis on the literature communities (independent of resolution)
    run_threshold_analysis(
        diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
        base_path, marker_list, full, correlation_method, consensus_communities,
        MODULARITY_THRESHOLD_LIST, result_base_path, correction_method
    )

    def _print_significant(stats_results, label):
        """Print all significant results of a {task: {direction: {community: result}}} dict."""
        print(f"\nSignificant results ({label}):")
        found = False
        for task in stats_results:
            for direction in stats_results[task]:
                for community, result in stats_results[task][direction].items():
                    if result.get('significant'):
                        found = True
                        print(f"  {task} - {direction} - community {community}: "
                              f"p_corrected = {result['p_corrected']:.4f}")
        if not found:
            print("  none")

    # Modularity (Q) of every participant across the resolution sweep, for the
    # Q-vs-resolution plot and CSV at the end
    q_consensus_by_resolution = {}
    q_own_by_resolution = {}

    for resolution in MODULARITY_RESOLUTION_LIST:
        print(f"\n=== Modularity analysis at resolution = {resolution} ===")

        # Participants' average allegiance matrices (computed once per
        # resolution, then loaded from the saved file)
        print("  Step: load_allegiance_matrices (slow — runs Louvain per gait cycle)...")
        avg_subject_allegiance_matrices = load_allegiance_matrices(diagnosis, kinematics_list, task_names,
                                                                   tracking_systems, runs, pd_on, base_path,
                                                                   marker_list, result_base_path, full, correlation_method, clustering_method, resolution)

        # Group allegiance matrices (average across participants)
        print("  Step: calculate_avg_allg_mtrx...")
        average_group_allegiance_matrices = calculate_avg_allg_mtrx(avg_subject_allegiance_matrices, full)

        # Communities of every participant, e.g.
        # subject_communities['Parkinson']['pp102']['walkPreferred']['acc']['AP'] = [{0, 1, 2, ...}, {3, 5, ...}]
        print("  Step: calc_subject_communities...")
        subject_communities = calc_subject_communities(avg_subject_allegiance_matrices, threshold)

        # Communities of every group, e.g.
        # group_communities['Parkinson']['walkPreferred']['acc']['AP'] = [{0, 1, 2, 3, ...}, {4, 6, ...}, ...]
        print("  Step: calc_group_communities...")
        group_communities = calc_group_communities(average_group_allegiance_matrices, threshold)

        # Number of communities per group/task/direction, so degenerate cases
        # (one giant community, or all singletons) are visible up front
        print(f"  Community counts at resolution={resolution} (threshold={threshold}):")
        for _grp in group_communities:
            for _task in group_communities[_grp]:
                for _kin in group_communities[_grp][_task]:
                    for _dir, _comms in group_communities[_grp][_task][_kin].items():
                        if _comms:
                            _sizes = sorted(len(c) for c in _comms)
                            print(f"    {_grp}/{_task}/{_kin}/{_dir}: {len(_comms)} communities, sizes={_sizes}")

        # (a) Literature communities: the same partition for everyone, so the
        # strength values don't depend on resolution
        print("  Step: calculate_community_strength_metrics (literature/consensus communities)...")
        metrics_consensus = calculate_community_strength_metrics(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_base_path, full,
                                                                 correlation_method, consensus_communities, resolution)

        # (b) Each group's own communities (depend on resolution)
        print("  Step: calculate_community_strength_metrics_own (Louvain-detected communities)...")
        metrics_own, community_sizes_own = calculate_community_strength_metrics_own(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list, result_base_path, full,
                                                                                    correlation_method, group_communities, resolution)

        # Modularity Q with each participant's own communities
        print("  Step: calc_modularity_per_subject...")
        q_own_by_resolution[resolution] = calc_modularity_per_subject(
            subject_communities, marker_list, diagnosis, kinematics_list,
            task_names, base_path, tracking_systems, runs, pd_on, full, correlation_method, resolution)

        # Modularity Q with the literature communities
        print("  Step: calculate_modularity (consensus)...")
        q_consensus_by_resolution[resolution] = calculate_modularity(
            diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, base_path, marker_list,
            result_base_path, full, correlation_method, consensus_communities, resolution)

        # Group comparison of intra-community strength (separate files per community source)
        community_sizes_by_label = {"CONSENSUS": None, "LOUVAIN": community_sizes_own}
        for label, metrics in [("CONSENSUS", metrics_consensus), ("LOUVAIN", metrics_own)]:
            df, stats_results = analyze_community_strength_data(
                metrics['intra_community_strength'],
                resolution,
                save_path=Path(result_base_path) / "modularity" / f"intra_community_strength_{label}_reso_{str(resolution)}.png",
                correction_method=correction_method,
                community_sizes=community_sizes_by_label[label]
            )
            _print_significant(stats_results, f"intra-community strength ({label}), resolution={resolution}")

        plot_all_allegiance_matrices_with_communities(average_group_allegiance_matrices, group_communities, marker_list, result_base_path, correlation_method, full, resolution)

        allegiance_permutation_tests(average_group_allegiance_matrices, diagnosis, task_names, kinematics_list,
                                     marker_list, result_base_path, correlation_method, resolution,
                                     MODULARITY_N_PERMUTATIONS)

    # Modularity (Q) vs resolution, for both community sources
    print("\n=== Plotting modularity (Q) vs resolution ===")
    plot_modularity_vs_resolution(q_consensus_by_resolution, task_names, kinematics_list, result_base_path, "CONSENSUS")
    plot_modularity_vs_resolution(q_own_by_resolution, task_names, kinematics_list, result_base_path, "LOUVAIN")
    save_modularity_scores(q_consensus_by_resolution, result_base_path, "CONSENSUS")
    save_modularity_scores(q_own_by_resolution, result_base_path, "LOUVAIN")