"""
modularity.py — Community structure of kinectome graphs.
=========================================================

Pipeline Step 4. Each kinectome is represented as a complete weighted graph
(body segments = nodes, edge weight = correlation + ``GRAPH_WEIGHT_OFFSET``,
see ``graphs.build_graph``). For every value in ``MODULARITY_RESOLUTION_LIST``:

1. **Allegiance matrices.** Louvain community detection is run
   ``LOUVAIN_ITERATIONS`` times on every single-gait-cycle kinectome
   (reproducible via ``LOUVAIN_SEED``; ``N_JOBS`` worker processes, results
   do not depend on ``N_JOBS``). The share of runs in which two segments end
   up in the same community gives an allegiance matrix, which is averaged per
   participant and then per group.
2. **Communities.** Segments whose allegiance is >= ``COMMUNITY_THRESHOLD``
   are linked; the connected components are the communities (per participant
   and per group).
3. **Intra-community strength** for each group's own communities (aligned
   between groups), compared between groups (Mann-Whitney U, outliers
   removed within each group, ``MODULARITY_CORRECTION_METHOD``). Matched
   community pairs in which either community is a singleton (no
   intra-community edges) are not tested.
4. **Modularity Q** per participant, for the literature communities and the
   participant's own communities, plotted against the resolution.
5. **Permutation test** between the two group allegiance matrices
   (``MODULARITY_N_PERMUTATIONS``; whole markers shuffled within body parts,
   see ``permutation.permute``).

Independently of the resolution (computed once):

- **Intra-community strength** for the literature communities
  ``CONSENSUS_COMMUNITIES``, compared between groups.
- **Threshold analysis**: per literature community, the share of
  intra-community edges with a weight >= each value of
  ``MODULARITY_THRESHOLD_LIST``.

Every analysis except the allegiance matrices works on the graph of each
participant's average kinectome (``load_subject_graphs``, loaded once).
Outputs go to ``RESULT_BASE_PATH/modularity/``.
"""

import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.data_utils import permutation, plotting
from src.data_utils.data_loader import (exclude_markers_from_kinectome, expand_marker_list,
                                        kinectome_cache_key, load_kinectomes)
from src.data_utils.groups import (CONTROL_GROUP, clinical_group_name, get_matched_groups_for_task,
                                   run_for_subject)
from src.data_utils.statistics import iqr_keep_mask
from src.graph_utils.graphs import build_graph, jaccard_complete_communities


# ── Helpers ──────────────────────────────────────────────────────────────────
_DIRS3 = ['AP', 'ML', 'V']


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


def _subject_tasks(diagnosis, task_names, runs, pd_on, matched_groups):
    """Every participant/task of the matched groups, with its medication condition.

    Yields
    ------
    group, sub_id, task, run : str, str, str, str or None
        ``run`` is ``runs[0]`` for the clinical group (``'on'`` for
        ``PD_ON``) and None for controls (``groups.run_for_subject``).
    """
    task_disease_ids, task_control_ids, disease_ids, control_ids = matched_groups
    disease_label = clinical_group_name(diagnosis)
    for sub_id in disease_ids + control_ids:
        is_disease = sub_id in disease_ids
        group = disease_label if is_disease else CONTROL_GROUP
        sub_run = run_for_subject(sub_id, runs[0], disease_ids, pd_on)
        for task in task_names:
            if _in_task_group(sub_id, task, is_disease, task_disease_ids, task_control_ids):
                yield group, sub_id, task, sub_run


def _load_reduced_kinectomes(kinectome_dir, sub_id, task, tracksys, run, kinematics, full,
                             correlation_method, marker_list, exclude):
    """Load the gait-cycle kinectomes of one participant/task and remove the
    excluded markers.

    Returns
    -------
    kinectomes : list[np.ndarray] or None
        None if the participant has no kinectomes for this task.
    effective_marker_list : list[str]
        Base marker names of the reduced kinectomes.
    """
    effective_marker_list = [m for m in marker_list if m not in exclude]
    kinectomes = load_kinectomes(kinectome_dir, sub_id, task, tracksys, run, kinematics, full,
                                 correlation_method)
    if not kinectomes:
        return None, effective_marker_list
    if exclude:
        # Always reduce with the ORIGINAL marker list
        kinectomes = [exclude_markers_from_kinectome(k, marker_list, exclude)[0] for k in kinectomes]
    return kinectomes, effective_marker_list


def _empty_scores(diagnosis, disease_ids, control_ids, task_names, kinematics_list, full):
    """Nested ``{group: {sub_id: {task: {kinematic: {direction: None}}}}}`` dict."""
    _dir_init = {"full": None} if full else {"AP": None, "ML": None, "V": None}
    return {
        clinical_group_name(diagnosis): {sub_id: {task: {kinematics: dict(_dir_init)
                                                         for kinematics in kinematics_list}
                                                  for task in task_names}
                                         for sub_id in disease_ids},
        CONTROL_GROUP: {sub_id: {task: {kinematics: dict(_dir_init)
                                        for kinematics in kinematics_list}
                                 for task in task_names}
                        for sub_id in control_ids},
    }


def _group_colors(groups):
    """Plot colours: blue for controls, red for the clinical group."""
    return {g: '#3498DB' if g == CONTROL_GROUP else '#E74C3C' for g in groups}


def _direction_labels_for_graphs(graphs):
    """Return the direction key for each graph produced by build_graph:
    ['full'] when there is a single (full) graph, ['AP','ML','V'] otherwise."""
    return ['full'] if len(graphs) == 1 else list(_DIRS3)


_WARNED_UNASSIGNED = set()


def _consensus_for_graph(consensus_communities, full, exclude=None, node_labels=None):
    """Return consensus communities whose node labels match the graph nodes:
    expanded per-direction labels for full kinectomes, base names otherwise.
    Each input community is a set of base marker names.

    ``exclude``     : BASE marker names removed from the graph for this task.
                      They are dropped from the communities first, so the
                      partition matches the (possibly reduced) graph.
    ``node_labels`` : the graph's actual node labels. If given, communities are
                      intersected with them and any uncovered node is placed in
                      an extra, final community (with a warning, printed once
                      per set of nodes), guaranteeing a valid partition.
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
            key = frozenset(leftover)
            if key not in _WARNED_UNASSIGNED:
                _WARNED_UNASSIGNED.add(key)
                print(f"  WARNING: {len(leftover)} graph node(s) are in no CONSENSUS_COMMUNITIES "
                      f"community and are added as an extra community: {sorted(leftover)}")
            communities.append(leftover)
    return communities


# =============================================================================
# Graphs of the participants' average kinectomes
# =============================================================================

class SubjectGraphs:
    """Graphs of every participant's average kinectome (see :func:`load_subject_graphs`).

    Attributes
    ----------
    entries : dict
        ``{(group, sub_id, task, kinematic): (graphs, node_labels, exclude)}``:
        ``graphs`` from ``build_graph`` (one full graph, or AP/ML/V),
        ``node_labels`` the graph node names in matrix row order,
        ``exclude`` the base marker names removed for this task.
    """

    def __init__(self, entries, skeleton):
        self.entries = entries
        self._skeleton = skeleton

    def items(self):
        """``(key, (graphs, node_labels, exclude))`` pairs."""
        return self.entries.items()

    def empty_scores(self):
        """Empty ``{group: {sub_id: {task: {kinematic: {direction: None}}}}}`` dict
        for all matched participants."""
        return _empty_scores(*self._skeleton)


def load_subject_graphs(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                        marker_list, full, correlation_method, matched_groups=None):
    """Load every participant's kinectomes once and build the graphs of their
    average kinectome.

    The average kinectome is the element-wise ``np.nanmean`` across gait
    cycles (NaN entries are counted and reported). Markers in
    ``EXCLUDE_MARKERS_BY_TASK`` are removed first. Medication condition:
    ``runs[0]`` (``groups.run_for_subject``); tracking system:
    ``tracking_systems[0]``.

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
    matched_groups : tuple, optional
        Output of :func:`_matched_groups` (computed if not given).

    Returns
    -------
    SubjectGraphs
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH

    if matched_groups is None:
        matched_groups = _matched_groups(diagnosis, task_names)
    _, _, disease_ids, control_ids = matched_groups

    entries = {}
    missing = []
    for kinematics in kinematics_list:
        for group, sub_id, task, run in _subject_tasks(diagnosis, task_names, runs, pd_on, matched_groups):
            exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])
            kinectomes, effective_marker_list = _load_reduced_kinectomes(
                KINECTOME_SAVE_PATH, sub_id, task, tracking_systems[0], run, kinematics, full,
                correlation_method, marker_list, exclude)
            if kinectomes is None:
                missing.append(f"{group}/{sub_id}/{task}/run={run}")
                continue

            stack = np.stack(kinectomes, axis=0)
            n_nan = int(np.isnan(stack).sum())
            if n_nan:
                print(f"    {sub_id}/{task}: {n_nan} NaN entries across {len(kinectomes)} kinectomes "
                      f"(ignored in the average kinectome)")
            avg_kinectome = np.nanmean(stack, axis=0)

            graphs = build_graph(avg_kinectome, effective_marker_list)
            node_labels = expand_marker_list(effective_marker_list) if full else effective_marker_list
            entries[(group, sub_id, task, kinematics)] = (graphs, node_labels, exclude)

    if missing:
        print(f"  WARNING: no kinectomes for {len(missing)} matched participant/task "
              f"combination(s); they are left out: {missing}")
    print(f"  Average-kinectome graphs of {len(entries)} participant/task combinations loaded.")

    return SubjectGraphs(entries, (diagnosis, disease_ids, control_ids, task_names, kinematics_list, full))


# =============================================================================
# Allegiance matrices
# =============================================================================

def run_louvain(G, clustering_method, num_iterations=None, resolution=1.0, seed=None):
    """Run Louvain community detection ``num_iterations`` times and return all partitions.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.
    clustering_method : str
        Must be ``'louvain'`` (the only supported method).
    num_iterations : int, optional
        Number of runs; default ``LOUVAIN_ITERATIONS``.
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
    if clustering_method != 'louvain':
        raise ValueError(f"Unknown CLUSTERING_METHOD '{clustering_method}'. Only 'louvain' is supported.")
    if num_iterations is None:
        from config import LOUVAIN_ITERATIONS
        num_iterations = LOUVAIN_ITERATIONS

    return [nx.community.louvain_communities(G, weight='weight', resolution=resolution, seed=seed)
            for _ in range(num_iterations)]


def compute_allegiance_matrix(partitions, marker_list, num_nodes):
    """Allegiance matrix: share of partitions in which two nodes share a community.

    Parameters
    ----------
    partitions : list[list[set]]
        Partitions (e.g. from :func:`run_louvain`).
    marker_list : list[str]
        Node names in matrix row order.
    num_nodes : int
        Matrix size (``len(marker_list)``).

    Returns
    -------
    np.ndarray
        ``(num_nodes, num_nodes)`` allegiance matrix.
    """
    allegiance_matrix = np.zeros((num_nodes, num_nodes))

    for partition in partitions:
        node_to_community = {}
        for comm_idx, community in enumerate(partition):
            for node in community:
                node_to_community[node] = comm_idx
        # Nodes missing from the partition share the label -1 (as before)
        labels = np.array([node_to_community.get(m, -1) for m in marker_list])
        allegiance_matrix += labels[:, None] == labels[None, :]

    allegiance_matrix /= len(partitions)  # Normalize by number of iterations

    return allegiance_matrix


def all_allegiance_matrices_for_subject(kinectomes, marker_list, clustering_method, resolution=1.0, seed_key=(),
                                        num_iterations=None, louvain_seed=None):
    """Allegiance matrix of every gait-cycle kinectome of one participant/task.

    Each gait cycle (and direction) gets its own random stream, derived from
    ``louvain_seed``, ``seed_key`` (participant, task, kinematic), the cycle
    index and the direction. Results are therefore reproducible and do not
    depend on which other participants are analysed, or on the process that
    computes them.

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
    num_iterations : int, optional
        Louvain runs per cycle; default ``LOUVAIN_ITERATIONS``.
    louvain_seed : int, optional
        Base seed; default ``LOUVAIN_SEED``.

    Returns
    -------
    dict[str, list[np.ndarray]]
        ``{'full': [...]}`` for full kinectomes, ``{'AP': [...], 'ML': [...],
        'V': [...]}`` for directional ones; one allegiance matrix per cycle.
    """
    from config import LOUVAIN_ITERATIONS, LOUVAIN_SEED
    if num_iterations is None:
        num_iterations = LOUVAIN_ITERATIONS
    if louvain_seed is None:
        louvain_seed = LOUVAIN_SEED

    def _rng(cycle_idx, direction):
        key = "|".join(str(k) for k in (louvain_seed, *seed_key, cycle_idx, direction))
        return random.Random(key)

    if not kinectomes:
        return {}
    # Direction keys: 'full' for full (2D) kinectomes, 'AP'/'ML'/'V' for directional (3D) ones
    directions = ['full'] if kinectomes[0].ndim == 2 else list(_DIRS3)
    node_labels = expand_marker_list(marker_list) if kinectomes[0].ndim == 2 else list(marker_list)
    all_allegiance_matrices = {d: [] for d in directions}

    for cycle_idx, kinectome in enumerate(kinectomes):
        graphs = build_graph(kinectome, marker_list)
        for direction, G in zip(directions, graphs):
            partitions = run_louvain(G, clustering_method, num_iterations=num_iterations,
                                     resolution=resolution, seed=_rng(cycle_idx, direction))
            allegiance_matrix = compute_allegiance_matrix(partitions, node_labels, num_nodes=G.number_of_nodes())
            all_allegiance_matrices[direction].append(allegiance_matrix)

    return all_allegiance_matrices


def _allegiance_job(job):
    """Average allegiance matrix of one participant/task (worker of
    :func:`compute_allegiance_matrices`; top-level so it can be pickled).

    Parameters
    ----------
    job : dict
        Arguments of :func:`_load_reduced_kinectomes` and
        :func:`all_allegiance_matrices_for_subject`.

    Returns
    -------
    avg : dict[str, np.ndarray] or None
        ``{direction: average allegiance matrix}``; None without kinectomes.
    n_cycles : int
    """
    kinectomes, effective_marker_list = _load_reduced_kinectomes(
        job['kinectome_dir'], job['sub_id'], job['task'], job['tracksys'], job['run'],
        job['kinematics'], job['full'], job['correlation_method'], job['marker_list'], job['exclude'])
    if kinectomes is None:
        return None, 0
    allegiance_matrices = all_allegiance_matrices_for_subject(
        kinectomes, effective_marker_list, job['clustering_method'], job['resolution'],
        seed_key=(job['sub_id'], job['task'], job['kinematics']),
        num_iterations=job['num_iterations'], louvain_seed=job['louvain_seed'])
    avg = {direction: np.mean(mats, axis=0) for direction, mats in allegiance_matrices.items()}
    return avg, len(kinectomes)


def compute_allegiance_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                                marker_list, full, correlation_method, clustering_method, resolution,
                                matched_groups, n_jobs=1):
    """Average allegiance matrix of every participant (across gait cycles).

    Markers in ``EXCLUDE_MARKERS_BY_TASK`` are removed from the kinectomes
    before community detection. Participants/tasks are processed in
    ``n_jobs`` worker processes; because every gait cycle has its own random
    stream, the result does not depend on ``n_jobs``.

    Parameters
    ----------
    diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on :
        See :func:`modularity_main` (``runs[0]`` and ``tracking_systems[0]``
        are used).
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
    n_jobs : int
        Number of worker processes (1 = serial, in this process).

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: matrix or None}}}}}``.
    """
    from config import EXCLUDE_MARKERS_BY_TASK, KINECTOME_SAVE_PATH, LOUVAIN_ITERATIONS, LOUVAIN_SEED

    _, _, disease_sub_ids, matched_control_sub_ids = matched_groups
    all_avg_allegiance = _empty_scores(diagnosis, disease_sub_ids, matched_control_sub_ids,
                                       task_names, kinematics_list, full)

    keys, jobs = [], []
    for kinematics in kinematics_list:
        for group, sub_id, task, run in _subject_tasks(diagnosis, task_names, runs, pd_on, matched_groups):
            keys.append((group, sub_id, task, kinematics))
            jobs.append({
                'kinectome_dir': KINECTOME_SAVE_PATH, 'sub_id': sub_id, 'task': task,
                'tracksys': tracking_systems[0], 'run': run, 'kinematics': kinematics, 'full': full,
                'correlation_method': correlation_method, 'marker_list': list(marker_list),
                'exclude': list(EXCLUDE_MARKERS_BY_TASK.get(task, [])),
                'clustering_method': clustering_method, 'resolution': resolution,
                'num_iterations': LOUVAIN_ITERATIONS, 'louvain_seed': LOUVAIN_SEED,
            })

    n_jobs = max(1, int(n_jobs or 1))
    print(f"  Louvain allegiance (resolution={resolution}): {len(jobs)} participant/task "
          f"combinations, {LOUVAIN_ITERATIONS} runs per gait cycle, {n_jobs} process(es)...")
    t0 = time.perf_counter()

    def _store(i, result):
        (group, sub_id, task, kinematics), (avg, n_cycles) = keys[i], result
        status = f"{n_cycles} cycles" if avg is not None else "no kinectomes, skipped"
        print(f"  [{i + 1}/{len(jobs)}] {group} {sub_id} {task}: {status} "
              f"({time.perf_counter() - t0:.0f} s elapsed)", flush=True)
        if avg is not None:
            for direction, matrix in avg.items():
                all_avg_allegiance[group][sub_id][task][kinematics][direction] = matrix

    if n_jobs == 1:
        for i, job in enumerate(jobs):
            _store(i, _allegiance_job(job))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for i, result in enumerate(executor.map(_allegiance_job, jobs, chunksize=1)):
                _store(i, result)

    return all_avg_allegiance


def load_allegiance_matrices(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, marker_list,
                             result_path, full, correlation_method, clustering_method, resolution=1.0,
                             matched_groups=None, n_jobs=None):
    """Load the participants' average allegiance matrices, computing them if needed.

    Allegiance matrices are saved in
    ``result_path/modularity/allegiance_matrices/`` together with the settings
    they were computed with, and recomputed whenever those settings change
    (group rosters, tasks, excluded markers, ``LOUVAIN_ITERATIONS``,
    ``LOUVAIN_SEED``, the kinectome files of the participants, ...).

    Parameters
    ----------
    diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on :
        See :func:`modularity_main`.
    marker_list : list[str]
        Marker names (``MARKER_LIST_AFFECT``).
    result_path : str or Path
        Results folder.
    full : bool
        Full or directional kinectomes.
    correlation_method, clustering_method : str
        Correlation method of the kinectomes; community detection method.
    resolution : float
        Resolution parameter.
    matched_groups : tuple, optional
        Output of :func:`_matched_groups` (computed if not given).
    n_jobs : int, optional
        Worker processes for :func:`compute_allegiance_matrices`; default
        ``N_JOBS``. Does not change the result (and is not part of the cache
        settings).

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: matrix or None}}}}}``.
    """
    from config import (EXCLUDE_MARKERS_BY_TASK, GRAPH_WEIGHT_OFFSET, KINECTOME_SAVE_PATH,
                        LOUVAIN_ITERATIONS, LOUVAIN_SEED, MATCH_SUBJECTS_ACROSS_TASKS, N_JOBS)

    if n_jobs is None:
        n_jobs = N_JOBS

    result_folder = Path(result_path) / "modularity" / "allegiance_matrices"
    result_folder.mkdir(parents=True, exist_ok=True)

    # Resolution is in the file name so the values of MODULARITY_RESOLUTION_LIST
    # don't overwrite each other
    avg_save_path = result_folder / f"avg_allegiance_matrices_{'full_' if full else ''}{correlation_method}_{clustering_method}_reso_{resolution}.pkl"

    if matched_groups is None:
        matched_groups = _matched_groups(diagnosis, task_names)
    task_disease_ids, task_control_ids, disease_ids, control_ids = matched_groups

    # Settings that change the allegiance matrices
    settings = {
        'format': 4,
        'full': bool(full),
        'correlation_method': correlation_method,
        'clustering_method': clustering_method,
        'resolution': resolution,
        'graph_weight_offset': GRAPH_WEIGHT_OFFSET,
        'task_names': list(task_names),
        'kinematics': list(kinematics_list),
        'tracking_system': tracking_systems[0],
        'run': runs[0],
        'pd_on': list(pd_on),
        'match_subjects_across_tasks': MATCH_SUBJECTS_ACROSS_TASKS,
        'disease_ids': {t: list(task_disease_ids.get(t, [])) for t in task_names},
        'control_ids': {t: list(task_control_ids.get(t, [])) for t in task_names},
        'kinectome_files': kinectome_cache_key(KINECTOME_SAVE_PATH, disease_ids + control_ids),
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
            print(f"  Loaded saved allegiance matrices: {avg_save_path.name}")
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
        marker_list, full, correlation_method, clustering_method, resolution, matched_groups,
        n_jobs=n_jobs)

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

def calculate_modularity(subject_graphs, consensus_communities, full, resolution):
    """Modularity Q of every participant for the literature communities.

    Q is computed (``nx.community.modularity``) on the graph of the
    participant's average kinectome, with ``CONSENSUS_COMMUNITIES`` as the
    partition (excluded markers removed).

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``).
    full : bool
        Full or directional kinectomes.
    resolution : float
        Resolution parameter of Q.

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: Q}}}}}`` (unrounded).
    """
    modularity_scores = subject_graphs.empty_scores()

    for (group, sub_id, task, kinematics), (graphs, node_labels, exclude) in subject_graphs.items():
        # Consensus communities relabelled to match the graph nodes
        graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, node_labels)
        for direction, G in zip(_direction_labels_for_graphs(graphs), graphs):
            modularity_scores[group][sub_id][task][kinematics][direction] = nx.community.modularity(
                G, graph_consensus, weight='weight', resolution=resolution)

    return modularity_scores


def calc_modularity_per_subject(subject_graphs, subject_communities, resolution):
    """Modularity Q of every participant for their own communities.

    The partition is the participant's own community structure
    (:func:`calc_subject_communities`: Louvain allegiance, thresholded), on
    the graph of their average kinectome.

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    subject_communities : dict
        Output of :func:`calc_subject_communities` (communities as row indices).
    resolution : float
        Resolution parameter of Q.

    Returns
    -------
    dict
        ``{group: {sub_id: {task: {kinematic: {direction: Q}}}}}`` (unrounded).
    """
    modularity_subject_scores = subject_graphs.empty_scores()

    for (group, sub_id, task, kinematics), (graphs, node_labels, _exclude) in subject_graphs.items():
        own = subject_communities.get(group, {}).get(sub_id, {}).get(task, {}).get(kinematics, {})
        for direction, G in zip(_direction_labels_for_graphs(graphs), graphs):
            structure = own.get(direction)
            if not structure:
                continue
            # Participant's community structure with node names
            mapped_structure = [{node_labels[idx] for idx in community} for community in structure]
            modularity_subject_scores[group][sub_id][task][kinematics][direction] = nx.community.modularity(
                G, mapped_structure, weight='weight', resolution=resolution)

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
                    color = 'tab:blue' if group == CONTROL_GROUP else 'tab:red'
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
    """Mean edge weight (r + ``GRAPH_WEIGHT_OFFSET``) within each community.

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
        weight = data['weight']  # r + GRAPH_WEIGHT_OFFSET (never negative)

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


def calculate_community_strength_metrics(subject_graphs, consensus_communities, full):
    """Intra-community strength of every participant for the literature communities.

    Every participant is scored against the same partition,
    ``CONSENSUS_COMMUNITIES`` (excluded markers removed), on the graph of
    their average kinectome. Because the partition is fixed, the values do
    not depend on the resolution (computed once).

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``).
    full : bool
        Full or directional kinectomes.

    Returns
    -------
    dict
        ``{'intra_community_strength': {group: {sub_id: {task: {kinematic:
        {direction: [strength per community]}}}}}}`` (rounded to 4 decimals).
    """
    metrics = {'intra_community_strength': subject_graphs.empty_scores()}

    for (group, sub_id, task, kinematics), (graphs, node_labels, exclude) in subject_graphs.items():
        # Consensus communities relabelled to match the graph nodes
        graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, node_labels)
        for direction, G in zip(_direction_labels_for_graphs(graphs), graphs):
            intra_strength = calculate_intra_community_strength_per_community(G, graph_consensus)
            metrics['intra_community_strength'][group][sub_id][task][kinematics][direction] = np.round(intra_strength, 4)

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


def calculate_community_strength_metrics_own(subject_graphs, group_communities, diagnosis, task_names,
                                             kinematics_list, full):
    """Intra-community strength of every participant for their group's own communities.

    Each participant is scored against their OWN group's communities
    (:func:`calc_group_communities` at one resolution), so the values depend
    on the resolution.

    The two groups' communities are detected independently, so "community 0"
    is not automatically the same set of markers in both. Before scoring, the
    clinical group's communities are aligned to the controls' by best Jaccard
    match (:func:`align_communities_across_groups`); a community without a
    counterpart in the other group is left out. Matched pairs in which either
    community is a singleton are kept here but not tested
    (:func:`perform_statistical_tests` with ``community_sizes``).

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    group_communities : dict
        Output of :func:`calc_group_communities` (communities as row indices).
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    task_names, kinematics_list : list[str]
        Tasks and kinematic signals.
    full : bool
        Full or directional kinectomes.

    Returns
    -------
    metrics : dict
        ``{'intra_community_strength': {group: {sub_id: {task: {kinematic:
        {direction: [strength per community]}}}}}}`` (rounded to 4 decimals).
    community_sizes : dict
        ``{task: {direction: [(control_size, disease_size), ...]}}`` of the
        matched communities, in the order of the strength lists.
    """
    disease_group_label = clinical_group_name(diagnosis)
    aligned_group_communities = {CONTROL_GROUP: {}, disease_group_label: {}}
    community_sizes = {}
    for task in task_names:
        aligned_group_communities[CONTROL_GROUP][task] = {}
        aligned_group_communities[disease_group_label][task] = {}
        community_sizes[task] = {}
        for kinematics in kinematics_list:
            aligned_group_communities[CONTROL_GROUP][task][kinematics] = {}
            aligned_group_communities[disease_group_label][task][kinematics] = {}
            for direction in (['full'] if full else list(_DIRS3)):
                control_comms = group_communities.get(CONTROL_GROUP, {}).get(task, {}).get(kinematics, {}).get(direction)
                disease_comms = group_communities.get(disease_group_label, {}).get(task, {}).get(kinematics, {}).get(direction)
                if not control_comms or not disease_comms:
                    aligned_group_communities[CONTROL_GROUP][task][kinematics][direction] = control_comms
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
                aligned_group_communities[CONTROL_GROUP][task][kinematics][direction] = kept_ref
                aligned_group_communities[disease_group_label][task][kinematics][direction] = kept_dis
                # Keyed by direction only (one kinematic signal), matching the
                # subplots of create_community_strength_plot
                community_sizes[task][direction] = [(len(r), len(d)) for r, d in zip(kept_ref, kept_dis)]

    metrics = {'intra_community_strength': subject_graphs.empty_scores()}

    for (group, sub_id, task, kinematics), (graphs, node_labels, _exclude) in subject_graphs.items():
        # Score against this participant's group communities
        # (indices into node_labels -> node names)
        for direction, G in zip(_direction_labels_for_graphs(graphs), graphs):
            own_structure = aligned_group_communities.get(group, {}).get(task, {}).get(kinematics, {}).get(direction)
            if not own_structure:
                continue
            own_communities = [{node_labels[idx] for idx in community} for community in own_structure]
            intra_strength = calculate_intra_community_strength_per_community(G, own_communities)
            metrics['intra_community_strength'][group][sub_id][task][kinematics][direction] = np.round(intra_strength, 4)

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


def _community_number(community):
    """Number of a community label (``'Community_12'`` -> 12), for natural sorting."""
    return int(str(community).rsplit('_', 1)[-1])


def _single_kinematic(df):
    """Raise if the long DataFrame holds more than one kinematic signal (the
    test results are keyed by task, direction and community only)."""
    if 'kinematics' in df.columns and df['kinematics'].nunique() > 1:
        raise ValueError(f"Group comparison of communities expects one kinematic signal, "
                         f"got {sorted(df['kinematics'].unique())}.")


def _compare_community(group1_data, group2_data, group1, group2, remove_outliers, outlier_k, sizes=None):
    """Mann-Whitney U test of one community between the two groups.

    Not tested (``test_status`` explains why; p-values NaN), and therefore
    kept out of the correction family: a matched community pair in which
    either community is a singleton (``sizes`` contains 1; its strength is 0
    by definition, so the test would only reflect community size), and
    communities whose values are all identical in both groups (e.g. all zero).

    Returns
    -------
    dict or None
        Result (None if a group has no values after outlier removal).
    """
    n_out1 = n_out2 = 0
    if remove_outliers:
        keep1, keep2 = iqr_keep_mask(group1_data, outlier_k), iqr_keep_mask(group2_data, outlier_k)
        n_out1, n_out2 = int((~keep1).sum()), int((~keep2).sum())
        group1_data, group2_data = group1_data[keep1], group2_data[keep2]

    if len(group1_data) == 0 or len(group2_data) == 0:
        return None

    status = 'tested'
    if sizes is not None and min(sizes) == 1:
        status = 'not tested (singleton)'
    elif np.ptp(np.concatenate([group1_data, group2_data])) == 0:
        status = 'not tested (all values equal)'

    statistic = p_value = cohens_d = np.nan
    if status == 'tested':
        try:
            statistic, p_value = stats.mannwhitneyu(group1_data, group2_data, alternative='two-sided')
        except ValueError as e:
            status = f'not tested ({e})'
        else:
            # Effect size (Cohen's d, pooled SD)
            pooled_std = np.sqrt((np.var(group1_data) + np.var(group2_data)) / 2)
            cohens_d = (np.mean(group1_data) - np.mean(group2_data)) / pooled_std if pooled_std > 0 else 0

    return {
        'test_status': status,
        'statistic': statistic,
        'p_value': p_value,
        'p_corrected': np.nan,
        'significant': False,
        f'{group1}_mean': np.mean(group1_data),
        f'{group1}_std': np.std(group1_data),
        f'{group1}_n': len(group1_data),
        f'{group2}_mean': np.mean(group2_data),
        f'{group2}_std': np.std(group2_data),
        f'{group2}_n': len(group2_data),
        f'{group1}_n_outliers': n_out1,
        f'{group2}_n_outliers': n_out2,
        'cohens_d': cohens_d,
        'groups': (group1, group2),
    }


def _apply_correction(results, keys, correction_method):
    """Correct the p-values of the TESTED results among ``keys`` (one family)."""
    tested = [k for k in keys if results[k]['test_status'] == 'tested']
    if not tested:
        return
    rejected, p_corrected = _correct([results[k]['p_value'] for k in tested], correction_method)
    for k, p_corr, is_significant in zip(tested, p_corrected, rejected):
        results[k]['p_corrected'] = p_corr
        results[k]['significant'] = bool(is_significant)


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
    resolution : float or None
        Resolution parameter (for titles and the CSV); None for results that
        do not depend on the resolution (literature communities).
    save_path : str or Path, optional
        Figure path; the test results are saved next to it as ``.csv``.
    correction_method : str
        Multiple-comparison correction (``MODULARITY_CORRECTION_METHOD``).
    community_sizes : dict, optional
        ``{task: {direction: [(control_size, disease_size), ...]}}`` (own
        communities only); pairs with a singleton are not tested and are
        marked in the plot.

    Returns
    -------
    df : pd.DataFrame
        All values in long format.
    stats_results : dict
        ``{task: {direction: {community: result}}}``.
    """
    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS

    df = convert_to_dataframe(metrics_dict)
    stats_results = perform_statistical_tests(df, correction_method, REMOVE_OUTLIERS, OUTLIER_IQR_K,
                                              community_sizes=community_sizes)
    create_community_strength_plot(df, stats_results, resolution, save_path, community_sizes)
    if save_path:
        extra = {'resolution': resolution} if resolution is not None else {}
        if not df.empty:
            extra['kinematics'] = df['kinematics'].iloc[0]
        stats_to_csv(stats_results, Path(save_path).with_suffix('.csv'), correction_method, **extra)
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


def perform_statistical_tests(df, correction_method='fdr_bh', remove_outliers=True, outlier_k=1.5,
                              community_sizes=None):
    """Mann-Whitney U test between the groups for each task, direction and community.

    Outliers are removed within each group first (``remove_outliers``,
    ``outlier_k``). The p-values of all TESTED comparisons are corrected
    together (``correction_method``: any ``statsmodels`` ``multipletests``
    method, or ``'none'``). Not tested, and not part of the correction
    family: matched community pairs with a singleton (``community_sizes``)
    and communities whose values are identical in both groups (e.g. all
    zero); see :func:`_compare_community`. Effect size: Cohen's d (pooled SD).

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`convert_to_dataframe` (one kinematic signal).
    correction_method : str
        Multiple-comparison correction.
    remove_outliers : bool
        Remove outliers within each group (IQR rule).
    outlier_k : float
        IQR multiplier.
    community_sizes : dict, optional
        ``{task: {direction: [(control_size, disease_size), ...]}}``, indexed
        by ``community_idx``.

    Returns
    -------
    dict
        ``{task: {direction: {community: {'test_status', 'statistic',
        'p_value', 'p_corrected', 'significant', group means/SDs/n,
        'cohens_d'}}}}``.
    """
    if df.empty:
        return {}
    _single_kinematic(df)

    groups = df['group'].unique()
    if len(groups) != 2:
        print(f"Warning: Expected 2 groups, found {len(groups)}: {groups}")
        return {}
    group1, group2 = groups

    results = {}
    flat = {}
    for task in df['task'].unique():
        results[task] = {}
        for direction in df['direction'].unique():
            results[task][direction] = {}
            cond = df[(df['task'] == task) & (df['direction'] == direction)]
            for community in sorted(cond['community'].unique(), key=_community_number):
                condition_data = cond[cond['community'] == community]
                sizes = None
                if community_sizes is not None:
                    sizes_for_dir = community_sizes.get(task, {}).get(direction, [])
                    idx = _community_number(community) - 1
                    if 0 <= idx < len(sizes_for_dir):
                        sizes = sizes_for_dir[idx]
                result = _compare_community(
                    condition_data[condition_data['group'] == group1]['strength'].values,
                    condition_data[condition_data['group'] == group2]['strength'].values,
                    group1, group2, remove_outliers, outlier_k, sizes)
                if result is None:
                    continue
                results[task][direction][community] = result
                flat[(task, direction, community)] = result

    # One correction family: all tested comparisons
    _apply_correction(flat, list(flat), correction_method)
    return results


def create_community_strength_plot(df, stats_results, resolution, save_path=None, community_sizes=None):
    """Box plots of intra-community strength per task, direction, community and group.

    Communities are labelled ``C<n>``, the same number as ``Community_<n>``
    in the CSV. Communities whose values are all 0 (no intra-community edges)
    are left out of the plot; untested communities are marked "n.t.".

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`convert_to_dataframe`.
    stats_results : dict
        Output of :func:`perform_statistical_tests`.
    resolution : float or None
        For the title (None: literature communities, independent of the
        resolution).
    save_path : str or Path, optional
        Figure file.
    community_sizes : dict, optional
        ``{task: {direction: [(control_size, disease_size), ...]}}`` indexed
        by ``community_idx``; marks singleton sides in the x-tick labels.
    """
    if df.empty:
        print("No data to plot")
        return None

    tasks = sorted(df['task'].unique())
    directions = ['full', 'AP', 'ML', 'V']  # Fixed order (full for full kinectomes)
    groups = sorted(df['group'].unique())
    clinical_groups = [g for g in groups if g != CONTROL_GROUP]
    clinical_label = clinical_groups[0] if clinical_groups else ''

    existing_directions = [d for d in directions if d in df['direction'].unique()]
    if len(existing_directions) == 0:
        print("No valid directions found in data")
        return None

    fig, axes = plt.subplots(len(tasks), len(existing_directions),
                             figsize=(5 * len(existing_directions), 4 * len(tasks)),
                             squeeze=False)
    group_colors = _group_colors(groups)

    title = (f'Intra-Community Strength Analysis (Resolution = {resolution})' if resolution is not None
             else 'Intra-Community Strength Analysis (literature communities)')
    fig.suptitle(title, fontsize=16, fontweight='bold')

    for task_idx, task in enumerate(tasks):
        for dir_idx, direction in enumerate(existing_directions):
            ax = axes[task_idx, dir_idx]
            subset = df[(df['task'] == task) & (df['direction'] == direction)]

            if subset.empty:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task} - {direction}')
                continue

            # Leave out communities where every value (both groups) is exactly 0:
            # they have no intra-community edges (singletons), so their
            # strength is trivially 0.
            _all_communities = sorted(subset['community'].unique(), key=_community_number)
            communities = [
                c for c in _all_communities
                if not np.allclose(subset[subset['community'] == c]['strength'].values, 0)
            ]
            n_dropped = len(_all_communities) - len(communities)
            subset = subset[subset['community'].isin(communities)]

            if subset.empty:
                ax.text(0.5, 0.5, 'All communities are singletons\n(no intra-community edges)',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task} - {direction}')
                continue

            positions, data_for_box, colors_for_box = [], [], []
            for comm_pos, community in enumerate(communities):
                for group_idx, group in enumerate(groups):
                    group_data = subset[(subset['community'] == community) &
                                        (subset['group'] == group)]['strength'].values
                    if len(group_data) > 0:
                        data_for_box.append(group_data)
                        positions.append(comm_pos * 1.2 + group_idx * 0.4)
                        colors_for_box.append(group_colors.get(group, f'C{group_idx}'))

            if data_for_box:
                bp = ax.boxplot(data_for_box, positions=positions, patch_artist=True,
                                widths=0.3, showfliers=True)
                for patch, color in zip(bp['boxes'], colors_for_box):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)

            # Significance: star and p-value in a single text element
            y_max = ax.get_ylim()[1]
            y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
            dir_results = stats_results.get(task, {}).get(direction, {})

            n_sig_shown = 0
            for comm_pos, community in enumerate(communities):
                result = dir_results.get(community)
                if result is not None and result.get('significant', False):
                    p_val = result['p_corrected']
                    p_text = 'p<0.001' if p_val < 0.001 else f'p={p_val:.3f}'
                    ax.text(comm_pos * 1.2 + 0.2, y_max + 0.06 * y_range, f'* {p_text}',
                            ha='center', va='bottom', fontsize=9, fontweight='bold', color='red')
                    n_sig_shown += 1

            if n_sig_shown > 0:
                ax.set_ylim(top=y_max + 0.22 * y_range)

            ax.set_title(f'{task} - {direction}'
                         + (f'  ({n_dropped} singleton community skipped)' if n_dropped == 1
                            else f'  ({n_dropped} singleton communities skipped)' if n_dropped > 1
                            else ''),
                         pad=16 if n_sig_shown > 0 else 6, fontsize=11)
            ax.set_ylabel('Intra-Community Strength')
            ax.grid(True, alpha=0.3)

            # x-tick labels: the community number of the CSV; singleton sides
            # (own communities) and untested communities are marked
            community_labels = []
            sizes_for_dir = (community_sizes or {}).get(task, {}).get(direction, [])
            for community in communities:
                number = _community_number(community)
                label = f'C{number}'
                if 0 <= number - 1 < len(sizes_for_dir):
                    control_size, disease_size = sizes_for_dir[number - 1]
                    singleton_note = []
                    if control_size == 1:
                        singleton_note.append(CONTROL_GROUP)
                    if disease_size == 1:
                        singleton_note.append(clinical_label)
                    if singleton_note:
                        label += f"\n({'+'.join(singleton_note)} singleton)"
                result = dir_results.get(community)
                if result is not None and result.get('test_status', 'tested') != 'tested':
                    label += "\nn.t."
                community_labels.append(label)
            ax.set_xticks([i * 1.2 + 0.2 for i in range(len(communities))])
            ax.set_xticklabels(community_labels, fontsize=8)

            if task_idx == 0 and dir_idx == 0:
                legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=group_colors.get(group, f'C{i}'),
                                                 alpha=0.7, label=group)
                                   for i, group in enumerate(groups)]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.close(fig)


# =============================================================================
# Threshold analysis (literature communities)
# =============================================================================

def _community_threshold_ratios(G, communities, threshold):
    """Share of intra-community edges with weight >= threshold, per community.

    Weights are r + ``GRAPH_WEIGHT_OFFSET`` (never negative), so a threshold
    t means r >= t - offset. A community without internal edges gets 0.
    """
    node_to_community = {}
    for i, community in enumerate(communities):
        for node in community:
            node_to_community[node] = i

    above = [0] * len(communities)
    total = [0] * len(communities)
    for node1, node2, data in G.edges(data=True):
        comm1 = node_to_community.get(node1, -1)
        if comm1 != -1 and comm1 == node_to_community.get(node2, -1):
            total[comm1] += 1
            if data['weight'] >= threshold:
                above[comm1] += 1

    return [a / t if t > 0 else 0 for a, t in zip(above, total)]


def analyze_threshold_ratios(subject_graphs, consensus_communities, full, threshold_list):
    """Share of intra-community edges above each threshold, per literature community.

    For every participant (average kinectome graph) and every value in
    ``threshold_list``, the share of edges within each community of
    ``CONSENSUS_COMMUNITIES`` whose weight (r + ``GRAPH_WEIGHT_OFFSET``) is
    >= the threshold.

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    consensus_communities : list[set[str]]
        Literature communities.
    full : bool
        Full or directional kinectomes.
    threshold_list : list[float]
        Weight thresholds (``MODULARITY_THRESHOLD_LIST``).

    Returns
    -------
    dict
        ``{threshold: {group: {sub_id: {task: {kinematic: {direction:
        np.array(share per community)}}}}}}``.
    """
    all_results = {threshold: subject_graphs.empty_scores() for threshold in threshold_list}

    for (group, sub_id, task, kinematics), (graphs, node_labels, exclude) in subject_graphs.items():
        graph_consensus = _consensus_for_graph(consensus_communities, full, exclude, node_labels)
        for direction, G in zip(_direction_labels_for_graphs(graphs), graphs):
            for threshold in threshold_list:
                ratios = _community_threshold_ratios(G, graph_consensus, threshold)
                all_results[threshold][group][sub_id][task][kinematics][direction] = np.array(ratios)

    return all_results


def perform_threshold_statistics(all_results, correction_method='fdr_bh', remove_outliers=True, outlier_k=1.5):
    """Mann-Whitney U test between the groups for every threshold, task, direction and community.

    Outliers are removed within each group first (``remove_outliers``,
    ``outlier_k``). The p-values are corrected within each threshold, task
    and direction (``correction_method``: any ``statsmodels``
    ``multipletests`` method, or ``'none'``). Communities whose values are
    identical in both groups (e.g. no edge above the threshold for anyone)
    are not tested and not part of the family (see :func:`_compare_community`).

    Returns
    -------
    dict
        ``{threshold: {task: {direction: {community: result}}}}``.
    """
    stats_results = {}

    for threshold, metrics in all_results.items():
        df = convert_to_dataframe(metrics)
        if df.empty:
            continue
        _single_kinematic(df)

        groups = df['group'].unique()
        if len(groups) != 2:
            continue
        group1, group2 = groups

        results = {}
        for task in df['task'].unique():
            results[task] = {}
            for direction in df['direction'].unique():
                results[task][direction] = {}
                cond = df[(df['task'] == task) & (df['direction'] == direction)]
                for community in sorted(cond['community'].unique(), key=_community_number):
                    condition_data = cond[cond['community'] == community]
                    result = _compare_community(
                        condition_data[condition_data['group'] == group1]['strength'].values,
                        condition_data[condition_data['group'] == group2]['strength'].values,
                        group1, group2, remove_outliers, outlier_k)
                    if result is not None:
                        results[task][direction][community] = result
                # Correction within this task-direction combination only
                _apply_correction(results[task][direction], list(results[task][direction]),
                                  correction_method)

        stats_results[threshold] = results

    return stats_results


def plot_threshold_results(all_results, stats_results, save_dir):
    """One figure per threshold: threshold ratio per community and group, with significance.

    Communities are labelled ``C<n>``, the same number as ``Community_<n>``
    in the CSV.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for threshold, metrics in all_results.items():
        df = convert_to_dataframe(metrics)
        if df.empty:
            continue

        tasks = sorted(df['task'].unique())
        directions = ['full', 'AP', 'ML', 'V']
        existing_directions = [d for d in directions if d in df['direction'].unique()]

        fig, axes = plt.subplots(len(tasks), len(existing_directions),
                                 figsize=(5 * len(existing_directions), 4 * len(tasks)),
                                 squeeze=False)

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

                communities = sorted(subset['community'].unique(), key=_community_number)
                positions, data_for_box, colors_for_box = [], [], []
                for comm_pos, community in enumerate(communities):
                    for group_idx, group in enumerate(groups):
                        group_data = subset[(subset['community'] == community) &
                                            (subset['group'] == group)]['strength'].values
                        if len(group_data) > 0:
                            data_for_box.append(group_data)
                            positions.append(comm_pos * 1.2 + group_idx * 0.4)
                            colors_for_box.append(group_colors.get(group, f'C{group_idx}'))

                if data_for_box:
                    bp = ax.boxplot(data_for_box, positions=positions, patch_artist=True,
                                    widths=0.3, showfliers=True)
                    for patch, color in zip(bp['boxes'], colors_for_box):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)

                dir_results = stats_results.get(threshold, {}).get(task, {}).get(direction, {})
                y_max = ax.get_ylim()[1]
                y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
                for comm_pos, community in enumerate(communities):
                    result = dir_results.get(community)
                    if result is not None and result.get('significant', False):
                        x_pos = comm_pos * 1.2 + 0.2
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

                community_labels = []
                for community in communities:
                    label = f'C{_community_number(community)}'
                    result = dir_results.get(community)
                    if result is not None and result.get('test_status', 'tested') != 'tested':
                        label += "\nn.t."
                    community_labels.append(label)
                ax.set_xticks([i * 1.2 + 0.2 for i in range(len(communities))])
                ax.set_xticklabels(community_labels)

                if task_idx == 0 and dir_idx == 0:
                    legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=group_colors.get(group, f'C{i}'),
                                                     alpha=0.7, label=group)
                                       for i, group in enumerate(groups)]
                    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

        plt.tight_layout()

        save_path = Path(save_dir) / f'threshold_ratio_{threshold}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved plot for threshold {threshold}")


def check_community_consistency(consensus_communities, marker_list):
    """Print which body segments belong to each literature community, and warn
    about markers that are in none (they are added as an extra community)."""
    print("Community Composition:")
    print("=" * 50)

    for i, community in enumerate(consensus_communities):
        print(f"\nCommunity {i+1}:")
        community_markers = [marker for marker in marker_list if marker in community]
        for marker in sorted(community_markers):
            print(f"  - {marker}")

    print(f"\nTotal markers in communities: {sum(len(comm) for comm in consensus_communities)}")
    print(f"Total markers in marker_list: {len(marker_list)}")

    all_community_markers = set()
    for community in consensus_communities:
        all_community_markers.update(community)

    missing_markers = set(marker_list) - all_community_markers
    if missing_markers:
        print(f"\nWARNING: markers in no CONSENSUS_COMMUNITIES community: {sorted(missing_markers)}. "
              f"They are added as an extra community in every analysis of the literature communities.")

    return consensus_communities


def run_threshold_analysis(subject_graphs, consensus_communities, marker_list, full, threshold_list,
                           result_base_path, correction_method='fdr_bh'):
    """Threshold analysis: ratios, group statistics, plots and CSV.

    Outputs go to ``result_base_path/modularity/threshold_ratio_plots/``.

    Parameters
    ----------
    subject_graphs : SubjectGraphs
        Output of :func:`load_subject_graphs`.
    consensus_communities : list[set[str]]
        Literature communities.
    marker_list : list[str]
        Marker names (for the community composition printout).
    full : bool
        Full or directional kinectomes.
    threshold_list : list[float]
        Weight thresholds (``MODULARITY_THRESHOLD_LIST``).
    result_base_path : str or Path
        Results folder.
    correction_method : str
        Multiple-comparison correction.

    Returns
    -------
    all_results, stats_results : dict
        See :func:`analyze_threshold_ratios` and :func:`perform_threshold_statistics`.
    """
    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS

    print("Checking community composition...")
    check_community_consistency(consensus_communities, marker_list)

    print("\nAnalyzing threshold ratios...")
    all_results = analyze_threshold_ratios(subject_graphs, consensus_communities, full, threshold_list)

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
    whole markers shuffled within the body parts of
    ``PERMUTATION_BODY_PARTS``; in full kinectomes the AP, ML and V rows of
    a marker move together and keep their direction). Histograms go to
    ``modularity/allegiance_matrices/``; rho and p of all comparisons are
    saved to ``modularity/allegiance_permutation_reso_<resolution>.csv``.

    Returns
    -------
    list[dict]
        One row per task, kinematic signal and direction.
    """
    from config import EXCLUDE_MARKERS_BY_TASK

    disease_label = clinical_group_name(diagnosis)
    rows = []
    for task in task_names:
        exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])
        effective_marker_list = [m for m in marker_list if m not in exclude] if exclude else marker_list
        for kinematic in kinematics_list:
            disease_data = average_group_allegiance_matrices.get(disease_label, {}).get(task, {}).get(kinematic, {})
            control_data = average_group_allegiance_matrices.get(CONTROL_GROUP, {}).get(task, {}).get(kinematic, {})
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

def modularity_main(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                    marker_list, result_base_path, full,
                    correlation_method, threshold, clustering_method, consensus_communities):
    """Run the modularity analysis (pipeline Step 4).

    Kinectomes are read from ``KINECTOME_SAVE_PATH``. The participants'
    average-kinectome graphs are loaded once; the literature-community
    strength and the threshold analysis (independent of the resolution) run
    once; everything else runs for every value of
    ``MODULARITY_RESOLUTION_LIST``. The Louvain allegiance matrices use
    ``N_JOBS`` worker processes.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list, task_names, tracking_systems, runs, pd_on :
        Kinematic signals, tasks, tracking systems, medication conditions and
        medication-ON participants (see ``config.py``). Only the first
        tracking system and medication condition are used.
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
        Community detection method (``CLUSTERING_METHOD``; only ``'louvain'``).
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``). Excluded markers
        are removed per task.
    """
    from config import (MODULARITY_CORRECTION_METHOD, MODULARITY_N_PERMUTATIONS,
                        MODULARITY_RESOLUTION_LIST, MODULARITY_THRESHOLD_LIST, N_JOBS)

    correction_method = MODULARITY_CORRECTION_METHOD
    _valid_methods = ('none', 'bonferroni', 'sidak', 'holm-sidak', 'holm', 'simes-hochberg', 'hommel',
                      'fdr_bh', 'fdr_by', 'fdr_tsbh', 'fdr_tsbky')
    if correction_method not in _valid_methods:
        raise ValueError(f"config.MODULARITY_CORRECTION_METHOD = '{correction_method}' is not valid. "
                         f"Choose one of: {list(_valid_methods)}.")
    if clustering_method != 'louvain':
        raise ValueError(f"config.CLUSTERING_METHOD = '{clustering_method}': only 'louvain' is supported.")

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

    # Matched groups and the participants' average-kinectome graphs (once)
    matched_groups = _matched_groups(diagnosis, task_names)
    print("  Step: load_subject_graphs (average kinectome of every participant)...")
    subject_graphs = load_subject_graphs(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on,
                                         marker_list, full, correlation_method, matched_groups)

    # Threshold analysis on the literature communities (independent of resolution)
    run_threshold_analysis(subject_graphs, consensus_communities, marker_list, full,
                           MODULARITY_THRESHOLD_LIST, result_base_path, correction_method)

    # Intra-community strength for the literature communities: the same
    # partition for everyone, so independent of the resolution (once)
    print("  Step: calculate_community_strength_metrics (literature/consensus communities)...")
    metrics_consensus = calculate_community_strength_metrics(subject_graphs, consensus_communities, full)
    _, stats_consensus = analyze_community_strength_data(
        metrics_consensus['intra_community_strength'], None,
        save_path=Path(result_base_path) / "modularity" / "intra_community_strength_CONSENSUS.png",
        correction_method=correction_method)
    _print_significant(stats_consensus, "intra-community strength (CONSENSUS)")

    # Modularity (Q) of every participant across the resolution sweep, for the
    # Q-vs-resolution plot and CSV at the end
    q_consensus_by_resolution = {}
    q_own_by_resolution = {}

    for resolution in MODULARITY_RESOLUTION_LIST:
        print(f"\n=== Modularity analysis at resolution = {resolution} ===")

        # Participants' average allegiance matrices (computed once per
        # resolution, then loaded from the saved file)
        print("  Step: load_allegiance_matrices (slow — runs Louvain per gait cycle)...")
        avg_subject_allegiance_matrices = load_allegiance_matrices(
            diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, marker_list,
            result_base_path, full, correlation_method, clustering_method, resolution,
            matched_groups=matched_groups, n_jobs=N_JOBS)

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

        # Each group's own communities (depend on resolution)
        print("  Step: calculate_community_strength_metrics_own (Louvain-detected communities)...")
        metrics_own, community_sizes_own = calculate_community_strength_metrics_own(
            subject_graphs, group_communities, diagnosis, task_names, kinematics_list, full)

        # Modularity Q with each participant's own communities
        print("  Step: calc_modularity_per_subject...")
        q_own_by_resolution[resolution] = calc_modularity_per_subject(subject_graphs, subject_communities, resolution)

        # Modularity Q with the literature communities
        print("  Step: calculate_modularity (consensus)...")
        q_consensus_by_resolution[resolution] = calculate_modularity(subject_graphs, consensus_communities,
                                                                     full, resolution)

        # Group comparison of intra-community strength (own communities)
        _, stats_own = analyze_community_strength_data(
            metrics_own['intra_community_strength'],
            resolution,
            save_path=Path(result_base_path) / "modularity" / f"intra_community_strength_LOUVAIN_reso_{str(resolution)}.png",
            correction_method=correction_method,
            community_sizes=community_sizes_own
        )
        _print_significant(stats_own, f"intra-community strength (LOUVAIN), resolution={resolution}")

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
