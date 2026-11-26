"""
patterns.py — Coordination patterns in kinectome graphs.
========================================================

Pipeline Step 3. Each participant's average (or std) kinectome is represented
as a complete weighted graph: body segments are nodes, their correlations are
edge weights. For every pattern length and start node:

1. **Participant patterns.** A path of ``length`` body segments is built from
   the start node, choosing at each step the unvisited neighbour ranked by
   ``PATTERN_TYPE`` (highest, 2nd or 3rd highest edge weight, i.e. most
   positive correlation, or lowest edge weight, i.e. most negative
   correlation). ``PATTERN_TYPE`` can be a list; the analysis then runs once
   per type, with separate output files.
2. **Reference pattern.** The pattern shared by most participants of
   ``PATTERN_REFERENCE_GROUP`` (the modal pattern; two patterns are the same
   if their edge sets are identical). Ties are broken deterministically (see
   :func:`get_avg_group_patterns`). Directional kinectomes get a separate
   reference pattern for each direction (AP, ML, V). Participants of each
   group are the age-matched roster of the analysed task.
3. **Group comparison.** The reference pattern is scored on every
   participant (``Path_Sum`` = sum of its edge weights in the participant's
   graph, edge weight = r + ``GRAPH_WEIGHT_OFFSET``) and compared between
   groups (t-test or Mann-Whitney U; outliers removed within each group,
   ``REMOVE_OUTLIERS``), corrected
   for multiple comparisons across start nodes with each method in
   ``PATTERN_CORRECTION_METHODS``.
4. **Pattern-length agreement.** For each length, the share of the reference
   group whose own pattern equals the reference pattern. The suggested
   ``PATTERN_MAX_LENGTH`` is the longest length, counting up from the
   shortest, whose mean agreement stays >= ``PATTERN_AGREEMENT_THRESHOLD``.

``compare_patterns_between_tasks`` compares the same reference patterns
between two tasks within subjects (paired).

Outputs (``RESULT_BASE_PATH/patterns/``)
----------------------------------------
- ``patterns_<type>_<matrix>_<ref group>_<task>_<full|directional>_<corr>.pkl``:
  saved results, reused on the next run and recomputed automatically when
  the analysis settings change.
- ``summary_<...>.csv``: one row per (length, start node, direction), with
  corrected p-values and significance for every correction method.
- ``correction_comparison_<...>.csv``: number of significant patterns per
  correction method, per direction and length.
- ``patternlength_<...>.csv`` / ``.png``: agreement per pattern length.

Settings (``config.py``): ``PATTERN_TYPE``, ``PATTERN_REFERENCE_GROUP``,
``PATTERN_MIN_LENGTH``, ``PATTERN_MAX_LENGTH``,
``PATTERN_MATRIX_TYPE``, ``PATTERN_CORRECTION_METHODS``,
``PATTERN_AGREEMENT_THRESHOLD``.
"""

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.data_utils.data_loader import kinectome_cache_key
from src.data_utils.groups import CONTROL_GROUP, clinical_group_name, get_matched_groups_for_task
from src.data_utils.statistics import iqr_keep_mask
from src.graph_utils.graphs import build_graph, jaccard_complete_communities
from src.kinectome_characteristics import calc_std_avg_matrices


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────

def _canonical_edges(edges):
    """Edge list ``[(u, v), ...]`` or ``[(u, v, data), ...]`` as a set of
    undirected edges ``(min(u, v), max(u, v))``."""
    return {(min(e[0], e[1]), max(e[0], e[1])) for e in edges}


def _reference_group_names(diagnosis):
    """``(reference group, compared group)`` from ``PATTERN_REFERENCE_GROUP``.

    Raises
    ------
    ValueError
        If ``PATTERN_REFERENCE_GROUP`` is neither the clinical group name
        (from ``diagnosis``) nor ``CONTROL_GROUP``.
    """
    from config import PATTERN_REFERENCE_GROUP

    clinical = clinical_group_name(diagnosis)
    valid = (CONTROL_GROUP, clinical)
    if PATTERN_REFERENCE_GROUP not in valid:
        raise ValueError(
            f"config.PATTERN_REFERENCE_GROUP = {PATTERN_REFERENCE_GROUP!r} is not one of "
            f"the two groups {list(valid)}."
        )
    other = clinical if PATTERN_REFERENCE_GROUP == CONTROL_GROUP else CONTROL_GROUP
    return PATTERN_REFERENCE_GROUP, other


# ──────────────────────────────────────────────────────────────────────────────
# Pattern extraction
# ──────────────────────────────────────────────────────────────────────────────

def ranked_pattern_subgraph(G, length, start_node, rank, largest=True):
    """Greedy path walk selecting the ``rank``-th neighbour by edge weight.

    Edge weights are ``r + GRAPH_WEIGHT_OFFSET`` and therefore never negative
    (see ``graphs.build_graph``), so ordering by weight is ordering by the
    signed correlation r. At each step the unvisited neighbours are ordered by
    edge weight and the neighbour at position ``rank`` is chosen:

    * ``largest=True``  → neighbours sorted from the highest to the lowest
      weight; rank 0 = the most positive correlation, rank 1 = 2nd, rank 2 =
      3rd most positive.
    * ``largest=False`` → neighbours sorted from the lowest to the highest
      weight; rank 0 = the most negative correlation (anti-phase segments).

    ``rank=0, largest=True`` is the pattern algorithm of Saegner et al. (2025),
    J NeuroEng Rehabil, doi:10.1186/s12984-025-01835-1.

    If fewer than ``rank + 1`` neighbours are available at a step, the walk
    falls back to the last available (closest-ranked) neighbour so the path
    can still reach the requested length. Node repetition is not allowed.

    Parameters
    ----------
    G : nx.Graph
        The input graph.
    length : int
        Number of nodes (body segments) in the path (edges = length - 1).
    start_node : node
        Node to start the path from.
    rank : int
        0-based rank of the neighbour to pick at each step.
    largest : bool
        Sort neighbours by descending (True) or ascending (False) weight.

    Returns
    -------
    subgraph : nx.Graph
        A path subgraph of the given length.

    Raises
    ------
    ValueError
        If ``start_node`` is not in ``G``, ``length`` < 2 or larger than the
        number of nodes, or the walk reaches a node without unvisited
        neighbours (missing edges, e.g. NaN correlations).
    """
    if start_node not in G:
        raise ValueError(f"Start node {start_node} is not in the graph.")
    if length < 2:
        raise ValueError("Length must be at least 2 to form a path.")
    if G.number_of_nodes() < length:
        raise ValueError(
            "Graph does not have enough nodes to form the path of the given length."
        )

    subgraph = G.__class__()
    visited = [start_node]
    current_node = start_node

    while len(visited) < length:
        neighbors = [
            (v, G[current_node][v]['weight'])
            for v in G.neighbors(current_node)
            if v not in visited and 'weight' in G[current_node][v]
        ]
        if not neighbors:
            raise ValueError(
                f"No path of the required length found from node {start_node}: "
                f"dead end at {current_node}."
            )

        # Order by weight, then take the rank-th (clamped to what exists).
        # All weights are >= 0, so abs() does not change the order.
        ordered = sorted(neighbors, key=lambda x: abs(x[1]), reverse=largest)
        pick = ordered[min(rank, len(ordered) - 1)]
        next_node = pick[0]
        visited.append(next_node)
        current_node = next_node

    subgraph.add_nodes_from((n, G.nodes[n]) for n in visited)
    for u, v in zip(visited, visited[1:]):
        subgraph.add_edge(u, v, **G.get_edge_data(u, v))

    return subgraph


# PATTERN_TYPE → (rank, largest) for the greedy neighbour choice at each step.
_PATTERN_TYPE_SPEC = {
    'max_weight':     (0, True),   # most positive r
    'max_weight_2nd': (1, True),   # 2nd most positive r
    'max_weight_3rd': (2, True),   # 3rd most positive r
    'min_weight':     (0, False),  # most negative r
}

_PATTERN_TYPE_LABEL = {
    'max_weight':     'highest (1st) weighted link',
    'max_weight_2nd': '2nd highest weighted link',
    'max_weight_3rd': '3rd highest weighted link',
    'min_weight':     'lowest weighted link (most negative r)',
}


def _pattern_types(setting):
    """``PATTERN_TYPE`` from config as a list of types (accepts a string or a list)."""
    types = [setting] if isinstance(setting, str) else list(setting)
    unknown = [t for t in types if t not in _PATTERN_TYPE_SPEC]
    if not types or unknown:
        raise ValueError(
            f"config.PATTERN_TYPE = {setting!r} is not supported. "
            f"Choose one or more of: {sorted(_PATTERN_TYPE_SPEC)}."
        )
    return list(dict.fromkeys(types))  # drop duplicates, keep order


def extract_pattern(G, pattern_length, start_node, pattern_type):
    """Extract one path subgraph according to ``pattern_type``.

    Parameters
    ----------
    G : nx.Graph
        Subject graph.
    pattern_length : int
        Number of nodes (body segments) in the path.
    start_node : node
        Starting marker.
    pattern_type : str
        One of the keys in ``_PATTERN_TYPE_SPEC``.

    Returns
    -------
    nx.Graph
        The extracted path subgraph.
    """
    if pattern_type not in _PATTERN_TYPE_SPEC:
        raise ValueError(
            f"Unknown PATTERN_TYPE '{pattern_type}'. "
            f"Expected one of {sorted(_PATTERN_TYPE_SPEC)}."
        )
    rank, largest = _PATTERN_TYPE_SPEC[pattern_type]
    return ranked_pattern_subgraph(
        G, length=pattern_length, start_node=start_node,
        rank=rank, largest=largest,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Core pattern functions
# ──────────────────────────────────────────────────────────────────────────────

def get_pattern_for_subject(all_kinectomes, marker_list, full,
                            pattern_length, start_node, pattern_type='max_weight',
                            matrix_type='avg', dropped=None):
    """Extract every participant's pattern, separately for each direction.

    For each participant, a weighted graph is built from their kinectome
    (``matrix_type``) and a path of ``pattern_length`` nodes is extracted from
    ``start_node`` (see :func:`extract_pattern`). A participant whose path
    cannot be built (``ValueError`` of :func:`ranked_pattern_subgraph`, e.g. a
    dead end because NaN correlations give no edge) has no pattern for this
    combination; it is recorded in ``dropped``.

    Parameters
    ----------
    all_kinectomes : dict
        ``{group: {sub_id: {task: {kinematic: {direction: {'avg': matrix, 'std': matrix}}}}}}``.
    marker_list : list[str]
        Ordered marker names (after exclusion).
    full : bool
        Whether kinectomes are full combined-direction matrices.
    pattern_length : int
        Number of nodes (body segments) in the path.
    start_node : str
        Starting node of the path.
    pattern_type : str, optional
        Traversal rule (default ``"max_weight"``).
    matrix_type : str, optional
        ``'avg'`` or ``'std'`` kinectome (default ``'avg'``).
    dropped : list, optional
        If given, ``(group, sub_id, direction, reason)`` is appended for every
        participant without a pattern.

    Returns
    -------
    dict
        ``{group: {key: [{'edges', 'nodes', 'graph', 'sub_id', 'direction'}]}}``
        where ``key`` = ``sub_id_task_kinematic_direction``.
    """
    subject_patterns = defaultdict(lambda: defaultdict(list))

    for group in all_kinectomes:
        for sub_id in all_kinectomes[group]:
            for task in all_kinectomes[group][sub_id]:
                for kinematic in all_kinectomes[group][sub_id][task]:
                    dirs = all_kinectomes[group][sub_id][task][kinematic]

                    if full and dirs.get('full') is not None:
                        graphs = build_graph(dirs['full'][matrix_type], marker_list)
                        direction_labels = ['full']
                    elif not full and all(
                        dirs.get(d) is not None for d in ['AP', 'ML', 'V']
                    ):
                        combined = np.stack(
                            [dirs['AP'][matrix_type], dirs['ML'][matrix_type], dirs['V'][matrix_type]],
                            axis=-1
                        )
                        graphs = build_graph(combined, marker_list)
                        direction_labels = ['AP', 'ML', 'V']
                    else:
                        continue

                    for idx, G in enumerate(graphs):
                        direction = direction_labels[idx]
                        try:
                            pattern_graph = extract_pattern(
                                G, pattern_length=pattern_length,
                                start_node=start_node,
                                pattern_type=pattern_type,
                            )
                        except ValueError as err:
                            if dropped is not None:
                                dropped.append((group, sub_id, direction, str(err)))
                            continue
                        key = f"{sub_id}_{task}_{kinematic}_{direction}"
                        subject_patterns[group][key].append({
                            'edges': list(pattern_graph.edges(data=True)),
                            'nodes': list(pattern_graph.nodes()),
                            'graph': pattern_graph,
                            'sub_id': sub_id,
                            'direction': direction,
                        })

    return subject_patterns


def _report_dropped_patterns(dropped, n_combinations):
    """Print how many participants had no pattern, and why.

    Parameters
    ----------
    dropped : list[tuple]
        ``(group, sub_id, direction, reason)`` entries collected by
        :func:`get_pattern_for_subject` over all combinations.
    n_combinations : int
        Number of (pattern length, start node) combinations analysed.
    """
    if not dropped:
        return
    per_subject = {}
    for group, sub_id, direction, reason in dropped:
        entry = per_subject.setdefault((group, sub_id), {'n': 0, 'reason': reason})
        entry['n'] += 1
    print(f"  WARNING: {len(per_subject)} participant(s) had no pattern in some of the "
          f"{n_combinations} (length, start node) combinations and were left out of "
          f"those combinations (reference pattern and agreement):")
    for (group, sub_id), entry in sorted(per_subject.items()):
        print(f"      {group} {sub_id}: {entry['n']} pattern(s) missing, "
              f"e.g. {entry['reason']}")


def get_avg_group_patterns(subject_patterns):
    """Find each group's reference (modal) pattern, separately per direction.

    Counts how many participants share each unique path (identical edge set)
    and takes the most frequent one as the group's pattern. Each direction
    (AP, ML, V, or 'full') gets its own reference pattern.

    Ties (several paths shared by the same, highest number of participants)
    are broken deterministically, independent of participant order: the path
    whose sorted edge list ``[(u, v), ...]`` (``u < v``) comes first
    alphabetically is chosen. The number of tied paths is returned as
    ``n_tied``.

    Parameters
    ----------
    subject_patterns : dict
        Output of :func:`get_pattern_for_subject`.

    Returns
    -------
    dict
        ``{group: {direction: {'edges', 'nodes', 'graph', 'n_subjects',
        'frequency', 'n_tied'}}}``. ``frequency`` = number of participants
        with exactly this path; ``n_subjects`` = participants with a pattern
        in this direction; ``n_tied`` = number of paths with that highest
        frequency (1 = no tie).
    """
    group_patterns = {}

    for group, subjects in subject_patterns.items():
        if not subjects:
            continue

        path_subjects = {}      # direction -> canonical path -> set of sub_ids
        path_store = {}         # direction -> canonical path -> one example pattern
        subjects_per_dir = {}   # direction -> set of sub_ids with a pattern

        for key, pattern_list in subjects.items():
            for pattern in pattern_list:
                direction = pattern['direction']
                sub_id = pattern['sub_id']
                canonical = frozenset(_canonical_edges(pattern['edges']))
                path_subjects.setdefault(direction, {}).setdefault(canonical, set()).add(sub_id)
                path_store.setdefault(direction, {})[canonical] = pattern
                subjects_per_dir.setdefault(direction, set()).add(sub_id)

        for direction, paths in path_subjects.items():
            # Most common path = shared by most participants; ties broken by
            # the sorted edge list (deterministic)
            top = max(len(s) for s in paths.values())
            tied = sorted((k for k in paths if len(paths[k]) == top), key=sorted)
            most_common_key = tied[0]
            best_pattern = path_store[direction][most_common_key]

            group_patterns.setdefault(group, {})[direction] = {
                'edges':      best_pattern['edges'],
                'nodes':      best_pattern['nodes'],
                'graph':      best_pattern['graph'],
                'n_subjects': len(subjects_per_dir[direction]),
                'frequency':  top,
                'n_tied':     len(tied),
            }

    return group_patterns


def get_pattern_values_for_subjects(all_kinectomes, group_patterns, full,
                                    marker_list, matrix_type='avg'):
    """Score the reference patterns on every participant.

    For each reference pattern, the participant's graph is built and the
    weights of the pattern's edges are summed (``Path_Sum``). Each direction
    is scored with its own reference pattern.

    Parameters
    ----------
    all_kinectomes : dict
        Nested kinectome dict (see :func:`get_pattern_for_subject`).
    group_patterns : dict
        Output of :func:`get_avg_group_patterns`.
    full : bool
        Whether kinectomes are full matrices.
    marker_list : list[str]
        Ordered marker names.
    matrix_type : str, optional
        ``'avg'`` or ``'std'`` kinectome (default ``'avg'``).

    Returns
    -------
    pd.DataFrame
        Columns: ``Pattern_Group``, ``Subject_Group``, ``Subject``, ``Task``,
        ``Kinematics``, ``Direction``, ``Pattern``, ``Path_Sum``,
        ``Weakest_Link`` (the pattern edge with the lowest weight, i.e. the
        lowest r, in this participant), ``Drop_Reason`` (why ``Path_Sum`` is
        NaN, e.g. a missing edge from a NaN correlation).
    """
    pattern_values_data = []

    for pattern_group, direction_patterns in group_patterns.items():

        for subject_group in all_kinectomes:
            for sub_id in all_kinectomes[subject_group]:
                for task in all_kinectomes[subject_group][sub_id]:
                    for kinematic in all_kinectomes[subject_group][sub_id][task]:
                        dirs = all_kinectomes[subject_group][sub_id][task][kinematic]

                        direction_list = (
                            ['full'] if full and dirs.get('full')
                            else [d for d in ['AP', 'ML', 'V'] if dirs.get(d) is not None]
                        )

                        for direction in direction_list:
                            group_pattern = direction_patterns.get(direction)
                            if group_pattern is None:
                                continue
                            group_pattern_edges = [(u, v) for u, v, _ in group_pattern['edges']]
                            pattern_name = ' → '.join(group_pattern['nodes'])

                            matrix = dirs[direction][matrix_type] if dirs[direction] else None
                            if matrix is None:
                                continue

                            # Full kinectome: pass the raw 2D matrix so build_graph
                            # expands marker_list to per-direction node labels.
                            # Directional: a single 2D slice must be given a trailing
                            # axis so build_graph treats it as one direction with
                            # base-marker node labels.
                            if full:
                                G = build_graph(matrix, marker_list)[0]
                            else:
                                G = build_graph(
                                    np.expand_dims(matrix, -1) if matrix.ndim == 2 else matrix,
                                    marker_list
                                )[0]

                            edge_weights = []
                            edge_weights_with_nodes = []
                            missing_edges = []

                            for u, v in group_pattern_edges:
                                if G.has_edge(u, v):
                                    w = G[u][v].get('weight', 0)
                                    edge_weights.append(w)
                                    edge_weights_with_nodes.append((w, (u, v)))
                                else:
                                    missing_edges.append((u, v))

                            if not missing_edges and edge_weights:
                                path_sum = sum(edge_weights)
                                _, weakest_edge = min(
                                    edge_weights_with_nodes, key=lambda x: x[0]
                                )
                                weakest_link = f"{weakest_edge[0]}-{weakest_edge[1]}"
                                drop_reason = ''
                            else:
                                path_sum = np.nan
                                weakest_link = None
                                # Record the missing edge(s), so a dropped
                                # participant can be traced to an exact edge.
                                if missing_edges:
                                    drop_reason = (
                                        'missing_edge:' +
                                        ','.join(f'{u}-{v}' for u, v in missing_edges)
                                    )
                                else:
                                    drop_reason = 'no_edges'

                            pattern_values_data.append({
                                'Pattern_Group':  pattern_group,
                                'Subject_Group':  subject_group,
                                'Subject':        sub_id,
                                'Task':           task,
                                'Kinematics':     kinematic,
                                'Direction':      direction,
                                'Pattern':        pattern_name,
                                'Path_Sum':       path_sum,
                                'Weakest_Link':   weakest_link,
                                'Drop_Reason':    drop_reason,
                            })

    return pd.DataFrame(pattern_values_data)


def compare_groups_statistical(pattern_values_df, pattern_group,
                               subject_group1, subject_group2,
                               kinematics=None, direction=None, task=None):
    """Compare pattern strength between two groups statistically.

    Automatically selects t-test (normal data) or Mann-Whitney U (otherwise),
    checked per group with Shapiro-Wilk.  Effect size: Cohen's d (t-test) or
    rank-biserial correlation r (Mann-Whitney U); positive = ``subject_group1``
    larger. In the summary CSV, |effect| is labelled small/medium/large
    following Cohen (1988): 0.2 / 0.5 / 0.8 for Cohen's d, and the
    correlation cut-offs 0.1 / 0.3 / 0.5 for r (see :func:`_effect_label`).

    Parameters
    ----------
    pattern_values_df : pd.DataFrame
        Output of :func:`get_pattern_values_for_subjects`.
    pattern_group : str
        Reference group whose pattern is used (e.g. ``'Control'``).
    subject_group1 : str
        First group (e.g. ``'Control'``).
    subject_group2 : str
        Second group (e.g. ``'Parkinson'``).
    kinematics, direction, task : str, optional
        Filters applied before comparison.

    Returns
    -------
    dict or None
        Statistical results (``p_value`` unrounded), or None if fewer than 3
        participants in either group.

    Outliers are removed within each group before the test when
    ``REMOVE_OUTLIERS`` is set (``OUTLIER_IQR_K``).
    """
    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS

    def _filter(df, group=None):
        mask = df['Pattern_Group'] == pattern_group
        if group is not None:
            mask &= df['Subject_Group'] == group
        if kinematics:
            mask &= df['Kinematics'] == kinematics
        if direction:
            mask &= df['Direction'] == direction
        if task:
            mask &= df['Task'] == task
        return df[mask]

    # ── How many participants actually enter this comparison? ────────────────
    # With a fully connected graph every participant should score every
    # reference pattern. If fewer are retained (NaN Path_Sum), the reason is
    # printed so it can be traced to an exact edge.
    rows1 = _filter(pattern_values_df, subject_group1)
    rows2 = _filter(pattern_values_df, subject_group2)

    data1 = rows1['Path_Sum'].dropna()
    data2 = rows2['Path_Sum'].dropna()

    n1_total, n1_kept = len(rows1), len(data1)
    n2_total, n2_kept = len(rows2), len(data2)
    n1_uniq = rows1['Subject'].nunique()
    n2_uniq = rows2['Subject'].nunique()

    def _drop_report(rows, group):
        dropped = rows[rows['Path_Sum'].isna()]
        if dropped.empty:
            return ''
        if 'Drop_Reason' in dropped.columns:
            reasons = dropped['Drop_Reason'].value_counts().to_dict()
            detail = '; '.join(f'{r}×{c}' for r, c in reasons.items())
        else:
            detail = 'unknown'
        subs = ','.join(sorted(dropped['Subject'].unique()))
        return f"[{group}] {len(dropped)} dropped ({subs}) reasons: {detail}"

    if n1_kept != n1_total or n2_kept != n2_total:
        print(f"  ⚠ SUBJECT DROP in {task} {direction} {kinematics} "
              f"({pattern_group} pattern): "
              f"{subject_group1} {n1_kept}/{n1_total} (unique subj={n1_uniq}), "
              f"{subject_group2} {n2_kept}/{n2_total} (unique subj={n2_uniq})")
        rep1 = _drop_report(rows1, subject_group1)
        rep2 = _drop_report(rows2, subject_group2)
        if rep1:
            print(f"      {rep1}")
        if rep2:
            print(f"      {rep2}")

    # Outliers within each group
    n1_out = n2_out = 0
    if REMOVE_OUTLIERS:
        keep1 = iqr_keep_mask(data1.values, OUTLIER_IQR_K)
        keep2 = iqr_keep_mask(data2.values, OUTLIER_IQR_K)
        n1_out, n2_out = int((~keep1).sum()), int((~keep2).sum())
        data1, data2 = data1[keep1], data2[keep2]

    if len(data1) < 3 or len(data2) < 3:
        print(f"  ✗ SKIPPED (n<3) in {task} {direction} {kinematics}: "
              f"{subject_group1} n={len(data1)}, {subject_group2} n={len(data2)}")
        return None

    # Most common weakest link per group, within this comparison
    raw1 = rows1['Weakest_Link'].value_counts()
    raw2 = rows2['Weakest_Link'].value_counts()

    weakest1 = raw1.index[0] if not raw1.empty else 'N/A'
    weakest2 = raw2.index[0] if not raw2.empty else 'N/A'

    pattern_rows = _filter(pattern_values_df)
    pattern_name = pattern_rows['Pattern'].iloc[0] if not pattern_rows.empty else 'N/A'

    _, p_norm1 = stats.shapiro(data1)
    _, p_norm2 = stats.shapiro(data2)
    normal = (p_norm1 > 0.05) and (p_norm2 > 0.05)

    if normal and len(data1) > 5 and len(data2) > 5:
        _, p_lev = stats.levene(data1, data2)
        stat, p = stats.ttest_ind(data1, data2, equal_var=(p_lev > 0.05))
        test_type = f"t-test (equal_var={p_lev > 0.05})"
        pooled_std = np.sqrt(
            ((len(data1) - 1) * data1.std(ddof=1) ** 2 +
             (len(data2) - 1) * data2.std(ddof=1) ** 2) /
            (len(data1) + len(data2) - 2)
        )
        effect = (data1.mean() - data2.mean()) / pooled_std if pooled_std > 0 else np.nan
    else:
        stat, p = stats.mannwhitneyu(data1, data2, alternative='two-sided')
        test_type = "Mann-Whitney U"
        # scipy's U is the U of data1, so r = 2U/(n1*n2) - 1 (positive = group1 larger)
        effect = (2 * stat) / (len(data1) * len(data2)) - 1

    sig = ('p<0.001' if p < 0.001 else 'p<0.01' if p < 0.01
           else 'p<0.05' if p < 0.05 else 'n.s.')
    print(f"  {subject_group1} (n={len(data1)}) vs {subject_group2} (n={len(data2)}) | "
          f"{pattern_group} pattern | {task} {direction} {kinematics}: "
          f"stat={stat:.3f}, p={p:.4f} ({sig}), effect={effect:.3f}")

    return {
        'pattern_group':   pattern_group,
        'subject_group1':  subject_group1,
        'subject_group2':  subject_group2,
        'task':            task,
        'kinematics':      kinematics,
        'direction':       direction,
        'pattern':         pattern_name,
        'weakest_link_g1': weakest1,
        'weakest_link_g2': weakest2,
        'test_type':       test_type,
        'statistic':       stat,
        'p_value':         p,
        'normal':          normal,
        'g1_mean':         round(data1.mean(), 3),
        'g1_std':          round(data1.std(ddof=1), 3),
        'g1_n':            len(data1),
        'g1_n_total':      n1_total,
        'g1_n_dropped':    n1_total - n1_kept,
        'g1_n_outliers':   n1_out,
        'g2_mean':         round(data2.mean(), 3),
        'g2_std':          round(data2.std(ddof=1), 3),
        'g2_n':            len(data2),
        'g2_n_total':      n2_total,
        'g2_n_dropped':    n2_total - n2_kept,
        'g2_n_outliers':   n2_out,
        'effect_size':     round(effect, 3),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Multiple-comparison correction
# ──────────────────────────────────────────────────────────────────────────────

# Methods of statsmodels.stats.multitest.multipletests
_CORRECTION_METHODS = (
    'bonferroni', 'sidak', 'holm-sidak', 'holm', 'simes-hochberg', 'hommel',
    'fdr_bh', 'fdr_by', 'fdr_tsbh', 'fdr_tsbky',
)


def _effect_label(effect, test_type):
    """Size label of an effect (Cohen 1988).

    Cohen's d (t-test): small >= 0.2, medium >= 0.5, large >= 0.8.
    Rank-biserial correlation r (Mann-Whitney U): small >= 0.1,
    medium >= 0.3, large >= 0.5. '' if the effect is not finite.
    """
    if effect is None or not np.isfinite(effect):
        return ''
    small, medium, large = ((0.1, 0.3, 0.5) if str(test_type).startswith('Mann-Whitney')
                            else (0.2, 0.5, 0.8))
    a = abs(effect)
    return ('large' if a >= large else 'medium' if a >= medium
            else 'small' if a >= small else 'negligible')


def _p_level(p):
    """Significance label of a p-value."""
    if not np.isfinite(p):
        return ''
    return ('p<0.001' if p < 0.001
            else 'p<0.01'  if p < 0.01
            else 'p<0.05'  if p < 0.05
            else 'n.s.')


def correct_within_families(summary_df, methods, family_size, alpha=0.05):
    """Correct the pattern p-values for multiple comparisons.

    A family is all start nodes of one pattern length and direction
    (``family_size`` = number of start nodes). Start nodes without a test
    (e.g. fewer than 3 participants) count as p = 1, so every family has the
    same size. With ``'bonferroni'`` this gives ``min(p * family_size, 1)``.

    Adds three columns per method: ``p_value_<method>`` (adjusted p-value),
    ``significant_<method>`` (the method's decision at ``alpha``) and
    ``p_level_<method>``.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary table with columns ``pattern_length``, ``direction`` and
        ``p_value_raw``.
    methods : list[str]
        Correction methods (see ``_CORRECTION_METHODS``).
    family_size : int
        Number of start nodes per pattern length and direction.
    alpha : float, optional
        Family-wise error rate / false discovery rate (default 0.05).

    Returns
    -------
    pd.DataFrame
        ``summary_df`` with the added columns.
    """
    for method in methods:
        summary_df[f'p_value_{method}'] = np.nan
        summary_df[f'significant_{method}'] = False
        summary_df[f'p_level_{method}'] = ''

    for _, grp_idx in summary_df.groupby(['pattern_length', 'direction']).groups.items():
        p_raw = summary_df.loc[grp_idx, 'p_value_raw'].astype(float).to_numpy()
        finite = np.isfinite(p_raw)
        n_pad = max(family_size - int(finite.sum()), 0)
        p_family = np.concatenate([p_raw[finite], np.ones(n_pad)])

        for method in methods:
            reject, p_adj, _, _ = multipletests(p_family, alpha=alpha, method=method)
            adj = np.full(len(p_raw), np.nan)
            sig = np.zeros(len(p_raw), dtype=bool)
            adj[finite] = p_adj[:finite.sum()]
            sig[finite] = reject[:finite.sum()]
            summary_df.loc[grp_idx, f'p_value_{method}'] = adj
            summary_df.loc[grp_idx, f'significant_{method}'] = sig
            summary_df.loc[grp_idx, f'p_level_{method}'] = [_p_level(p) for p in adj]

    return summary_df


def correction_comparison_table(summary_df, methods):
    """Number of significant patterns per correction method.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary table after :func:`correct_within_families`.
    methods : list[str]
        Correction methods.

    Returns
    -------
    pd.DataFrame
        One row per direction and pattern length (plus one ``all`` row per
        direction): number of tests, significant uncorrected, and
        significant per method.
    """
    cols = ['significant_raw'] + [f'significant_{m}' for m in methods]
    names = {'significant_raw': 'uncorrected', **{f'significant_{m}': m for m in methods}}
    rows = []
    for direction, ddf in summary_df.groupby('direction', sort=False):
        per_length = ddf.groupby('pattern_length')
        tab = per_length[cols].sum().astype(int)
        tab.insert(0, 'n_tests', per_length.size())
        tab = tab.reset_index()
        tab['pattern_length'] = tab['pattern_length'].astype(str)
        total = {'pattern_length': 'all', 'n_tests': len(ddf),
                 **{c: int(ddf[c].sum()) for c in cols}}
        tab = pd.concat([tab, pd.DataFrame([total])], ignore_index=True)
        tab.insert(0, 'direction', direction)
        rows.append(tab)
    return pd.concat(rows, ignore_index=True).rename(columns=names)


# ──────────────────────────────────────────────────────────────────────────────
# Pattern-length agreement
# ──────────────────────────────────────────────────────────────────────────────

def pattern_length_agreement(summary_df, save_dir, file_stem, threshold):
    """Agreement on the reference pattern for each pattern length.

    Agreement of one reference pattern = share of the reference group whose
    own pattern equals it (``pattern_frequency / pattern_n_subjects``).
    Agreement is high for short patterns and decays as paths lengthen into
    weaker, noisier edges. For each direction, the suggested maximum pattern
    length is the longest length, counting up from the shortest, whose mean
    agreement stays >= ``threshold``.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary table of :func:`patterns_main` (columns ``direction``,
        ``pattern_length``, ``pattern_frequency``, ``pattern_n_subjects``).
    save_dir : Path
        Output folder.
    file_stem : str
        Stem of the summary CSV; outputs are named
        ``patternlength_<...>.csv`` / ``.png``.
    threshold : float
        Agreement threshold (``PATTERN_AGREEMENT_THRESHOLD``).

    Returns
    -------
    table : pd.DataFrame
        Per direction and length: number of patterns, mean and median
        agreement, and share of patterns with agreement >= threshold.
    suggested_max : dict[str, int or None]
        Suggested maximum pattern length per direction.
    """
    import matplotlib.pyplot as plt

    df = summary_df.copy()
    df['pattern_frequency'] = pd.to_numeric(df['pattern_frequency'], errors='coerce')
    df['pattern_n_subjects'] = pd.to_numeric(df['pattern_n_subjects'], errors='coerce')
    df = df[df['pattern_n_subjects'] > 0].copy()
    if df.empty:
        print("  Pattern-length agreement: no patterns to evaluate.")
        return pd.DataFrame(), {}
    df['agreement'] = df['pattern_frequency'] / df['pattern_n_subjects']

    tables, suggested_max = [], {}
    for direction, ddf in df.groupby('direction', sort=False):
        g = ddf.groupby('pattern_length')
        tab = pd.DataFrame({
            'n_patterns': g.size(),
            'mean_agreement': g['agreement'].mean(),
            'median_agreement': g['agreement'].median(),
            'frac_ge_thresh': g['agreement'].apply(lambda s: float((s >= threshold).mean())),
        }).reset_index().sort_values('pattern_length')

        # Longest length, counting up from the shortest, with mean agreement
        # >= threshold (the contiguous stable range)
        cut = None
        for _, row in tab.iterrows():
            if row['mean_agreement'] >= threshold:
                cut = int(row['pattern_length'])
            else:
                break
        suggested_max[direction] = cut
        tab.insert(0, 'direction', direction)
        tables.append(tab)

    table = pd.concat(tables, ignore_index=True)

    print("\n  Pattern-length agreement (share of the reference group sharing the reference pattern):")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for direction, cut in suggested_max.items():
        if cut is not None:
            print(f"  Suggested PATTERN_MAX_LENGTH ({direction}) = {cut}  "
                  f"(longest length from the shortest up with mean agreement >= {threshold})")
        else:
            print(f"  ({direction}) No length reaches the agreement threshold — "
                  f"lower PATTERN_AGREEMENT_THRESHOLD or inspect the data.")

    out_stem = file_stem.replace('summary_', 'patternlength_')
    table.to_csv(save_dir / f"{out_stem}.csv", index=False)

    directions = list(suggested_max)
    fig, axes = plt.subplots(1, len(directions), figsize=(7 * len(directions), 4.5), squeeze=False)
    for ax, direction in zip(axes[0], directions):
        tab = table[table['direction'] == direction]
        cut = suggested_max[direction]
        ax.plot(tab['pattern_length'], tab['mean_agreement'], 'o-', label='mean')
        ax.plot(tab['pattern_length'], tab['median_agreement'], 's--', alpha=0.6, label='median')
        ax.axhline(threshold, color='r', ls=':', label=f'threshold = {threshold}')
        if cut is not None:
            ax.axvline(cut, color='g', ls=':', label=f'suggested max = {cut}')
        ax.set_xlabel('pattern length (number of segments in path)')
        ax.set_ylabel('cross-subject agreement\n(modal freq / n subjects)')
        ax.set_title(f'Dominant-pattern stability vs length ({direction})\n{file_stem}.csv', fontsize=9)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_dir / f"{out_stem}.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: {out_stem}.csv / .png")

    return table, suggested_max


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def _load_average_kinectomes(marker_list, diagnosis, kinematics_list, task_names, tracking_systems,
                             run, pd_on, full, correlation, task_disease_ids, task_control_ids):
    """Participant average/std kinectomes (``calc_std_avg_matrices``).

    Checks that the rosters used by ``calc_std_avg_matrices`` are the ones
    the caller keyed its saved results on (``task_disease_ids``,
    ``task_control_ids``).
    """
    all_kinectomes, _, loaded_disease_ids, loaded_control_ids = calc_std_avg_matrices(
        diagnosis, kinematics_list, task_names, tracking_systems, run,
        pd_on, full, correlation, marker_list=marker_list)
    for task in task_names:
        if (sorted(loaded_disease_ids.get(task, [])) != sorted(task_disease_ids.get(task, []))
                or sorted(loaded_control_ids.get(task, [])) != sorted(task_control_ids.get(task, []))):
            raise RuntimeError(f"The matched groups of task '{task}' changed between "
                               f"get_matched_groups_for_task and calc_std_avg_matrices.")
    return all_kinectomes


def _patterns_for_type(pattern_type, pattern_task, kinectome_cache, matched_groups,
                       marker_list_affect, diagnosis, kinematics_list, task_names,
                       tracking_systems, run, pd_on, result_base_path, full, correlation):
    """Run the pattern analysis for one pattern type (see :func:`patterns_main`).

    Loads the participant kinectomes (once; shared between pattern types via
    ``kinectome_cache``), keeps the age-matched participants of
    ``pattern_task``, then for every (pattern_length, start_node):

    1. extracts each participant's pattern (``pattern_type``),
    2. finds the reference group's modal pattern (per direction),
    3. scores it on every participant of both groups,
    4. compares the scores between groups, per direction.

    Results are saved to a pickle and reused on the next run as long as the
    analysis settings, the group rosters and the kinectome files are
    unchanged; otherwise they are recomputed. The summary CSV and the
    pattern-length agreement are always regenerated.

    Parameters
    ----------
    pattern_type : str
        One of the keys in ``_PATTERN_TYPE_SPEC``.
    pattern_task : str
        Task of the analysis (one entry of ``TASK_NAMES``).
    kinectome_cache : dict
        Filled with the loaded kinectomes on first use and reused afterwards.
    matched_groups : tuple
        ``(task_disease_ids, task_control_ids, kinectome_key)``: the matched
        rosters per task (``groups.get_matched_groups_for_task``) and
        ``data_loader.kinectome_cache_key`` of their kinectome files.
    marker_list_affect : list[str]
        Marker names in affected-side order.
    diagnosis : list[str]
        Diagnosis column name(s) from the demographics file.
    kinematics_list : list[str]
        Kinematic signal, one entry (e.g. ``['acc']``).
    task_names : list[str]
        Tasks to load (``pattern_task`` must be one of them).
    tracking_systems : list[str]
        Tracking system, one entry (e.g. ``['omc']``).
    run : list[str]
        Medication condition, one entry (e.g. ``['on']``).
    pd_on : list[str]
        PD subject IDs measured in ON state without run token in filename.
    result_base_path : str or Path
        Root results directory. Outputs go to ``result_base_path/patterns/``.
    full : bool
        Use full combined-direction kinectomes.
    correlation : str
        Correlation method (e.g. ``'pears'``).

    Returns
    -------
    dict
        ``{(pattern_length, start_node, direction): result}``.
    """
    from config import (
        EXCLUDE_MARKERS_BY_TASK,
        GRAPH_WEIGHT_OFFSET,
        MATCH_SUBJECTS_ACROSS_TASKS,
        OUTLIER_IQR_K,
        REMOVE_OUTLIERS,
        PATTERN_AGREEMENT_THRESHOLD,
        PATTERN_CORRECTION_METHODS,
        PATTERN_MATRIX_TYPE,
        PATTERN_MAX_LENGTH,
        PATTERN_MIN_LENGTH,
    )

    ref_group, compare_group = _reference_group_names(diagnosis)
    clinical_group = clinical_group_name(diagnosis)
    task_disease_ids, task_control_ids, kinectome_key = matched_groups
    roster = {clinical_group: set(task_disease_ids.get(pattern_task, [])),
              CONTROL_GROUP: set(task_control_ids.get(pattern_task, []))}
    kinematic = kinematics_list[0]

    save_dir = Path(result_base_path) / 'patterns'
    save_dir.mkdir(parents=True, exist_ok=True)

    # Full kinectomes have a single 'full' matrix, directional ones AP/ML/V.
    analysis_directions = ['full'] if full else ['AP', 'ML', 'V']
    direction_token = 'full' if full else 'directional'

    pattern_type_label = _PATTERN_TYPE_LABEL[pattern_type]

    correction_methods = list(PATTERN_CORRECTION_METHODS)
    unknown = [m for m in correction_methods if m not in _CORRECTION_METHODS]
    if unknown or not correction_methods:
        raise ValueError(
            f"config.PATTERN_CORRECTION_METHODS = {PATTERN_CORRECTION_METHODS} is not valid. "
            f"Choose one or more of: {list(_CORRECTION_METHODS)}."
        )

    pickle_path = save_dir / (
        f"patterns_{pattern_type}_{PATTERN_MATRIX_TYPE}_{ref_group}_"
        f"{pattern_task}_{direction_token}_{correlation}.pkl"
    )

    # Effective markers after task-specific exclusion. This is the BASE marker
    # list passed to build_graph, which expands it to per-direction labels for
    # full (2D) kinectomes.
    exclude = EXCLUDE_MARKERS_BY_TASK.get(pattern_task, [])
    effective_markers = [m for m in marker_list_affect if m not in exclude]

    # Start nodes. For full kinectomes the graph nodes are the expanded
    # per-direction labels ('head_AP', ...); for directional kinectomes they
    # are the base markers.
    if full:
        start_nodes = [f"{m}_{d}" for m in effective_markers for d in ['AP', 'ML', 'V']]
    else:
        start_nodes = list(effective_markers)

    # Settings that change the results but not the file name. If any differs
    # from the saved results (including the group rosters and the kinectome
    # files), they are recomputed.
    settings = {
        'format': 4,
        'graph_weight_offset': GRAPH_WEIGHT_OFFSET,
        'remove_outliers': REMOVE_OUTLIERS,
        'outlier_iqr_k': OUTLIER_IQR_K,
        'diagnosis': list(diagnosis),
        'task_names': list(task_names),
        'kinematics': list(kinematics_list),
        'tracking_systems': list(tracking_systems),
        'run': list(run),
        'pd_on': list(pd_on),
        'match_subjects_across_tasks': MATCH_SUBJECTS_ACROSS_TASKS,
        'pattern_min_length': PATTERN_MIN_LENGTH,
        'pattern_max_length': PATTERN_MAX_LENGTH,
        'start_nodes': list(start_nodes),
        'roster': {g: sorted(ids) for g, ids in roster.items()},
        'kinectome_files': kinectome_key,
    }

    # ── Load saved results if they match the current settings ────────────────
    all_results = None
    if pickle_path.exists():
        with open(pickle_path, 'rb') as fh:
            saved = pickle.load(fh)
        saved_settings = saved.get('settings') if isinstance(saved, dict) else None
        if saved_settings == settings:
            all_results = saved['results']
            print(f"Loading existing patterns from: {pickle_path.name}")
            print(f"  Loaded {len(all_results)} pattern combinations.")
        else:
            if saved_settings is None:
                reason = "saved in an older format"
            else:
                changed = sorted(k for k in set(settings) | set(saved_settings)
                                 if settings.get(k) != saved_settings.get(k))
                reason = f"settings changed: {', '.join(changed)}"
            print(f"Saved patterns in {pickle_path.name} are out of date ({reason}) — recomputing.")

    if all_results is None:
        # ── Compute from scratch ──────────────────────────────────────────────
        print("Computing patterns...")
        print(f"  Reference group : {ref_group}")
        print(f"  Task            : {pattern_task}")
        print(f"  Kinectomes      : {'full' if full else 'directional (AP, ML, V)'}")
        print(f"  Pattern type    : {pattern_type}  ({pattern_type_label})")
        print(f"  Lengths         : {PATTERN_MIN_LENGTH}–{PATTERN_MAX_LENGTH}")
        print(f"  Results file    : {pickle_path.name}")
        if exclude:
            print(f"  Excluding markers for {pattern_task}: {exclude}")

        # Load kinectomes once — reused for all (length, start_node) combinations
        # and for all pattern types.
        if 'all_kinectomes' not in kinectome_cache:
            print("  Loading kinectomes...")
            kinectome_cache['all_kinectomes'] = _load_average_kinectomes(
                marker_list_affect, diagnosis, kinematics_list, task_names, tracking_systems, run,
                pd_on, full, correlation, task_disease_ids, task_control_ids)
        else:
            print("  Using the kinectomes already loaded for the previous pattern type.")
        all_kinectomes = kinectome_cache['all_kinectomes']

        # Keep only pattern_task and its matched roster; participants without
        # all directions are excluded.
        task_kinectomes = {}
        dropped_at_filter = {}
        for group in (ref_group, compare_group):
            task_kinectomes[group] = {}
            dropped_at_filter[group] = []
            for sub_id in sorted(roster[group]):
                sub_data = all_kinectomes.get(group, {}).get(sub_id, {})
                dirs = sub_data.get(pattern_task, {}).get(kinematic)
                if not dirs:
                    dropped_at_filter[group].append(f"{sub_id}(no_data)")
                    continue
                missing = [d for d in analysis_directions if dirs.get(d) is None]
                if missing:
                    dropped_at_filter[group].append(f"{sub_id}(missing:{'/'.join(missing)})")
                    continue
                task_kinectomes[group][sub_id] = {pattern_task: {kinematic: dirs}}

        n_per_group = {g: len(task_kinectomes[g]) for g in task_kinectomes}
        print(f"  Subjects with all directions: {n_per_group}")
        for group, dropped in dropped_at_filter.items():
            if dropped:
                print(f"  ⚠ {group}: {len(dropped)} subject(s) dropped BEFORE "
                      f"scoring (incomplete directions/task): {', '.join(dropped)}")

        # Loop over all (pattern_length, start_node) combinations
        all_results = {}
        total = (PATTERN_MAX_LENGTH - PATTERN_MIN_LENGTH + 1) * len(start_nodes)
        done  = 0
        dropped_patterns = []
        n_tied_combinations = 0

        for pattern_length in range(PATTERN_MIN_LENGTH, PATTERN_MAX_LENGTH + 1):
            for start_node in start_nodes:
                done += 1
                if done % 50 == 0:
                    print(f"  Progress: {done}/{total} combinations...")

                subject_patterns = get_pattern_for_subject(
                    task_kinectomes, effective_markers, full,
                    pattern_length, start_node, pattern_type=pattern_type,
                    matrix_type=PATTERN_MATRIX_TYPE, dropped=dropped_patterns,
                )

                group_patterns = get_avg_group_patterns(subject_patterns)

                if not group_patterns:
                    continue

                pattern_values_df = get_pattern_values_for_subjects(
                    task_kinectomes, group_patterns, full,
                    effective_markers, matrix_type=PATTERN_MATRIX_TYPE
                )

                if pattern_values_df.empty:
                    continue

                # Compare within each direction separately
                for direction in analysis_directions:
                    result = compare_groups_statistical(
                        pattern_values_df,
                        pattern_group=ref_group,
                        subject_group1=ref_group,
                        subject_group2=compare_group,
                        kinematics=kinematic,
                        direction=direction,
                        task=pattern_task,
                    )
                    if result is not None:
                        ref_pattern = group_patterns.get(ref_group, {}).get(direction, {})
                        result['pattern_type']       = pattern_type
                        result['pattern_type_label'] = pattern_type_label
                        result['pattern_edges_raw']  = ref_pattern.get('edges', [])
                        result['pattern_frequency']  = ref_pattern.get('frequency', 0)
                        result['pattern_n_subjects'] = ref_pattern.get('n_subjects', 0)
                        result['pattern_n_tied']     = ref_pattern.get('n_tied', 1)
                        if result['pattern_n_tied'] > 1:
                            n_tied_combinations += 1
                        all_results[(pattern_length, start_node, direction)] = result

        _report_dropped_patterns(dropped_patterns, total)
        if n_tied_combinations:
            print(f"  WARNING: in {n_tied_combinations} of {len(all_results)} tested "
                  f"(length, start node, direction) combinations, two or more patterns "
                  f"were equally common in the {ref_group} group. The reference pattern "
                  f"is then the tied pattern whose sorted edge list comes first "
                  f"(see column pattern_n_tied).")

        with open(pickle_path, 'wb') as fh:
            pickle.dump({'settings': settings, 'results': all_results}, fh)
        print(f"  Saved {len(all_results)} results to {pickle_path.name}")

    # ── Summary CSV (always regenerated) ─────────────────────────────────────
    if all_results:
        rows = []
        for key, r in all_results.items():
            pattern_length, start_node, direction = key
            effect = r.get('effect_size', float('nan'))
            effect_label = _effect_label(effect, r.get('test_type', ''))

            p_raw = r.get('p_value', np.nan)
            g1 = r.get('subject_group1', 'g1')
            g2 = r.get('subject_group2', 'g2')
            rows.append({
                'pattern_length':    pattern_length,
                'start_node':        start_node,
                'direction':         direction,
                'pattern_type':      r.get('pattern_type', ''),
                'pattern_type_label':r.get('pattern_type_label', ''),
                'task':              r.get('task', ''),
                'kinematics':        r.get('kinematics', ''),
                'pattern_group':     r.get('pattern_group', ''),
                'pattern_nodes':     r.get('pattern', ''),
                'pattern_frequency': r.get('pattern_frequency', ''),
                'pattern_n_subjects':r.get('pattern_n_subjects', ''),
                'pattern_n_tied':    r.get('pattern_n_tied', ''),
                'weakest_link_g1':   r.get('weakest_link_g1', ''),
                'weakest_link_g2':   r.get('weakest_link_g2', ''),
                'test_type':         r.get('test_type', ''),
                'statistic':         r.get('statistic', ''),
                'p_value_raw':       p_raw,
                'significant_raw':   p_raw < 0.05,
                'p_level_raw':       ('p<0.001' if p_raw < 0.001
                                      else 'p<0.01'  if p_raw < 0.01
                                      else 'p<0.05'  if p_raw < 0.05
                                      else 'n.s.'),
                'effect_size':       effect,
                'effect_label':      effect_label,
                'normal_dist':       r.get('normal', ''),
                'jaccard_overlap':   '',
                'jaccard_partner':   '',
                f'{g1}_mean':        r.get('g1_mean', ''),
                f'{g1}_std':         r.get('g1_std', ''),
                f'{g1}_n':           r.get('g1_n', ''),
                f'{g1}_n_total':     r.get('g1_n_total', ''),
                f'{g1}_n_dropped':   r.get('g1_n_dropped', ''),
                f'{g1}_n_outliers':  r.get('g1_n_outliers', ''),
                f'{g2}_mean':        r.get('g2_mean', ''),
                f'{g2}_std':         r.get('g2_std', ''),
                f'{g2}_n':           r.get('g2_n', ''),
                f'{g2}_n_total':     r.get('g2_n_total', ''),
                f'{g2}_n_dropped':   r.get('g2_n_dropped', ''),
                f'{g2}_n_outliers':  r.get('g2_n_outliers', ''),
            })

        summary_df = pd.DataFrame(rows)

        # Multiple-comparison correction within the same (pattern_length,
        # direction): family = all start nodes tested (after marker exclusion;
        # expanded per-direction labels for full kinectomes). Computed on the
        # exact p-values; rounding happens only when the CSV is written.
        summary_df = correct_within_families(summary_df, correction_methods, len(start_nodes))

        # Corrected columns right after the uncorrected ones
        method_cols = [f'{c}_{m}' for m in correction_methods
                       for c in ('p_value', 'significant', 'p_level')]
        base_cols = [c for c in summary_df.columns if c not in method_cols]
        insert_at = base_cols.index('p_level_raw') + 1
        summary_df = summary_df[base_cols[:insert_at] + method_cols + base_cols[insert_at:]]

        # Overlap between the reference patterns of different start nodes of
        # the same (pattern_length, direction): jaccard_overlap marks patterns
        # whose edge sets have a Jaccard similarity >= 0.8 with another start
        # node's pattern (listed in jaccard_partner). Descriptive only; the
        # reference pattern itself is found by exact edge-set equality.
        edge_lookup = {
            (pl, sn, d): _canonical_edges(r.get('pattern_edges_raw', []))
            for (pl, sn, d), r in all_results.items()
        }

        for i, row_i in summary_df.iterrows():
            pl, d, sn_i = row_i['pattern_length'], row_i['direction'], row_i['start_node']
            edges_i = edge_lookup.get((pl, sn_i, d), set())
            if not edges_i:
                continue
            partners = []
            for j, row_j in summary_df.iterrows():
                if (i == j or row_j['pattern_length'] != pl
                        or row_j['direction'] != d):
                    continue
                edges_j = edge_lookup.get((pl, row_j['start_node'], d), set())
                jac = jaccard_complete_communities(edges_i, edges_j)
                if jac >= 0.8:
                    partners.append(f"{row_j['start_node']}(J={jac:.2f})")
            summary_df.at[i, 'jaccard_overlap'] = bool(partners)
            summary_df.at[i, 'jaccard_partner'] = '; '.join(partners)

        # Whether each pattern's path traverses an arm marker (elbow/wrist/
        # hand); False for every pattern when the arms are excluded.
        _arm = {'elbow', 'wrist', 'hand'}
        def _involves_arm(pl, sn, d):
            nodes = {n for edge in edge_lookup.get((pl, sn, d), set()) for n in edge}
            return any(any(a in str(n) for a in _arm) for n in nodes)
        summary_df['involves_arm'] = summary_df.apply(
            lambda r: _involves_arm(r['pattern_length'], r['start_node'], r['direction']),
            axis=1)

        summary_df = summary_df.sort_values(
            ['direction', 'pattern_length', 'p_value_raw']
        )

        csv_path = save_dir / (
            pickle_path.stem.replace('patterns_', 'summary_') + '.csv'
        )
        csv_df = summary_df.copy()
        for col in ['p_value_raw'] + [f'p_value_{m}' for m in correction_methods]:
            csv_df[col] = csv_df[col].astype(float).round(4)
        csv_df.to_csv(csv_path, index=False)

        # Number of significant patterns per correction method
        comparison = correction_comparison_table(summary_df, correction_methods)
        comparison_path = save_dir / (
            pickle_path.stem.replace('patterns_', 'correction_comparison_') + '.csv'
        )
        comparison.to_csv(comparison_path, index=False)

        print(f"\n  Summary CSV : {csv_path.name}")
        print(f"  Total comparisons       : {len(summary_df)}")
        print(f"  Significant uncorrected : {int(summary_df['significant_raw'].sum())}")
        for method in correction_methods:
            print(f"  Significant {method:<12}: {int(summary_df[f'significant_{method}'].sum())}")
        print(f"  Per direction and length: {comparison_path.name}")

        main_method = correction_methods[0]
        main_sig = summary_df[f'significant_{main_method}'].astype(bool)
        if main_sig.any():
            print(f"  Top results ({main_method}):")
            for _, row in summary_df[main_sig].head(5).iterrows():
                print(f"    len={int(row['pattern_length'])}, "
                      f"start={row['start_node']}, dir={row['direction']}: "
                      f"p_{main_method}={row[f'p_value_{main_method}']:.4f}, "
                      f"effect={row['effect_size']:.3f} ({row['effect_label']}), "
                      f"pattern={row['pattern_nodes']}, "
                      f"freq={row['pattern_frequency']}/{row['pattern_n_subjects']} subjects")

        # ── Pattern-length agreement ─────────────────────────────────────────
        pattern_length_agreement(summary_df, save_dir, csv_path.stem,
                                 PATTERN_AGREEMENT_THRESHOLD)

    return all_results


def patterns_main(marker_list_affect, diagnosis, kinematics_list, task_names,
                  tracking_systems, run, pd_on, result_base_path,
                  full, correlation):
    """Run the pattern analysis (pipeline Step 3) for every task in
    ``TASK_NAMES`` and every ``PATTERN_TYPE``.

    ``PATTERN_TYPE`` can be a single type or a list of types. Each type is
    analysed separately (own results file, summary CSV and agreement table);
    the kinectomes are loaded only once (from ``KINECTOME_SAVE_PATH``). Each
    task uses its own age-matched groups
    (``groups.get_matched_groups_for_task``).

    Parameters
    ----------
    marker_list_affect : list[str]
        Marker names in affected-side order.
    diagnosis : list[str]
        Diagnosis column name(s) from the demographics file.
    kinematics_list : list[str]
        Kinematic signal, one entry (e.g. ``['acc']``).
    task_names : list[str]
        Tasks to analyse (``TASK_NAMES``).
    tracking_systems : list[str]
        Tracking system, one entry (e.g. ``['omc']``).
    run : list[str]
        Medication condition, one entry (e.g. ``['on']``).
    pd_on : list[str]
        PD subject IDs measured in ON state without run token in filename.
    result_base_path : str or Path
        Root results directory. Outputs go to ``result_base_path/patterns/``.
    full : bool
        Use full combined-direction kinectomes.
    correlation : str
        Correlation method (e.g. ``'pears'``).

    Returns
    -------
    dict
        ``{pattern_task: {pattern_type: {(pattern_length, start_node, direction): result}}}``.

    Raises
    ------
    ValueError
        If ``PATTERN_REFERENCE_GROUP`` is not one of the two group names.
    """
    from config import KINECTOME_SAVE_PATH, PATTERN_TYPE

    _reference_group_names(diagnosis)  # fail early on an invalid reference group
    pattern_types = _pattern_types(PATTERN_TYPE)
    pattern_tasks = list(task_names)

    # Matched groups per task, and a key of their kinectome files: both are
    # part of the key of the saved results
    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)
    all_ids = {s for ids in (*task_disease_ids.values(), *task_control_ids.values()) for s in ids}
    matched_groups = (task_disease_ids, task_control_ids,
                      kinectome_cache_key(KINECTOME_SAVE_PATH, all_ids))

    kinectome_cache = {}
    results = {}
    for pattern_task in pattern_tasks:
        if len(pattern_tasks) > 1:
            print(f"\n##### Pattern task: {pattern_task} #####")
        results[pattern_task] = {}
        for pattern_type in pattern_types:
            if len(pattern_types) > 1:
                print(f"\n=== Pattern type: {pattern_type} ({_PATTERN_TYPE_LABEL[pattern_type]}) ===")
            results[pattern_task][pattern_type] = _patterns_for_type(
                pattern_type, pattern_task, kinectome_cache, matched_groups,
                marker_list_affect, diagnosis, kinematics_list, task_names,
                tracking_systems, run, pd_on, result_base_path, full, correlation
            )
    return results


# =============================================================================
# Paired, within-subject pattern comparison (e.g. walkStroop vs walkPreferred)
# =============================================================================
# Within-subject analogue of the between-group pattern test. For each reference
# pattern (one per (pattern_length, start_node, direction) combination), each
# subject's Path_Sum is scored in BOTH tasks and differenced within-subject
# (task_a - task_b). The reference patterns are derived from
# PATTERN_REFERENCE_GROUP on a single TEMPLATE task, so the same pattern is
# evaluated in both conditions. Two tests:
#   * omnibus sign-flip permutation test (does pattern strength change at all?),
#     valid under dependence because it flips each subject's whole row of diffs;
#   * per-pattern paired t-tests, Cohen's dz and 95% CIs, corrected with the
#     first PATTERN_CORRECTION_METHODS method (family = all lengths,
#     directions and start nodes of one cohort).
# Requires the SAME subjects in both tasks (MATCH_SUBJECTS_ACROSS_TASKS) and
# the SAME marker set (EXCLUDE_LIKE_TASK).

def _signflip_omnibus(diff_flat, n_perms, rng):
    """Paired omnibus sign-flip permutation test.

    Statistic: sum over features (patterns) of the squared paired t-value.
    Under the null hypothesis (no task effect), each subject's differences
    are equally likely to be positive or negative, so the null distribution
    is built by multiplying each subject's whole row of differences by a
    random sign. The t-values (mean and SD) are recomputed for every
    sign-flipped dataset.

    Parameters
    ----------
    diff_flat : np.ndarray
        ``(n_subjects, n_features)`` within-subject differences.
    n_perms : int
        Number of sign-flip permutations.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    p_value : float
        ``(#{stat_perm >= stat_obs} + 1) / (n_perms + 1)``.
    stat_obs : float
        Observed statistic.
    """
    S = diff_flat.shape[0]
    sd_e = diff_flat.std(0, ddof=1)
    good = sd_e > 0
    Dg = diff_flat[:, good]
    if Dg.shape[1] == 0:
        return 1.0, 0.0

    # The sum of squares per feature does not change under sign flips, so the
    # SD of a sign-flipped dataset follows from its mean alone.
    sum_sq = np.sum(Dg ** 2, axis=0)

    def _stat(mean):
        """Sum of squared paired t-values for the given feature means."""
        var = (sum_sq - S * mean ** 2) / (S - 1)
        t2 = np.divide(S * mean ** 2, var, out=np.full_like(mean, np.inf), where=var > 0)
        return np.sum(t2, axis=-1)

    stat_obs = float(_stat(Dg.mean(0)))
    count, done, batch = 0, 0, 1000
    while done < n_perms:
        b = min(batch, n_perms - done)
        signs = rng.choice([-1.0, 1.0], size=(b, S))
        perm_mean = (signs @ Dg) / S                # (b, n_features)
        count += int(np.sum(_stat(perm_mean) >= stat_obs))
        done += b
    return (1 + count) / (n_perms + 1), stat_obs


def _filter_task_structure(all_kinectomes, keep_tasks, analysis_directions, kinematic, rosters):
    """Keep only subjects that are in the matched roster of EVERY task in
    ``keep_tasks`` (``rosters[group][task]``) and have that task with all
    ``analysis_directions`` for ``kinematic``; structure restricted to those
    tasks."""
    out = {}
    for group in all_kinectomes:
        out[group] = {}
        for sub_id, sub_data in all_kinectomes[group].items():
            ok, sub_out = True, {}
            for t in keep_tasks:
                dirs = sub_data.get(t, {}).get(kinematic)
                if (sub_id not in rosters.get(group, {}).get(t, ()) or not dirs
                        or any(dirs.get(d) is None for d in analysis_directions)):
                    ok = False
                    break
                sub_out[t] = {kinematic: dirs}
            if ok:
                out[group][sub_id] = sub_out
    return out


def _plot_pattern_diff_bars(feat_rows, title, path, correction_method, top_n=25):
    """Horizontal bar chart of the top-N patterns by |dz| with 95% CIs.

    feat_rows: list of dicts with keys mean_diff, ci_lo, ci_hi, cohens_dz,
    significant (after ``correction_method``), length, start_node, pattern.
    """
    import matplotlib.pyplot as plt
    rows = sorted(feat_rows, key=lambda r: abs(r['cohens_dz']), reverse=True)[:top_n]
    if not rows:
        return
    rows = rows[::-1]  # largest at top
    y = np.arange(len(rows))
    means = [r['mean_diff'] for r in rows]
    lo = [r['mean_diff'] - r['ci_lo'] for r in rows]
    hi = [r['ci_hi'] - r['mean_diff'] for r in rows]
    colors = ['#c1121f' if r['significant'] else '#8d99ae' for r in rows]
    fig, ax = plt.subplots(figsize=(8, max(4, len(rows) * 0.32)))
    ax.barh(y, means, xerr=[lo, hi], color=colors, ecolor='#333333',
            capsize=2, height=0.7)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"len{r['length']} {r['start_node']}: {r.get('pattern', '')}"[:70]
         for r in rows],
        fontsize=5)
    ax.set_xlabel('mean within-subject Δ Path_Sum (task_a − task_b)')
    ax.set_title(title, fontsize=9)
    ax.text(0.99, 0.01, f'red = significant ({correction_method})', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=6, color='#c1121f')
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def compare_patterns_between_tasks(marker_list_affect, diagnosis, kinematics_list,
                                   task_names, tracking_systems, run, pd_on,
                                   result_base_path, full, correlation,
                                   task_a, task_b, template_task, n_permutations,
                                   random_seed):
    """Paired within-subject comparison of pattern strength: task_a vs task_b.

    Runs once per type in ``PATTERN_TYPE`` (a single type or a list).

    Contrast is (task_a - task_b) in Path_Sum, paired within each subject, for
    reference patterns derived from PATTERN_REFERENCE_GROUP on ``template_task``
    (default task_b, i.e. patterns of the baseline condition), separately per
    direction. Participants are those in the matched rosters of both tasks
    (``groups.get_matched_groups_for_task``; identical rosters with
    ``MATCH_SUBJECTS_ACROSS_TASKS = True``). For each cohort (each group and a
    pooled cohort) it runs a sign-flip omnibus test
    (:func:`_signflip_omnibus`) and per-pattern paired t-tests, corrected with
    the first ``PATTERN_CORRECTION_METHODS`` method (family = all lengths,
    directions and start nodes of the cohort), saving CSVs and a top-|dz| bar
    plot under ``result_base_path/pattern_task_comparison/``.

    Parameters
    ----------
    marker_list_affect, diagnosis, kinematics_list, task_names,
    tracking_systems, run, pd_on, full, correlation :
        See :func:`patterns_main`.
    result_base_path : str or Path
        Root results directory.
    task_a, task_b : str
        Tasks to contrast (both in ``task_names``, same marker set).
    template_task : str or None
        Task whose reference patterns are used (``task_a`` or ``task_b``;
        None = ``task_b``) — ``PATTERN_TASK_TEMPLATE``.
    n_permutations : int
        Number of sign-flip permutations for the omnibus test
        (``TASK_COMPARE_N_PERMUTATIONS``).
    random_seed : int
        Seed of the permutation generator (``TASK_COMPARE_SEED``).

    Raises
    ------
    ValueError
        If ``PATTERN_REFERENCE_GROUP`` is not one of the two group names, a
        task is not in ``task_names``, ``template_task`` is neither task, or
        the two tasks use different marker sets.
    """
    from config import (
        PATTERN_CORRECTION_METHODS, PATTERN_TYPE, PATTERN_MATRIX_TYPE,
        PATTERN_MIN_LENGTH, PATTERN_MAX_LENGTH, EXCLUDE_MARKERS_BY_TASK,
        OUTLIER_IQR_K, REMOVE_OUTLIERS,
    )

    ref_group, _ = _reference_group_names(diagnosis)
    pattern_types = _pattern_types(PATTERN_TYPE)
    if not PATTERN_CORRECTION_METHODS or PATTERN_CORRECTION_METHODS[0] not in _CORRECTION_METHODS:
        raise ValueError(
            f"config.PATTERN_CORRECTION_METHODS = {PATTERN_CORRECTION_METHODS}: the first "
            f"method must be one of {list(_CORRECTION_METHODS)}.")
    correction_method = PATTERN_CORRECTION_METHODS[0]

    if template_task is None:
        template_task = task_b
    for t in (task_a, task_b):
        if t not in task_names:
            raise ValueError(
                f"compare_patterns_between_tasks: '{t}' is not in TASK_NAMES {task_names}.")
    if template_task not in (task_a, task_b):
        raise ValueError(
            f"template_task='{template_task}' must be either task_a ('{task_a}') "
            f"or task_b ('{task_b}').")

    # Marker-set guard: both tasks must use identical markers for a paired diff.
    exa = EXCLUDE_MARKERS_BY_TASK.get(task_a, [])
    exb = EXCLUDE_MARKERS_BY_TASK.get(task_b, [])
    if sorted(exa) != sorted(exb):
        raise ValueError(
            f"Marker exclusion differs between tasks: '{task_a}' excludes {sorted(exa)}, "
            f"'{task_b}' excludes {sorted(exb)}. A paired difference needs identical "
            f"markers — set EXCLUDE_LIKE_TASK in config so both tasks use the same set.")
    effective_markers = [m for m in marker_list_affect if m not in exa]

    analysis_directions = ['full'] if full else ['AP', 'ML', 'V']
    if full:
        start_nodes = [f"{m}_{d}" for m in effective_markers for d in ['AP', 'ML', 'V']]
    else:
        start_nodes = list(effective_markers)

    out_dir = Path(result_base_path) / 'pattern_task_comparison'
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print(f"PAIRED PATTERN COMPARISON: {task_a} - {task_b}  "
          f"(types={', '.join(pattern_types)}, matrix={PATTERN_MATRIX_TYPE}, template={template_task})")
    print("=" * 68)

    # Load kinectomes once; keep the matched participants of both tasks
    kin = kinematics_list[0]
    all_kinectomes, _, task_disease_ids, task_control_ids = calc_std_avg_matrices(
        diagnosis, kinematics_list, task_names, tracking_systems, run,
        pd_on, full, correlation, marker_list=marker_list_affect)
    rosters = {clinical_group_name(diagnosis): {t: set(ids) for t, ids in task_disease_ids.items()},
               CONTROL_GROUP: {t: set(ids) for t, ids in task_control_ids.items()}}

    both = _filter_task_structure(all_kinectomes, [task_a, task_b], analysis_directions,
                                  kin, rosters)
    template = _filter_task_structure(all_kinectomes, [template_task], analysis_directions,
                                      kin, rosters)
    # Keep the template roster identical to the paired set.
    for g in list(template.keys()):
        template[g] = {s: v for s, v in template[g].items() if s in both.get(g, {})}

    n_both = {g: len(both[g]) for g in both}
    print(f"  Paired subjects (both tasks, all directions): {n_both}")
    if sum(n_both.values()) == 0:
        print("  No subjects have both tasks — nothing to compare.")
        print("=" * 68 + "\n")
        return None

    for pattern_type in pattern_types:
        tag = f"{task_a}-vs-{task_b}_{pattern_type}_{PATTERN_MATRIX_TYPE}_{correlation}"
        print(f"\n  --- Pattern type: {pattern_type} ({_PATTERN_TYPE_LABEL[pattern_type]}) ---")

        # For each (length, start_node): derive ref pattern on template, score both tasks.
        diff_records = []   # direction, length, start, pattern_name, group, subject, diff
        total = (PATTERN_MAX_LENGTH - PATTERN_MIN_LENGTH + 1) * len(start_nodes)
        done = 0
        dropped_patterns = []
        n_tied, n_ref = 0, 0
        n_nan_pairs = 0
        for length in range(PATTERN_MIN_LENGTH, PATTERN_MAX_LENGTH + 1):
            for start in start_nodes:
                done += 1
                if done % 50 == 0:
                    print(f"  Progress: {done}/{total} combinations...")

                subj_patterns = get_pattern_for_subject(
                    template, effective_markers, full, length, start,
                    pattern_type=pattern_type, matrix_type=PATTERN_MATRIX_TYPE,
                    dropped=dropped_patterns)
                gp = get_avg_group_patterns(subj_patterns)
                ref = gp.get(ref_group)
                if not ref:
                    continue
                n_ref += len(ref)
                n_tied += sum(p['n_tied'] > 1 for p in ref.values())

                pv = get_pattern_values_for_subjects(
                    both, {ref_group: ref}, full,
                    effective_markers, matrix_type=PATTERN_MATRIX_TYPE)
                if pv.empty:
                    continue

                for direction in analysis_directions:
                    sub = pv[(pv['Direction'] == direction) & (pv['Kinematics'] == kin)]
                    a = sub[sub['Task'] == task_a].set_index('Subject')
                    b = sub[sub['Task'] == task_b].set_index('Subject')
                    common = a.index.intersection(b.index)
                    for s in common:
                        pa, pb = a.loc[s, 'Path_Sum'], b.loc[s, 'Path_Sum']
                        if pd.isna(pa) or pd.isna(pb):
                            n_nan_pairs += 1
                            continue
                        diff_records.append({
                            'direction': direction, 'length': length, 'start': start,
                            'pattern': a.loc[s, 'Pattern'],
                            'group': a.loc[s, 'Subject_Group'],
                            'subject': s, 'diff': float(pa - pb),
                        })

        _report_dropped_patterns(dropped_patterns, total)
        if n_tied:
            print(f"  WARNING: {n_tied} of {n_ref} reference patterns were tied with other "
                  f"equally common patterns in the {ref_group} group; the tied pattern whose "
                  f"sorted edge list comes first was used.")
        if n_nan_pairs:
            print(f"  WARNING: {n_nan_pairs} (participant, pattern) pair(s) left out: the pattern "
                  f"could not be scored in one of the tasks (missing edge, NaN Path_Sum).")

        if not diff_records:
            print("  No paired Path_Sum values could be formed (patterns missing in one "
                  "task for all subjects).")
            continue

        diff_df = pd.DataFrame(diff_records)
        diff_df['feature'] = (diff_df['direction'] + '|len' + diff_df['length'].astype(str)
                              + '|' + diff_df['start'])
        feat_name = diff_df.drop_duplicates('feature').set_index('feature')['pattern'].to_dict()
        feat_meta = (diff_df.drop_duplicates('feature')
                     .set_index('feature')[['direction', 'length', 'start']].to_dict('index'))

        groups_present = sorted(diff_df['group'].unique())
        subject_group = diff_df.drop_duplicates('subject').set_index('subject')['group'].to_dict()
        cohorts = {g: diff_df[diff_df['group'] == g] for g in groups_present}
        cohorts['Pooled'] = diff_df
        rng = np.random.default_rng(random_seed)

        omnibus_rows = []
        for cohort, cdf in cohorts.items():
            pivot = cdf.pivot_table(index='subject', columns='feature',
                                    values='diff', aggfunc='mean')

            # ── Per-pattern paired tests (each pattern uses its available pairs) ──
            feat_rows = []
            pvals, pidx = [], []
            for feat in pivot.columns:
                col = pivot[feat].dropna()
                n_outliers = 0
                if REMOVE_OUTLIERS:
                    # Outliers of the within-subject differences, within each group
                    kept = []
                    for grp in sorted({subject_group[sub] for sub in col.index}):
                        v = col[[subject_group[sub] == grp for sub in col.index]]
                        keep = iqr_keep_mask(v.values, OUTLIER_IQR_K)
                        n_outliers += int((~keep).sum())
                        kept.append(v[keep])
                    col = pd.concat(kept) if kept else col
                vals = col.values
                if len(vals) < 3:
                    continue
                m = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1))
                dz = m / sd if sd > 0 else 0.0
                t_stat, p = stats.ttest_1samp(vals, 0.0)
                se = sd / np.sqrt(len(vals)) if sd > 0 else 0.0
                tcrit = stats.t.ppf(0.975, len(vals) - 1)
                row = {
                    'cohort': cohort, 'feature': feat, 'pattern': feat_name.get(feat, ''),
                    'direction': feat_meta[feat]['direction'], 'length': feat_meta[feat]['length'],
                    'start_node': feat_meta[feat]['start'], 'n_pairs': len(vals),
                    'n_outliers': n_outliers,
                    'mean_diff': m, 'ci_lo': m - tcrit * se, 'ci_hi': m + tcrit * se,
                    'cohens_dz': dz, 't': float(t_stat), 'p': float(p),
                }
                feat_rows.append(row)
                pvals.append(p); pidx.append(len(feat_rows) - 1)

            # Correction: family = all tested patterns of this cohort (all
            # lengths, directions and start nodes)
            if pvals:
                reject, p_adj, _, _ = multipletests(pvals, alpha=0.05, method=correction_method)
                for k, idx in enumerate(pidx):
                    feat_rows[idx]['correction_method'] = correction_method
                    feat_rows[idx]['p_corrected'] = float(p_adj[k])
                    feat_rows[idx]['significant'] = bool(reject[k])
            n_sig = sum(r.get('significant', False) for r in feat_rows)

            # ── Omnibus sign-flip on the complete subject × pattern block ────────
            # (all participants: a multivariate test, no outlier removal)
            complete_cols = [c for c in pivot.columns if pivot[c].notna().all()]
            block = pivot[complete_cols].dropna(how='any') if complete_cols else pivot.iloc[:0, :0]
            if block.shape[0] >= 3 and block.shape[1] >= 1:
                p_omni, stat_obs = _signflip_omnibus(block.values, n_permutations, rng)
                omni_desc = (f"omnibus p={p_omni:.4f} on {block.shape[0]} subj × "
                             f"{block.shape[1]} complete patterns")
            else:
                p_omni, stat_obs = float('nan'), float('nan')
                omni_desc = (f"omnibus skipped (complete block "
                             f"{block.shape[0]}×{block.shape[1]}, need >=3 subj & >=1 pattern)")

            mean_abs_dz = float(np.mean([abs(r['cohens_dz']) for r in feat_rows])) if feat_rows else float('nan')
            max_abs_dz = float(np.max([abs(r['cohens_dz']) for r in feat_rows])) if feat_rows else float('nan')
            print(f"  [{cohort:>10}] {omni_desc} | tested patterns={len(feat_rows)} | "
                  f"significant ({correction_method})={n_sig} | "
                  f"mean|dz|={mean_abs_dz:.3f} max|dz|={max_abs_dz:.3f}")

            omnibus_rows.append({
                'cohort': cohort, 'omnibus_stat': stat_obs, 'omnibus_p': p_omni,
                'n_subjects_omnibus': int(block.shape[0]),
                'n_patterns_omnibus': int(block.shape[1]),
                'n_patterns_tested': len(feat_rows),
                'correction_method': correction_method, 'n_significant': int(n_sig),
                'mean_abs_dz': mean_abs_dz, 'max_abs_dz': max_abs_dz,
            })

            if feat_rows:
                pd.DataFrame(feat_rows).sort_values('p_corrected').to_csv(
                    out_dir / f"patterncmp_features_{cohort}_{tag}.csv", index=False)
                _plot_pattern_diff_bars(
                    feat_rows,
                    f"{cohort}: {task_a} − {task_b} pattern strength (top |dz|)",
                    out_dir / f"patterncmp_top_{cohort}_{tag}.png",
                    correction_method)

        if omnibus_rows:
            pd.DataFrame(omnibus_rows).to_csv(
                out_dir / f"patterncmp_omnibus_{tag}.csv", index=False)
            print(f"\nSaved paired pattern-comparison results to: {out_dir}")

    print("=" * 68 + "\n")