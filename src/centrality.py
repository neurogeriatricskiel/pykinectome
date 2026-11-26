"""
centrality.py — Weighted degree centrality of body segments.
=============================================================

Pipeline Step 5. Every gait-cycle kinectome is represented as a complete
weighted graph (body segments = nodes, edge weight = correlation +
``GRAPH_WEIGHT_OFFSET``, see ``graphs.build_graph``). For each segment, the
weighted degree centrality (sum of its edge weights) is computed per gait
cycle and averaged across the participant's gait cycles. Gait cycles whose
kinectome contains NaN (after marker exclusion) are skipped and counted.

With ``CENTRALITY_WITHIN_COMMUNITY = True`` only edges to segments of the same
literature community (``CONSENSUS_COMMUNITIES``) are counted.

Statistics, separately within each community (outliers removed within each
group, ``REMOVE_OUTLIERS``):

- tasks in ``CENTRALITY_CONDITION_TASKS`` (e.g. walking speeds) form a
  repeated-measures factor: between-group tests per condition, and
  within-group tests across conditions (repeated-measures ANOVA or Friedman,
  Wilcoxon post-hoc tests); see
  ``statistics.analyze_centrality_statistics_by_community``;
- every other task is compared between groups only (Mann-Whitney U), see
  ``plotting.plot_community_nodal_strength_single_task``.

Outputs (``RESULT_BASE_PATH/``): ``centrality/`` (saved centrality values,
``csv/all_segments_centrality.csv``, ``csv/centrality_statistics.csv``) and
``community_plots/``.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils.data_loader import (exclude_markers_from_kinectome, kinectome_cache_key,
                                        load_kinectomes)
from src.data_utils.groups import (CONTROL_GROUP, clinical_group_name,
                                   get_matched_groups_for_task, run_for_subject)
from src.data_utils.plotting import (plot_community_nodal_strength,
                                     plot_community_nodal_strength_single_task)
from src.data_utils.statistics import analyze_centrality_statistics_by_community
from src.graph_utils.graphs import all_graphs_for_subject

def _base_of(node):
    """Base marker name of a graph node ('head_AP' -> 'head'; 'head' -> 'head')."""
    for ax in ('_AP', '_ML', '_V'):
        if node.endswith(ax):
            return node[:-len(ax)]
    return node


def _infer_directions_from_centrality(group_centrality_data):
    """Return the direction keys present in centrality data: ['full'] for full
    kinectomes, ['AP','ML','V'] for directional ones. Falls back to directional."""
    for group in group_centrality_data.values():
        for sub_data in group.values():
            for task_data in sub_data.values():
                if task_data:
                    return list(task_data.keys())
    return ['AP', 'ML', 'V']


def weighted_degree_centrality(G):
    """Weighted degree centrality (node strength): sum of the weights of all edges of each node.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph (from ``graphs.build_graph``).

    Returns
    -------
    dict
        ``{node: centrality}``.
    """
    return {node: sum(weight for _, _, weight in G.edges(node, data='weight')) for node in G.nodes()}


def community_weighted_degree_centrality(G, consensus_communities):
    """Weighted degree centrality counting only edges within the node's community.

    Community membership is decided by the base marker name, so for full
    kinectomes (nodes 'head_AP', 'head_ML', ...) every direction of a segment
    belongs to that segment's community.

    Parameters
    ----------
    G : nx.Graph
        Weighted graph.
    consensus_communities : list[set[str]]
        Communities of base marker names (``CONSENSUS_COMMUNITIES``).

    Returns
    -------
    dict
        ``{node: centrality}``; 0 for nodes outside every community.
    """
    # Base marker name -> community index
    base_to_community = {}
    for i, community in enumerate(consensus_communities):
        for marker in community:
            base_to_community[marker] = i

    centrality = {}

    for node in G.nodes():
        node_community = base_to_community.get(_base_of(node))
        if node_community is None:
            # Node outside every community
            centrality[node] = 0
            continue

        community_weight_sum = 0

        # Sum weights only for edges to nodes in the same community
        for _, neighbor, weight in G.edges(node, data='weight'):
            if base_to_community.get(_base_of(neighbor)) == node_community:
                community_weight_sum += weight

        centrality[node] = community_weight_sum

    return centrality


def export_centrality_to_csv(group_centrality_data, condition_tasks, save_path):
    """Save the centrality of every participant as one wide CSV.

    One row per participant; one column per segment, task and direction,
    named ``{segment}_{task label}_{direction}``. Tasks in ``condition_tasks``
    use their configured label (e.g. 'walkPreferred' -> 'pref'); every other
    task uses its name without a leading 'walk' (e.g. 'walkStroop' ->
    'Stroop').

    Parameters
    ----------
    group_centrality_data : dict
        ``{group: {sub_id: {task: {direction: {segment: value}}}}}``.
    condition_tasks : dict[str, str]
        ``CENTRALITY_CONDITION_TASKS``.
    save_path : Path
        Output folder.

    Returns
    -------
    save_path : Path
    df : pd.DataFrame
    """
    save_path.mkdir(parents=True, exist_ok=True)

    # All body segments and tasks present
    all_segments = set()
    all_tasks = set()
    for group in group_centrality_data:
        for sub_id in group_centrality_data[group]:
            for task_name in group_centrality_data[group][sub_id]:
                all_tasks.add(task_name)
                for direction in group_centrality_data[group][sub_id][task_name]:
                    all_segments.update(group_centrality_data[group][sub_id][task_name][direction].keys())

    # Task -> column label
    task_mapping = {}
    for task_name in sorted(all_tasks):
        if task_name in condition_tasks:
            task_mapping[task_name] = condition_tasks[task_name]
        else:
            # Strip a leading 'walk' ('walkStroop' -> 'Stroop'); other names are kept
            stripped = task_name[len('walk'):] if task_name.startswith('walk') else ''
            task_mapping[task_name] = stripped or task_name

    # Column order: condition tasks in config order, then the others
    ordered_prefixes = [condition_tasks[t] for t in condition_tasks if t in task_mapping]
    ordered_prefixes += [p for t, p in sorted(task_mapping.items()) if p not in ordered_prefixes]

    all_segments = sorted(all_segments)

    # Direction keys from the data: ['full'] or ['AP','ML','V'].
    directions = _infer_directions_from_centrality(group_centrality_data)

    rows = []
    for group in group_centrality_data:
        for sub_id in group_centrality_data[group]:
            row = {'group': group, 'subject_id': sub_id}

            for segment in all_segments:
                for task_name, task_prefix in task_mapping.items():
                    for direction in directions:
                        col_name = f"{segment}_{task_prefix}_{direction}"

                        if (task_name in group_centrality_data[group][sub_id] and
                            direction in group_centrality_data[group][sub_id][task_name] and
                            segment in group_centrality_data[group][sub_id][task_name][direction]):
                            row[col_name] = group_centrality_data[group][sub_id][task_name][direction][segment]
                        else:
                            row[col_name] = np.nan

            rows.append(row)

    df = pd.DataFrame(rows)

    column_order = ['group', 'subject_id']
    for segment in all_segments:
        for task_prefix in ordered_prefixes:
            for direction in directions:
                column_order.append(f"{segment}_{task_prefix}_{direction}")

    df = df[column_order]

    csv_filename = "all_segments_centrality.csv"
    df.to_csv(save_path / csv_filename, index=False)
    print(f"Saved {csv_filename}")
    print(f"CSV file saved to: {save_path}")
    return save_path, df


def statistics_to_csv(results, correction_methods, save_file):
    """Save the results of ``analyze_centrality_statistics_by_community`` as a long CSV.

    One row per test: between-group tests (per community, segment, condition
    and direction) and within-group tests across conditions.
    """
    rows = []
    for community_idx, segments in results.get('between_groups_by_community', {}).items():
        for segment, conditions in segments.items():
            for condition, dirs in conditions.items():
                for direction, test in dirs.items():
                    row = {'comparison': 'between groups', 'community': community_idx + 1,
                           'segment': segment, 'condition': condition, 'direction': direction,
                           'group': ' vs '.join(map(str, test['groups'])),
                           'test': test['test_name'], 'statistic': test['test_statistic'],
                           'p_value': test['p_value']}
                    for g, n, m, sd in zip(test['groups'], test['n_per_group'], test['means'], test['stds']):
                        row[f'{g}_n'], row[f'{g}_mean'], row[f'{g}_std'] = n, m, sd
                    for method in correction_methods:
                        row[f'p_corrected_{method}'] = test.get(f'p_corrected_{method}')
                        row[f'significant_{method}'] = test.get(f'significant_{method}')
                    rows.append(row)
    for community_idx, groups in results.get('within_groups_by_community', {}).items():
        for group, segments in groups.items():
            for segment, dirs in segments.items():
                for direction, test in dirs.items():
                    row = {'comparison': 'within group (across conditions)', 'community': community_idx + 1,
                           'segment': segment, 'condition': ', '.join(test['speeds_tested']),
                           'direction': direction, 'group': group,
                           'test': test['test_name'], 'statistic': test['test_statistic'],
                           'p_value': test['p_value'], 'n_subjects': test['n_subjects']}
                    for condition, m in test['means'].items():
                        row[f'{condition}_mean'] = m
                    for method in correction_methods:
                        row[f'p_corrected_{method}'] = test.get(f'p_corrected_{method}')
                        row[f'significant_{method}'] = test.get(f'significant_{method}')
                    rows.append(row)
    if rows:
        save_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(save_file, index=False)
        print(f"Saved {save_file.name}")


def centrality_main(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, marker_list, result_base_path, full,
                    correlation_method, consensus_communities):
    """Run the centrality analysis (pipeline Step 5).

    Kinectomes are read from ``KINECTOME_SAVE_PATH``; each task uses its own
    age-matched groups (``groups.get_matched_groups_for_task``). Gait cycles
    whose kinectome contains NaN after marker exclusion are skipped (a NaN
    correlation would otherwise be a missing edge and lower the centrality);
    the number of skipped cycles is printed per participant.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list, tracking_systems, runs : list[str]
        Kinematic signal, tracking system and medication condition; one entry
        each (``KINEMATICS``, ``TRACKING_SYSTEMS``, ``RUN``).
    task_names : list[str]
        Tasks to analyse (``TASK_NAMES``).
    pd_on : list[str]
        Clinical participants measured ON without a run token in the file name.
    marker_list : list[str]
        Marker names of the kinectome rows/columns, in more-/less-affected
        order (``MARKER_LIST_AFFECT``).
    result_base_path : str or Path
        Results folder.
    full : bool
        Full or directional kinectomes.
    correlation_method : str
        Correlation method of the kinectomes.
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``).

    Centrality settings are read from ``config.py`` (``CENTRALITY_*``,
    ``REMOVE_OUTLIERS``, ``OUTLIER_IQR_K``).
    The centrality values are saved under ``result_base_path/centrality/``
    together with the settings, group rosters and a key of the kinectome
    files they were computed with, and recomputed whenever one of these
    changes.
    """
    from config import (CENTRALITY_CONDITION_TASKS, CENTRALITY_CORRECTION_METHODS,
                        CENTRALITY_PLOT_YLIM, CENTRALITY_WITHIN_COMMUNITY,
                        EXCLUDE_MARKERS_BY_TASK, GRAPH_WEIGHT_OFFSET, KINECTOME_SAVE_PATH,
                        MATCH_SUBJECTS_ACROSS_TASKS, OUTLIER_IQR_K, REMOVE_OUTLIERS)

    community_centrality = CENTRALITY_WITHIN_COMMUNITY
    kinematics = kinematics_list[0]
    tracksys = tracking_systems[0]
    run = runs[0]

    correction_methods = list(CENTRALITY_CORRECTION_METHODS)
    if not correction_methods:
        raise ValueError("config.CENTRALITY_CORRECTION_METHODS must list at least one method.")
    condition_labels = list(CENTRALITY_CONDITION_TASKS.values())
    if any('_' in label for label in condition_labels):
        raise ValueError("The labels in config.CENTRALITY_CONDITION_TASKS must not contain '_' "
                         "(they are part of the column names '{segment}_{label}_{direction}').")

    centrality_type = 'community' if community_centrality else 'regular'
    centrality_pickle_path = Path(result_base_path, 'centrality', f'centrality_data_{correlation_method}_{centrality_type}.pkl')
    centrality_pickle_path.parent.mkdir(parents=True, exist_ok=True)

    # Age-matched groups per task (the same procedure as every other analysis)
    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)

    # All participants across tasks (data structure only); per-task group
    # membership is enforced in the loop below
    all_disease_ids = sorted(set(s for ids in task_disease_ids.values() for s in ids))
    all_control_ids = sorted(set(s for ids in task_control_ids.values() for s in ids))

    # Settings that change the centrality values but are not in the file name
    settings = {
        'format': 4,
        'graph_weight_offset': GRAPH_WEIGHT_OFFSET,
        'task_names': list(task_names),
        'kinematics': list(kinematics_list),
        'tracking_systems': list(tracking_systems),
        'run': list(runs),
        'pd_on': list(pd_on),
        'full': full,
        'match_subjects_across_tasks': MATCH_SUBJECTS_ACROSS_TASKS,
        'disease_ids': {t: list(task_disease_ids.get(t, [])) for t in task_names},
        'control_ids': {t: list(task_control_ids.get(t, [])) for t in task_names},
        'kinectome_files': kinectome_cache_key(KINECTOME_SAVE_PATH, all_disease_ids + all_control_ids),
        'marker_list': list(marker_list),
        'excluded_markers': {t: list(EXCLUDE_MARKERS_BY_TASK.get(t, [])) for t in task_names},
        'consensus_communities': [sorted(c) for c in consensus_communities],
    }

    group_name = clinical_group_name(diagnosis)

    group_centrality_data = None
    if centrality_pickle_path.exists():
        with open(centrality_pickle_path, 'rb') as centrality_file:
            saved = pickle.load(centrality_file)
        saved_settings = saved.get('settings') if isinstance(saved, dict) else None
        if saved_settings == settings:
            group_centrality_data = saved['centrality']
        else:
            if saved_settings is None:
                reason = "saved in an older format"
            else:
                changed = sorted(k for k in set(settings) | set(saved_settings)
                                 if settings.get(k) != saved_settings.get(k))
                reason = f"settings changed: {', '.join(changed)}"
            print(f"Saved centrality values in {centrality_pickle_path.name} are out of date ({reason}) — recomputing.")

    if group_centrality_data is None:
        group_centrality_data = {group_name: {}, CONTROL_GROUP: {}}
        for sub_id in all_disease_ids:
            group_centrality_data[group_name][sub_id] = {}
        for sub_id in all_control_ids:
            group_centrality_data[CONTROL_GROUP][sub_id] = {}

        skipped_cycles = []   # (group, sub_id, task, n_skipped, n_cycles)

        for sub_id in all_disease_ids + all_control_ids:
            group = group_name if sub_id in all_disease_ids else CONTROL_GROUP
            sub_run = run_for_subject(sub_id, run, all_disease_ids, pd_on)

            for task_name in task_names:
                # Skip participants not in this task's matched group
                task_roster = (task_disease_ids if group == group_name else task_control_ids).get(task_name, [])
                if sub_id not in task_roster:
                    continue

                group_centrality_data[group][sub_id][task_name] = {}

                kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task_name, tracksys,
                                             sub_run, kinematics, full, correlation_method)
                if not kinectomes:
                    continue

                # Strip excluded markers (e.g. upper limb for dual tasks). The
                # helper takes the base marker names for full and directional
                # kinectomes; always pass the original marker_list.
                exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                current_markers = [m for m in marker_list if m not in exclude]
                if exclude:
                    kinectomes = [exclude_markers_from_kinectome(k, marker_list, exclude)[0]
                                  for k in kinectomes]

                # Skip gait cycles with NaN correlations (a NaN gives no edge
                # in build_graph, which would lower the centrality)
                n_cycles = len(kinectomes)
                kinectomes = [k for k in kinectomes if not np.isnan(k).any()]
                if len(kinectomes) < n_cycles:
                    skipped_cycles.append((group, sub_id, task_name, n_cycles - len(kinectomes), n_cycles))
                if not kinectomes:
                    continue

                # Graphs with the marker list that matches the (reduced) kinectome
                graphs = all_graphs_for_subject(kinectomes, current_markers)

                # ['full'] for full kinectomes, ['AP','ML','V'] otherwise
                for direction, direction_graphs in graphs.items():
                    if not direction_graphs:
                        continue
                    if community_centrality:
                        total_weights = [community_weighted_degree_centrality(g, consensus_communities)
                                         for g in direction_graphs]
                    else:
                        total_weights = [weighted_degree_centrality(g) for g in direction_graphs]
                    # Mean centrality across gait cycles
                    group_centrality_data[group][sub_id][task_name][direction] = {
                        node: np.mean([w[node] for w in total_weights]) for node in total_weights[0]}

        if skipped_cycles:
            print(f"[centrality] Gait cycles skipped because their kinectome contains NaN "
                  f"({len(skipped_cycles)} participant/task combination(s)):")
            for group, sub_id, task_name, n_skip, n_all in skipped_cycles:
                note = " — participant left out of this task" if n_skip == n_all else ""
                print(f"    {group} {sub_id} {task_name}: {n_skip} of {n_all} cycles{note}")

        # Number of finite centrality values stored
        _n_values = 0
        for grp in group_centrality_data:
            for sid in group_centrality_data[grp]:
                for tsk in group_centrality_data[grp][sid]:
                    for d in group_centrality_data[grp][sid][tsk]:
                        for node, v in group_centrality_data[grp][sid][tsk][d].items():
                            if v is not None and np.isfinite(v):
                                _n_values += 1
        print(f"[centrality] stored {_n_values} finite centrality values "
              f"across {len(group_centrality_data.get(group_name, {}))} {group_name} "
              f"+ {len(group_centrality_data.get(CONTROL_GROUP, {}))} {CONTROL_GROUP} subjects")
        if _n_values == 0:
            print("[centrality] WARNING: no centrality values were computed — "
                  "check that load_kinectomes finds files and all_graphs_for_subject "
                  "returns non-empty graphs for these subjects/tasks.")
            return None

        # Drop participants/tasks without usable data, so the CSV and the
        # statistics only see real observations
        for grp in list(group_centrality_data.keys()):
            for sid in list(group_centrality_data[grp].keys()):
                for tsk in list(group_centrality_data[grp][sid].keys()):
                    if not group_centrality_data[grp][sid][tsk]:
                        del group_centrality_data[grp][sid][tsk]
                if not group_centrality_data[grp][sid]:
                    del group_centrality_data[grp][sid]

        with open(centrality_pickle_path, 'wb') as centrality_file:
            pickle.dump({'settings': settings, 'centrality': group_centrality_data}, centrality_file)

    csv_save_path, centrality_df = export_centrality_to_csv(
        group_centrality_data, CENTRALITY_CONDITION_TASKS,
        save_path=Path(result_base_path) / "centrality" / "csv",
    )

    # How much data reached the DataFrame used by the statistics
    _value_cols = [c for c in centrality_df.columns if c not in ('group', 'subject_id')]
    _n_finite = int(centrality_df[_value_cols].notna().to_numpy().sum())
    print(f"[centrality] DataFrame: {len(centrality_df)} subjects, "
          f"{_n_finite} finite values across {len(_value_cols)} segment/condition/direction columns")
    if _n_finite == 0:
        print("[centrality] WARNING: DataFrame is all-NaN — no task data reached the "
              "DataFrame. Check that task_names are set.")

    # Task labels present in the DataFrame (column format: {segment}_{task label}_{direction})
    present_prefixes = set()
    for c in _value_cols:
        parts = c.rsplit('_', 2)
        if len(parts) == 3:
            present_prefixes.add(parts[1])

    condition_present = [p for p in condition_labels if p in present_prefixes]
    other_present = sorted(p for p in present_prefixes if p not in condition_labels)
    print(f"[centrality] Condition tasks analysed: {condition_present or 'none'}"
          f" | other tasks: {other_present or 'none'}")
    if len(condition_present) == 1:
        print("[centrality] Only one condition task - no within-group comparison across conditions.")

    # --- Condition tasks (e.g. walking speeds): between and within groups ---
    if condition_present:
        results = analyze_centrality_statistics_by_community(
            centrality_df, consensus_communities, condition_present, alpha=0.05,
            correction_methods=correction_methods,
            remove_outliers=REMOVE_OUTLIERS, outlier_k=OUTLIER_IQR_K,
        )
        statistics_to_csv(results, correction_methods,
                          Path(result_base_path) / "centrality" / "csv" / "centrality_statistics.csv")
        plot_community_nodal_strength(
            centrality_df, consensus_communities, results,
            save_dir=Path(result_base_path) / "community_plots",
            conditions=condition_present, correction_method=correction_methods[0],
            y_limits=CENTRALITY_PLOT_YLIM,
        )

    # --- Every other task (e.g. walkStroop): between groups only ---
    for task_prefix in other_present:
        plot_community_nodal_strength_single_task(
            centrality_df, consensus_communities, task_prefix,
            save_dir=Path(result_base_path) / "community_plots" / task_prefix,
            correction_method=correction_methods[0],
            remove_outliers=REMOVE_OUTLIERS, outlier_k=OUTLIER_IQR_K,
        )

    return