"""
graphs.py — Kinectome graphs.
==============================

A kinectome is turned into complete weighted graphs: body segments are nodes,
and every pair of segments is connected by an edge weighted by their
correlation plus a fixed offset (``GRAPH_WEIGHT_OFFSET``, default 1):

    weight(i, j) = r(i, j) + GRAPH_WEIGHT_OFFSET

The offset is the same for every participant, gait cycle and task, so all
weights are non-negative (needed for Louvain community detection and
modularity) while the sign information is kept: anti-phase segments
(negative r) get weak edges. Because the offset is a constant, group
comparisons of sums or means of edge weights give the same results as on the
raw correlations.
"""

import numpy as np
import networkx as nx


def build_graph(kinectome, marker_list):
    """Build weighted graphs from a kinectome (edge weight = r + ``GRAPH_WEIGHT_OFFSET``).

    One graph per movement direction (AP, ML, V) for a directional
    (3-dimensional) kinectome, or a single graph for a full (2-dimensional)
    kinectome, whose nodes are then the per-direction labels (``head_AP``,
    ``head_ML``, ...).

    Parameters
    ----------
    kinectome : np.ndarray
        Correlation matrix of shape (n_markers*3, n_markers*3) for a full
        kinectome, or (n_markers, n_markers, n_directions) for a directional one.
    marker_list : list[str]
        Ordered base marker names of the matrix rows/columns.

    Returns
    -------
    list[nx.Graph]
        Weighted undirected graphs, one per direction ([AP, ML, V] or
        [full]); complete unless the kinectome has NaN entries, which get no
        edge. Callers must handle NaN themselves: the centrality analysis
        skips gait cycles with NaN, the pattern analysis reports participants
        whose pattern misses an edge.
    """
    from config import GRAPH_WEIGHT_OFFSET

    if GRAPH_WEIGHT_OFFSET < 1:
        raise ValueError(f"config.GRAPH_WEIGHT_OFFSET = {GRAPH_WEIGHT_OFFSET} must be >= 1, "
                         f"so that every edge weight (r + offset, r >= -1) is non-negative.")

    directions = ['AP', 'ML', 'V']
    marker_list = (
        [f"{m}_{d}" for m in marker_list for d in directions]
        if kinectome.ndim == 2 else marker_list
    )
    kinectome = np.expand_dims(kinectome, axis=-1) if kinectome.ndim == 2 else kinectome

    graphs = []
    for direction in range(kinectome.shape[-1]):
        G = nx.Graph()
        num_nodes = kinectome.shape[0]

        for i in range(num_nodes):
            G.add_node(marker_list[i])

        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                weight = kinectome[i, j, direction] + GRAPH_WEIGHT_OFFSET
                if not np.isnan(weight):
                    G.add_edge(marker_list[i], marker_list[j], weight=weight)

        graphs.append(G)

    return graphs


def all_graphs_for_subject(kinectomes, marker_list):
    """Build graphs for all gait cycles of one participant.

    Parameters
    ----------
    kinectomes : list[np.ndarray]
        Kinectome matrices, one per gait cycle (after any marker exclusion).
    marker_list : list[str]
        Ordered base marker names of the (reduced) kinectomes; expanded to
        per-direction labels for full kinectomes (see :func:`build_graph`).

    Returns
    -------
    dict[str, list[nx.Graph]]
        Keyed by direction — ``'AP'``, ``'ML'``, ``'V'`` for directional
        kinectomes, or ``'full'`` for full kinectomes — each a list of graphs,
        one per gait cycle.
    """
    if not kinectomes:
        return {}

    # A full kinectome (2D) yields one graph ('full'); a directional one (3D)
    # yields three ('AP', 'ML', 'V'). Pick the key set from the first cycle.
    n_graphs = len(build_graph(kinectomes[0], marker_list))
    keys = ['full'] if n_graphs == 1 else ['AP', 'ML', 'V']
    all_graphs = {key: [] for key in keys}

    for kinectome in kinectomes:
        graphs = build_graph(kinectome, marker_list)
        for i, key in enumerate(keys):
            all_graphs[key].append(graphs[i])

    return all_graphs


def jaccard_complete_communities(comm1, comm2):
    """Jaccard similarity between two sets (|intersection| / |union|).

    Used for community node sets (modularity) and for pattern edge sets
    (patterns; edges given as ``(min(u, v), max(u, v))`` tuples).

    Parameters
    ----------
    comm1, comm2 : set or list
        Elements of the two sets (nodes, or canonical edge tuples).

    Returns
    -------
    float
        Jaccard similarity in [0, 1] (0 if both sets are empty).
    """
    intersection = len(set(comm1) & set(comm2))
    union = len(set(comm1) | set(comm2))
    return intersection / union if union > 0 else 0