"""
tda_kinectome.py — Topological data analysis (TDA) of kinectome graphs.
========================================================================

Persistent homology of kinectomes with giotto-tda
(https://giotto-ai.github.io/gtda-docs/). Pipeline Step 6; two independent
analyses:

``tda_main`` — persistent homology and group comparison
``tda_fingerprint_main`` — topological fingerprinting

Both use the same age-matched groups (``groups.get_matched_groups_for_task``)
and task-specific marker exclusion (``EXCLUDE_MARKERS_BY_TASK``) as the other
analyses, and work for full and directional kinectomes (each direction is
then its own graph).

Filtration
----------
Edges are filtered by absolute correlation: at threshold ``t`` only edges
with ``|w| >= t`` are kept. This is a sub-level-set filtration of the
distance

    d(i, j) = 1 - |w(i, j)|            in [0, 1]

(keeping ``|w| >= t`` = keeping ``d <= 1 - t``). The flag (clique) complex on
the sub-level sets of ``d`` gives the persistence diagram in one pass
(FlagserPersistence); Betti numbers are read off at the thresholds ``t``
(``TDA_THRESHOLD_START/STOP/STEP``). Classes that never die get the death
value ``TDA_INFINITY_SENTINEL``.

tda_main
--------
Levels (``TDA_LEVELS``): ``'subject'`` = one averaged kinectome per
participant; ``'cycle'`` = every single-gait-cycle kinectome.

Per graph (``RESULT_BASE_PATH/tda/<level>/<group>/<direction>/``): Betti
curves, persistence diagram and barcode.

Cross-cycle (``'cycle'`` level only, ``tda/cross_cycle/``): per participant,
the Betti number of every gait cycle at ``TDA_CROSS_CYCLE_THRESHOLD`` and the
bottleneck distance between consecutive cycles (topological stride-to-stride
variability); its mean per participant is compared between the groups (also
when ``TDA_LEVELS = ['cycle']``).

Group comparison (``tda/group_comparison/``), separately per task / kinematic
signal / direction; everything except the cross-cycle test needs the
``'subject'`` level:

- scalar features per homology dimension (number of features, total / max /
  mean persistence, persistence entropy), outliers removed within each group
  (``REMOVE_OUTLIERS``; also for the Betti curves and cross-cycle values,
  not for persistence-image pixels): Shapiro-Wilk per group; both normal
  -> Welch's t-test with Cohen's d, otherwise Mann-Whitney U with
  rank-biserial correlation (effects: positive = clinical group larger);
  Benjamini-Hochberg FDR across the features of a stratum. A feature with
  the same value in every participant (zero variance, e.g. ``H0_max_pers``,
  which is always the infinity sentinel) is not tested, is reported as
  ``not_tested_constant`` and is left out of the FDR family. The same rule
  applies to every other test of this module (e.g. Betti numbers at the
  thresholds where all participants have the same count);
- group-mean Betti curves with a pointwise test (FDR across thresholds);
- persistence images (``TDA_PI_BINS``): pixel-wise group difference (FDR
  across pixels) and a cross-validated logistic-regression classifier
  (``TDA_CV_FOLDS``, ``TDA_LOGREG_C``) with a label-permutation p-value
  (``TDA_N_PERMUTATIONS``). The image grid of the classifier is fitted on
  the training participants of each fold only;
- persistence landscapes (``TDA_LANDSCAPE_LAYERS``, ``TDA_LANDSCAPE_BINS``):
  group-mean landscapes and a permutation test on the L2 distance between
  them (``TDA_N_PERMUTATIONS``).

The grids of the pixel-wise test and the landscapes are fitted on all
participants of a stratum: they use no group labels and are the same for
every permutation, so the tests stay exact.

Betti curves and landscapes share one x-axis (correlation threshold |r|, from
strong to weak) and are also saved side by side per task and homology
dimension (``topology_group_<task>_<...>_H<k>.png``).

All tests go into ``tda_group_comparison.csv``. ``significant`` is the
decision at alpha = 0.05 after the correction given in ``correction``
(``fdr_bh`` for the scalar features, ``none`` for the single tests).
Cycle-level graphs are never pooled across participants.

tda_fingerprint_main
--------------------
Per task in ``TASK_NAMES`` (``tda/fingerprint/``), on raw and/or normalised
kinectomes (``TDA_FP_NORMALIZE_MODES``; normalised = every off-diagonal value
divided by the largest off-diagonal |r| of that matrix, see
``_normalise_matrix``), with persistence-image features (``TDA_FP_PI_BINS``,
plus scalar summaries if ``TDA_FP_USE_SCALARS``):

Directional kinectomes: every direction (AP, ML, V) is analysed separately.

(A) group discriminability: leave-one-out logistic regression
    (``TDA_FP_LOGREG_C``; persistence-image grid and standardisation fitted
    on the training participants of each split), reported per class next to
    the majority-class baseline, with a label-permutation p-value of the
    balanced accuracy (``TDA_FP_N_PERMUTATIONS``);
(B) individual identifiability (``TDA_FP_IDENTIFY``): each participant's gait
    cycles are split in half; a participant counts as identified if their
    first half is closest (correlation distance of standardised features) to
    their own second half.

Random parts are seeded with ``TDA_RANDOM_SEED``. The label permutations of
both classifiers run on ``N_JOBS`` worker processes (results do not depend on
``N_JOBS``).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.data_utils.data_loader import load_kinectomes, exclude_markers_from_kinectome
from src.data_utils.groups import (CONTROL_GROUP, clinical_group_name,
                                   get_matched_groups_for_task, run_for_subject)
from src.data_utils.statistics import iqr_keep_mask


_DIRS3 = ["AP", "ML", "V"]
DIM_COLORS = {0: "tab:blue", 1: "tab:orange", 2: "tab:green",
              3: "tab:red", 4: "tab:purple"}


# --------------------------------------------------------------------------- #
# Matrix preparation
# --------------------------------------------------------------------------- #

def weights_to_distance(weights: np.ndarray) -> np.ndarray:
    """Convert a signed 2D weight matrix into a [0, 1] distance d = 1 - |w|.
    Symmetry is enforced and the diagonal set to 0 (all vertices present from
    the start)."""
    w = np.asarray(weights, dtype=float)
    w = (w + w.T) / 2.0
    dist = 1.0 - np.abs(w)
    np.clip(dist, 0.0, 1.0, out=dist)
    np.fill_diagonal(dist, 0.0)
    return dist


def _matrix_directions(kinectome, full):
    """Yield (direction_label, 2D_matrix) for one stored kinectome.
    Full -> [('full', M)]; directional (3D) -> [('AP',..),('ML',..),('V',..)].
    A 2D array is always treated as a single 'full' graph regardless of the
    flag, since it has no separable directions."""
    arr = np.asarray(kinectome, dtype=float)
    if arr.ndim == 2:
        yield ('full', arr)
    else:
        for i in range(arr.shape[2]):
            yield (_DIRS3[i], arr[:, :, i])


# --------------------------------------------------------------------------- #
# Persistent homology / Betti numbers
# --------------------------------------------------------------------------- #

def compute_persistence_diagrams(distance_matrices, homology_dimensions,
                                 infinity_sentinel):
    """Persistence diagrams for a list of 2D distance matrices via
    FlagserPersistence (undirected flag complex, dims as configured).

    Matrices of different sizes (e.g. tasks with excluded markers) are
    processed in separate batches; the diagrams are returned in input order.
    """
    from gtda.homology import FlagserPersistence  # imported lazily
    model = FlagserPersistence(
        homology_dimensions=homology_dimensions,
        directed=False,
        filtration="max",
        max_edge_weight=1.0,
        infinity_values=infinity_sentinel,
        reduced_homology=False,
        n_jobs=-1,
    )
    distance_matrices = list(distance_matrices)
    diagrams = [None] * len(distance_matrices)
    by_shape = {}
    for i, M in enumerate(distance_matrices):
        by_shape.setdefault(np.shape(M), []).append(i)
    for idx in by_shape.values():
        batch = np.stack([distance_matrices[i] for i in idx], axis=0)
        for i, diagram in zip(idx, model.fit_transform(batch)):
            diagrams[i] = diagram
    return diagrams


def betti_curve_from_diagram(diagram, homology_dimensions, distance_values):
    """b_k(d) = #{(birth, death) of dim k : birth <= d < death}, at each
    d = 1 - t. Returns {k: counts_over_thresholds}."""
    births, deaths, dims = diagram[:, 0], diagram[:, 1], diagram[:, 2]
    betti = {}
    for k in homology_dimensions:
        mask_k = dims == k
        b_k, d_k = births[mask_k], deaths[mask_k]
        betti[k] = np.array(
            [np.sum((b_k <= d) & (d_k > d)) for d in distance_values], dtype=int
        )
    return betti


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #

CORR_AXIS_LABEL = r"Correlation threshold $|r|$  (links kept: $|r| \geq$ threshold)"


def _correlation_axis(ax):
    """Shared x-axis of the Betti-curve and landscape plots: correlation
    threshold from strong (1, left) to weak (0, right), i.e. the order in
    which links are added."""
    ax.set_xlim(1.0, 0.0)
    ax.set_xticks([1.0, 0.75, 0.5, 0.25, 0.0])
    ax.set_xlabel(CORR_AXIS_LABEL)


def plot_betti_curves(betti_by_dim, filter_thresholds, out_path, title):
    """Betti number of every homology dimension against the correlation threshold."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, counts in betti_by_dim.items():
        ax.plot(filter_thresholds, counts, marker="o", markersize=3,
                label=f"$b_{{{k}}}$", color=DIM_COLORS.get(k))
    _correlation_axis(ax)
    ax.set_ylabel("Betti number")
    ax.set_title(f"Betti curves\n{title}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_persistence_diagrams(diagram, homology_dimensions, infinity_sentinel,
                              out_path, title):
    """Persistence diagram (birth vs death in d = 1 - |w|), one panel per dimension.

    Classes that never die are drawn at death = 1 as triangles.
    """
    n_dim = len(homology_dimensions)
    ncols = 3
    nrows = int(np.ceil(n_dim / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 4.3 * nrows),
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[n_dim:]:
        ax.axis("off")
    for ax, k in zip(axes, homology_dimensions):
        mask = diagram[:, 2] == k
        b, d = diagram[mask, 0], diagram[mask, 1]
        essential = d >= (infinity_sentinel - 1e-9)
        finite = ~essential
        ax.scatter(b[finite], d[finite], color=DIM_COLORS.get(k), alpha=0.7,
                   label=f"H{k}")
        if essential.any():
            ax.scatter(b[essential], np.full(essential.sum(), 1.0), marker="^",
                       color=DIM_COLORS.get(k), edgecolor="black", s=80,
                       label=f"H{k} (never dies)")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(-0.02, 1.08)
        ax.set_xlabel("Birth ($d = 1 - |w|$)")
        ax.set_ylabel("Death ($d = 1 - |w|$)")
        ax.set_title(f"H{k}")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Persistence diagrams\n{title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_barcode(diagram, homology_dimensions, infinity_sentinel, out_path,
                 title):
    """Persistence barcode with the correlation filtration as the x-axis.

    Each homology class is one horizontal bar from birth to death in
    ``d = 1 - |w|`` (bottom axis). A secondary top axis relabels the same
    positions in correlation strength ``|w| = 1 - d`` so the bar can be read
    as "the range of correlation strengths over which this feature exists".
    Longer bars = features that persist across a wide correlation range
    (robust structure); short bars = likely noise. Essential classes (death =
    sentinel) are drawn to d = 1.0 with an open arrow head.

    Bars are grouped and coloured by dimension, sorted by birth within each
    dimension so the longest-lived features are easy to spot.
    """
    births, deaths, dims = diagram[:, 0], diagram[:, 1], diagram[:, 2]

    # Collect bars per dimension, dropping zero-persistence padding rows.
    ordered = []  # (dim, birth, death, essential)
    for k in homology_dimensions:
        mask = dims == k
        b_k, d_k = births[mask], deaths[mask]
        keep = d_k > b_k
        b_k, d_k = b_k[keep], d_k[keep]
        order = np.argsort(b_k)
        for b, d in zip(b_k[order], d_k[order]):
            essential = d >= (infinity_sentinel - 1e-9)
            ordered.append((k, float(b), 1.0 if essential else float(d),
                            essential))

    if not ordered:
        fig, ax = plt.subplots(figsize=(7.5, 3))
        ax.text(0.5, 0.5, "no persistent features", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    height = max(3.0, 0.16 * len(ordered) + 1.2)
    fig, ax = plt.subplots(figsize=(8, height))
    seen_dims = set()
    for y, (k, b, d, essential) in enumerate(ordered):
        colour = DIM_COLORS.get(k)
        label = f"H{k}" if k not in seen_dims else None
        seen_dims.add(k)
        ax.plot([b, d], [y, y], color=colour, linewidth=2.4, solid_capstyle="butt",
                label=label)
        if essential:
            ax.plot(d, y, marker=">", color=colour, markersize=7)

    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-1, len(ordered))
    ax.set_yticks([])
    ax.set_xlabel(r"Filtration $d = 1 - |w|$  (feature born at strong $|w|$, dies as $|w|$ weakens)")
    ax.grid(True, axis="x", alpha=0.3)

    # Top axis in correlation strength |w| = 1 - d (runs 1 -> 0).
    secax = ax.secondary_xaxis("top", functions=(lambda x: 1 - x, lambda x: 1 - x))
    secax.set_xlabel(r"Correlation strength $|w| = 1 - d$")

    # De-duplicate legend labels.
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=9)
    ax.set_title(f"Persistence barcode\n{title}", pad=28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Data assembly (matrices + labels) following pipeline conventions
# --------------------------------------------------------------------------- #

def _gather_matrices(diagnosis, kinematics_list, task_names, tracking_systems,
                     runs, pd_on, full, correlation_method, marker_list_affect,
                     levels):
    """Collect the 2D distance matrices to analyse.

    Every participant is loaded once per task, in the medication condition
    ``runs[0]`` (``run_for_subject``: ``'on'`` for ``pd_on``, no condition
    for controls). Markers in ``EXCLUDE_MARKERS_BY_TASK`` are removed from
    every kinectome.

    Returns
    -------
    list[dict]
        One dict per graph: ``matrix`` (distance matrix), ``level``,
        ``group``, ``sub_id``, ``task``, ``kinematic``, ``direction``,
        ``cycle`` (index, or None at subject level), ``stem`` (file-name
        stem) and ``subdir`` (output subfolder).
    """
    from config import KINECTOME_SAVE_PATH, EXCLUDE_MARKERS_BY_TASK

    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, task_names)
    all_disease = sorted(set(s for ids in task_disease_ids.values() for s in ids))
    all_control = sorted(set(s for ids in task_control_ids.values() for s in ids))
    pk_name = clinical_group_name(diagnosis)
    ctrl_name = CONTROL_GROUP
    run = runs[0] if isinstance(runs, (list, tuple)) else runs

    items = []

    for kinematics in kinematics_list:
        for sub_id in all_disease + all_control:
            group = pk_name if sub_id in all_disease else ctrl_name
            sub_run = run_for_subject(sub_id, run, all_disease, pd_on)
            for tracksys in tracking_systems:
                for task_name in task_names:
                    # per-task matched membership
                    if sub_id in all_disease and sub_id not in task_disease_ids.get(task_name, []):
                        continue
                    if sub_id in all_control and sub_id not in task_control_ids.get(task_name, []):
                        continue

                    kinectomes = load_kinectomes(
                        KINECTOME_SAVE_PATH, sub_id, task_name, tracksys, sub_run,
                        kinematics, full, correlation_method
                    )
                    if not kinectomes:
                        continue

                    # Marker exclusion (full and directional kinectomes). Every
                    # kinectome is reduced with the ORIGINAL marker list.
                    exclude = EXCLUDE_MARKERS_BY_TASK.get(task_name, [])
                    if exclude:
                        kinectomes = [exclude_markers_from_kinectome(k, marker_list_affect, exclude)[0]
                                      for k in kinectomes]

                    # ---- level: subject (mean over cycles) ----
                    if 'subject' in levels:
                        mean_k = np.nanmean(np.stack(kinectomes, axis=0), axis=0)
                        for dlabel, dmat in _matrix_directions(mean_k, full):
                            items.append({
                                'matrix': weights_to_distance(dmat),
                                'level': 'subject', 'group': group,
                                'sub_id': sub_id, 'task': task_name,
                                'kinematic': kinematics, 'cycle': None,
                                'direction': dlabel,
                                'stem': f"{sub_id}_{task_name}_{kinematics}_{dlabel}_mean",
                                'subdir': Path('subject') / group / dlabel,
                            })

                    # ---- level: cycle (each cycle separately) ----
                    if 'cycle' in levels:
                        for ci, cyc in enumerate(kinectomes):
                            for dlabel, dmat in _matrix_directions(cyc, full):
                                items.append({
                                    'matrix': weights_to_distance(dmat),
                                    'level': 'cycle', 'group': group,
                                    'sub_id': sub_id, 'task': task_name,
                                    'kinematic': kinematics, 'cycle': ci,
                                    'direction': dlabel,
                                    'stem': f"{sub_id}_{task_name}_{kinematics}_{dlabel}_cycle{ci:03d}",
                                    'subdir': Path('cycle') / group / dlabel / f"sub-{sub_id}",
                                })

    return items


# --------------------------------------------------------------------------- #
# Diagram <-> giotto batch conversion (padding to equal length)
# --------------------------------------------------------------------------- #

def _stack_diagrams(diagram_list, homology_dimensions):
    """Pad a list of (n_i, 3) diagrams and stack into the (n_samples, n_points,
    3) array giotto-tda expects.

    giotto requires the *same number of triples per homology dimension* across
    all diagrams (not just equal total length), so padding is done per
    dimension with trivial (b, b, dim) points (zero persistence) that every
    giotto transformer ignores. The padding birth is set to each diagram's own
    max birth in that dimension (0.0 if none), keeping the trivial points on
    the diagonal."""
    if not diagram_list:
        return None
    dims = list(homology_dimensions)

    # Max count of points per dimension across the whole batch.
    max_per_dim = {}
    for k in dims:
        max_per_dim[k] = max(int(np.sum(d[:, 2] == k)) for d in diagram_list)

    padded = []
    for d in diagram_list:
        blocks = []
        for k in dims:
            sub = d[d[:, 2] == k]
            need = max_per_dim[k] - sub.shape[0]
            if need > 0:
                # trivial diagonal points (birth = death) for this dimension
                fill_val = float(sub[:, 0].max()) if sub.shape[0] else 0.0
                pad = np.column_stack([
                    np.full(need, fill_val), np.full(need, fill_val),
                    np.full(need, float(k))])
                sub = np.vstack([sub, pad]) if sub.shape[0] else pad
            blocks.append(sub)
        padded.append(np.vstack(blocks))
    return np.stack(padded, axis=0)


# --------------------------------------------------------------------------- #
# Persistence images: vectorise diagrams, pixel-wise test + classifier
# --------------------------------------------------------------------------- #

def persistence_images(diagram_list, homology_dimensions, n_bins,
                       return_samplings=False):
    """Vectorise a list of diagrams into persistence images.

    The image grid is fitted on all diagrams of the list.

    Returns
    -------
    images : np.ndarray
        (n_samples, n_dims, n_bins, n_bins), giotto-tda layout: rows run
        from the HIGHEST to the lowest persistence, columns from the lowest
        to the highest birth.
    flat : np.ndarray
        (n_samples, n_dims * n_bins * n_bins).
    samplings : dict, only if ``return_samplings``
        ``{dim: (2, n_bins) array}``: birth values (row 0) and persistence
        values (row 1, ascending) of the grid.
    """
    from gtda.diagrams import PersistenceImage
    X = _stack_diagrams(diagram_list, homology_dimensions)
    pi = PersistenceImage(n_bins=n_bins)
    images = pi.fit_transform(X)
    flat = images.reshape(images.shape[0], -1)
    if return_samplings:
        return images, flat, dict(pi.samplings_)
    return images, flat


class _FoldPersistenceImages:
    """Persistence-image features with the grid fitted on a subset only.

    ``features(fit_idx)`` fits giotto's ``PersistenceImage`` grid on the
    diagrams ``fit_idx`` (e.g. the training participants of a CV fold) and
    returns the flattened images of ALL diagrams on that grid. The grid only
    depends on the birth/persistence ranges of the fitted diagrams, so the
    transformed images are cached per grid (results are identical to
    re-transforming in every fold).
    """

    def __init__(self, diagram_list, homology_dimensions, n_bins):
        self.X = _stack_diagrams(diagram_list, homology_dimensions)
        self.n_bins = n_bins
        self._cache = {}

    def features(self, fit_idx):
        from gtda.diagrams import PersistenceImage
        pi = PersistenceImage(n_bins=self.n_bins).fit(self.X[np.asarray(fit_idx)])
        key = tuple((dim, np.asarray(pi.samplings_[dim]).tobytes())
                    for dim in pi.homology_dimensions_)
        if key not in self._cache:
            images = pi.transform(self.X)
            self._cache[key] = images.reshape(images.shape[0], -1)
        return self._cache[key]


def pi_pixelwise_difference(img_disease, img_control):
    """Pixel-wise PD-vs-control comparison of persistence images.
    ``img_*`` are (n_subjects, n_dims, n_bins, n_bins). For each pixel runs the
    distribution-aware two-sample test, FDR-corrects across all pixels (all
    dims together), and returns per-dimension arrays:
        {k: {'effect': (n_bins,n_bins), 'p': ..., 'q': ..., 'sig': ...}}
    Effect is disease - control mean (signed), useful as a difference heatmap.
    """
    n_dims = img_disease.shape[1]
    n_bins = img_disease.shape[2]
    # Collect p-values across every pixel and dim, then one global FDR.
    p_all, coords = [], []
    diff_by_dim = {}
    for di in range(n_dims):
        diff_by_dim[di] = np.full((n_bins, n_bins), np.nan)
        for r in range(n_bins):
            for c in range(n_bins):
                d = img_disease[:, di, r, c]
                ct = img_control[:, di, r, c]
                diff_by_dim[di][r, c] = np.nanmean(d) - np.nanmean(ct)
                # Skip pixels that are all-zero in both groups (empty region).
                if np.allclose(d, 0) and np.allclose(ct, 0):
                    continue
                # No outlier removal per pixel: most pixels are 0 for many
                # participants, so an IQR rule is not meaningful here
                res = compare_feature(d, ct, remove_outliers=False)
                p_all.append(res["p"])
                coords.append((di, r, c))
    rej, q = _fdr_bh(p_all)
    out = {di: {"effect": diff_by_dim[di],
                "p": np.full((n_bins, n_bins), np.nan),
                "q": np.full((n_bins, n_bins), np.nan),
                "sig": np.zeros((n_bins, n_bins), bool)}
           for di in range(n_dims)}
    for (di, r, c), pv, qv, rj in zip(coords, p_all, q, rej):
        out[di]["p"][r, c] = pv
        out[di]["q"][r, c] = qv
        out[di]["sig"][r, c] = rj
    return out


def plot_pi_difference(pixel_result, homology_dimensions, out_path, title,
                       samplings=None):
    """Heatmap of the clinical-vs-control persistence-image difference per
    dimension, with FDR-significant pixels outlined.

    giotto-tda stores the images with the highest persistence in row 0; the
    rows are flipped here so that persistence increases upwards (birth on
    the x-axis, persistence on the y-axis). With ``samplings`` (from
    ``persistence_images(..., return_samplings=True)``) the axes show the
    birth and persistence values of the grid, otherwise bin indices.
    """
    n_dims = len(homology_dimensions)
    fig, axes = plt.subplots(1, n_dims, figsize=(4.6 * n_dims, 4.2),
                             squeeze=False)
    axes = axes.ravel()
    for ax, di, k in zip(axes, range(n_dims), homology_dimensions):
        # Row 0 = lowest persistence after the flip (drawn at the bottom).
        eff = pixel_result[di]["effect"][::-1]
        sig = pixel_result[di]["sig"][::-1]
        n_rows, n_cols = eff.shape
        grid = samplings.get(k) if samplings is not None else None
        if grid is not None:
            births, pers = np.asarray(grid[0], float), np.asarray(grid[1], float)
            # giotto puts a point in pixel j if grid[j] <= value < grid[j + 1]
            db = (births[-1] - births[0]) / max(n_cols - 1, 1) or 1.0
            dp = (pers[-1] - pers[0]) / max(n_rows - 1, 1) or 1.0
            extent = (births[0], births[-1] + db, pers[0], pers[-1] + dp)
            to_x = lambda c: births[0] + (c + 0.5) * db
            to_y = lambda r: pers[0] + (r + 0.5) * dp
            xlabel = "Birth ($d = 1 - |r|$)"
            ylabel = "Persistence (death $-$ birth)"
        else:
            extent = (-0.5, n_cols - 0.5, -0.5, n_rows - 0.5)
            to_x = to_y = lambda i: i
            xlabel, ylabel = "birth bin", "persistence bin"
        vlim = np.nanmax(np.abs(eff)) or 1.0
        im = ax.imshow(eff, origin="lower", cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                       aspect="auto", extent=extent)
        # Outline significant pixels.
        ys, xs = np.where(sig)
        ax.scatter(to_x(xs), to_y(ys), marker="s", facecolors="none",
                   edgecolors="black", s=40, linewidths=1.0, label="q<0.05")
        ax.set_title(f"H{k}  (clinical $-$ control)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if sig.any():
            ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Persistence-image difference\n{title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _cv_auc(pi_features, y, n_splits, fold_seed, C):
    """Per-fold ROC AUCs of a stratified k-fold logistic regression on
    persistence-image features whose grid is fitted on each training fold
    (``pi_features``: ``_FoldPersistenceImages``)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=fold_seed)
    aucs = []
    for tr, te in skf.split(np.zeros((len(y), 1)), y):
        if len(np.unique(y[te])) < 2:
            continue
        X = pi_features.features(tr)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=C, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], prob))
    return np.array(aucs)


def pi_classifier_auc(diagram_list, labels, homology_dimensions, n_bins,
                      n_splits, n_perm, seed, C=1.0, n_jobs=1):
    """Cross-validated clinical-vs-control classification on persistence-image
    vectors, with a label-permutation null for the AUC.

    Inside each fold, the persistence-image grid, the standardisation and the
    logistic regression (regularisation ``C``) are fitted on the training
    participants only, so the held-out participants never influence the
    features. The null distribution repeats the whole procedure (new
    stratified folds) on ``n_perm`` label permutations.

    Parameters
    ----------
    diagram_list : list[np.ndarray]
        One persistence diagram per participant.
    labels : array-like of int
        1 = clinical group, 0 = control group.
    homology_dimensions : tuple[int]
        Homology dimensions of the diagrams.
    n_bins : int
        Persistence-image bins per axis.
    n_splits : int
        Number of CV folds (reduced to the size of the smaller group).
    n_perm : int
        Number of label permutations.
    seed : int
        Seed of the folds and permutations.
    C : float
        Inverse regularisation strength (``TDA_LOGREG_C``).
    n_jobs : int
        Worker processes for the permutations (results do not depend on it).

    Returns
    -------
    dict
        ``auc`` (mean over folds), ``p_perm`` (one-sided permutation p-value),
        ``fold_aucs`` and ``null_mean``; NaN if a group has fewer than 3
        participants.
    """
    from joblib import Parallel, delayed

    y = np.asarray(labels, int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    min_class = min(n_pos, n_neg)
    if min_class < 3:
        return {"auc": np.nan, "p_perm": np.nan, "fold_aucs": [],
                "null_mean": np.nan, "note": "too few subjects per group"}
    k = min(n_splits, min_class)
    pi_features = _FoldPersistenceImages(diagram_list, homology_dimensions, n_bins)

    obs_folds = _cv_auc(pi_features, y, k, seed, C)
    obs = float(np.mean(obs_folds)) if obs_folds.size else np.nan

    # Permuted labels and fold seeds drawn in a fixed order -> identical
    # results for any n_jobs
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        perms.append((yp, int(rng.integers(1e9))))
    fold_aucs = Parallel(n_jobs=n_jobs)(
        delayed(_cv_auc)(pi_features, yp, k, fseed, C) for yp, fseed in perms)
    null = np.array([np.mean(fa) for fa in fold_aucs if fa.size])
    # One-sided: how often does the null reach the observed AUC?
    p_perm = (np.sum(null >= obs) + 1) / (null.size + 1) if null.size else np.nan
    return {"auc": obs, "p_perm": float(p_perm),
            "fold_aucs": [float(a) for a in obs_folds],
            "null_mean": float(np.mean(null)) if null.size else np.nan}


# --------------------------------------------------------------------------- #
# Persistence landscapes: averageable summary + L2 permutation test
# --------------------------------------------------------------------------- #

def persistence_landscapes(diagram_list, homology_dimensions, n_layers, n_bins):
    """Vectorise diagrams into persistence landscapes.

    Unlike diagrams, landscapes live in a vector space, so a group *mean*
    landscape is well-defined (this is the averageable stand-in for an
    'average barcode'). giotto returns (n_samples, n_dims*n_layers, n_bins)
    with channels ordered dim-major/layer-minor: channel for dim-index ``di``
    and layer ``l`` is ``di*n_layers + l``.

    Returns
    -------
    land : np.ndarray
        (n_samples, n_dims * n_layers, n_bins).
    samplings : dict
        ``{dim: (n_bins,) array}``: the filtration values d at which the
        landscapes of homology dimension ``dim`` are sampled (giotto fits a
        separate grid per dimension).
    """
    from gtda.diagrams import PersistenceLandscape
    X = _stack_diagrams(diagram_list, homology_dimensions)
    pl = PersistenceLandscape(n_layers=n_layers, n_bins=n_bins)
    land = pl.fit_transform(X)  # (n_samples, n_dims*n_layers, n_bins)
    samplings = {dim: np.asarray(s, float) for dim, s in pl.samplings_.items()}
    return land, samplings


def _dim_channels(di, n_layers):
    """Channel indices for homology-dimension index ``di`` (dim-major order)."""
    return list(range(di * n_layers, (di + 1) * n_layers))


def landscape_l2_permutation(land_disease, land_control, n_perm, seed):
    """Permutation test on the L2 distance between the two group-MEAN
    landscapes, per homology dimension.

    Statistic: || mean_disease - mean_control ||_2 over that dimension's
    channels/bins. Labels are shuffled ``n_perm`` times to build the null.
    Returns {di: {'l2': observed, 'p_perm': p, 'null_mean': ...}}.
    ``land_*`` are (n_subjects, n_channels, n_bins)."""
    d = np.asarray(land_disease, float)
    c = np.asarray(land_control, float)
    pooled = np.concatenate([d, c], axis=0)
    labels = np.array([1] * d.shape[0] + [0] * c.shape[0])
    rng = np.random.default_rng(seed)

    # The caller passes the channels of one homology dimension only.
    def _l2(mask_a, mask_b):
        ma = pooled[mask_a].mean(axis=0)
        mb = pooled[mask_b].mean(axis=0)
        return float(np.sqrt(np.sum((ma - mb) ** 2)))

    obs = _l2(labels == 1, labels == 0)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(labels)
        null[i] = _l2(perm == 1, perm == 0)
    p_perm = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return {"l2": obs, "p_perm": float(p_perm),
            "null_mean": float(np.mean(null))}


def _draw_group_landscape(ax, land_disease, land_control, n_layers, samplings,
                          disease_name, control_name):
    """Group-mean landscape (layer 1 solid with +/- SEM band, deeper layers
    faded) on the correlation-threshold axis (|r| = 1 - d).

    ``samplings`` is the (n_bins,) filtration grid d of this homology
    dimension (``persistence_landscapes(...)[1][dim]``).
    """
    n_bins = land_disease.shape[2] if land_disease is not None else land_control.shape[2]
    d = np.ravel(np.asarray(samplings, float))
    if d.size != n_bins:
        raise ValueError(f"Landscape grid has {d.size} points, expected {n_bins}.")
    x = 1.0 - d          # distance d = 1 - |r|  ->  |r|

    for land, name, colour in ((land_disease, disease_name, "tab:red"),
                               (land_control, control_name, "tab:blue")):
        if land is None or land.shape[0] == 0:
            continue
        # layer 1 mean + SEM band
        l0 = land[:, 0, :]
        mean0 = np.nanmean(l0, axis=0)
        sem0 = np.nanstd(l0, axis=0, ddof=1) / np.sqrt(max(l0.shape[0], 1))
        ax.plot(x, mean0, color=colour, label=f"{name} (layer 1)")
        ax.fill_between(x, mean0 - sem0, mean0 + sem0, color=colour, alpha=0.2)
        # deeper layers: group means only, faded
        for l in range(1, min(n_layers, land.shape[1])):
            ax.plot(x, np.nanmean(land[:, l, :], axis=0), color=colour,
                    alpha=0.35, linewidth=1)
    _correlation_axis(ax)
    ax.set_ylabel("Landscape value $\\lambda$")
    ax.grid(True, alpha=0.3)


def plot_group_landscape(land_disease, land_control, di, n_layers, samplings,
                         out_path, title, disease_name, control_name):
    """Group-mean persistence landscape for one homology dimension (layer 1,
    the most prominent, drawn solid; deeper layers faded), PD vs control, with
    a +/- SEM band on layer 1, on the same correlation axis as the Betti
    curves. ``land_*`` are (n_subjects, n_channels, n_bins) for this
    dimension only (already sliced to that dim's channels); ``samplings`` is
    the (n_bins,) filtration grid of this dimension."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _draw_group_landscape(ax, land_disease, land_control, n_layers, samplings,
                          disease_name, control_name)
    ax.set_title(f"Group-mean persistence landscape (H{di})\n{title}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Cross-cycle survival: within-subject stride-to-stride topology
# --------------------------------------------------------------------------- #

def _group_cycle_items(items):
    """Group cycle-level items by (sub_id, task, kinematic, direction, group).

    Returns ``{key: [item indices in cycle order]}``.
    """
    groups = defaultdict(list)
    for i, it in enumerate(items):
        if it["level"] != "cycle":
            continue
        groups[(it["sub_id"], it["task"], it["kinematic"], it["direction"], it["group"])].append((it["cycle"], i))
    ordered = {}
    for key, lst in groups.items():
        lst.sort(key=lambda t: t[0])
        ordered[key] = [i for _, i in lst]
    return ordered


def cross_cycle_betti_counts(cycle_diagrams, homology_dimensions,
                             distance_values, t_index):
    """Betti number of each cycle's diagram at one fixed threshold index.
    Returns {k: array over cycles}."""
    d_at = distance_values[t_index]
    out = {k: [] for k in homology_dimensions}
    for diag in cycle_diagrams:
        b = betti_curve_from_diagram(diag, homology_dimensions, distance_values)
        for k in homology_dimensions:
            out[k].append(int(b[k][t_index]))
    return {k: np.array(v) for k, v in out.items()}, d_at


def cross_cycle_bottleneck(cycle_diagrams, homology_dimensions):
    """Consecutive-cycle bottleneck distances d(cycle_i, cycle_{i+1}).
    Returns the trace (length n_cycles-1) and its mean (a per-subject scalar of
    'topological stride-to-stride variability'). Needs >= 2 cycles."""
    if len(cycle_diagrams) < 2:
        return np.array([]), np.nan
    from gtda.diagrams import PairwiseDistance
    X = _stack_diagrams(list(cycle_diagrams), homology_dimensions)
    D = PairwiseDistance(metric="bottleneck").fit_transform(X)
    trace = np.array([D[i, i + 1] for i in range(D.shape[0] - 1)])
    return trace, float(np.mean(trace))


def plot_cross_cycle(betti_counts, d_at, bottleneck_trace, out_path, title,
                     homology_dimensions):
    """Two-panel per-subject figure: (top) Betti count per cycle at fixed t,
    (bottom) consecutive-cycle bottleneck distance."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=False)
    ax0, ax1 = axes
    for k in homology_dimensions:
        if k in betti_counts:
            ax0.plot(range(len(betti_counts[k])), betti_counts[k], marker="o",
                     color=DIM_COLORS.get(k), label=f"$b_{{{k}}}$")
    ax0.set_xlabel("gait cycle index")
    ax0.set_ylabel("Betti number")
    ax0.set_title(f"Feature count across cycles at $d={d_at:.2f}$ "
                  f"($|w|\\geq{1 - d_at:.2f}$)")
    ax0.legend(); ax0.grid(True, alpha=0.3)

    if bottleneck_trace.size:
        ax1.plot(range(1, len(bottleneck_trace) + 1), bottleneck_trace,
                 marker="s", color="tab:purple")
        ax1.axhline(np.mean(bottleneck_trace), color="gray", linestyle="--",
                    label=f"mean = {np.mean(bottleneck_trace):.3f}")
        ax1.legend()
    ax1.set_xlabel("consecutive cycle pair (i, i+1)")
    ax1.set_ylabel("bottleneck distance")
    ax1.set_title("Topological stride-to-stride variability")
    ax1.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Group comparison: per-subject features, distribution-aware tests
# --------------------------------------------------------------------------- #

def scalar_features_from_diagram(diagram, homology_dimensions):
    """Reduce one persistence diagram to interpretable scalars per dimension.

    Per homology dimension k returns:
        n_features     — number of (birth, death) points
        total_pers     — sum of lifetimes (death - birth)
        max_pers       — longest lifetime (0.0 if none)
        mean_pers      — mean lifetime (0.0 if none)
        entropy        — persistence entropy of the (normalised) lifetimes

    Essential/infinite classes are kept: their death has already been set to
    the infinity sentinel by FlagserPersistence, so their lifetime is large
    but finite and enters the sums like any other feature. This keeps the
    features comparable across subjects (all diagrams share the sentinel).

    Consequences for H0 (every kinectome graph ends connected, so there is
    exactly one essential H0 class with lifetime = ``TDA_INFINITY_SENTINEL``):

    - ``H0_max_pers`` always equals the sentinel and ``H0_n_features`` is the
      number of nodes (minus classes of zero lifetime), i.e. both are (near)
      constant across participants; constant features are not tested (see
      ``compare_feature``);
    - ``H0_total_pers``, ``H0_mean_pers`` and ``H0_entropy`` include the
      sentinel lifetime, so their values depend on the arbitrary choice of
      ``TDA_INFINITY_SENTINEL`` (for ``H0_total_pers`` it only adds the same
      constant to every participant, which leaves the group test unchanged).
    """
    births, deaths, dims = diagram[:, 0], diagram[:, 1], diagram[:, 2]
    feats = {}
    for k in homology_dimensions:
        mask = dims == k
        life = (deaths[mask] - births[mask])
        life = life[life > 0]  # drop zero-persistence / padding rows
        n = int(life.size)
        if n == 0:
            feats[f"H{k}_n_features"] = 0
            feats[f"H{k}_total_pers"] = 0.0
            feats[f"H{k}_max_pers"] = 0.0
            feats[f"H{k}_mean_pers"] = 0.0
            feats[f"H{k}_entropy"] = 0.0
            continue
        total = float(life.sum())
        p = life / total
        entropy = float(-np.sum(p * np.log(p))) if total > 0 else 0.0
        feats[f"H{k}_n_features"] = n
        feats[f"H{k}_total_pers"] = total
        feats[f"H{k}_max_pers"] = float(life.max())
        feats[f"H{k}_mean_pers"] = float(life.mean())
        feats[f"H{k}_entropy"] = entropy
    return feats


def _cohens_d(a, b):
    """Cohen's d with pooled SD (unbiased pooled variance). Positive => group
    a > group b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return np.nan
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if pooled <= 0:
        return 0.0
    return (a.mean() - b.mean()) / np.sqrt(pooled)


def _rank_biserial(a, b, u_stat):
    """Rank-biserial correlation from the Mann-Whitney U of group a vs b.

    ``u_stat`` is scipy's U for the first sample (number of pairs with
    a > b, ties counted half), so r = 2U/(na*nb) - 1; positive => group a
    tends to exceed group b (same direction as Cohen's d).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    if na == 0 or nb == 0:
        return np.nan
    return (2.0 * u_stat) / (na * nb) - 1.0


def compare_feature(disease_vals, control_vals, alpha_normality=0.05, remove_outliers=None):
    """Distribution-aware two-sample comparison of one feature.

    - A feature with the same value in every participant of both groups
      (zero variance before outlier removal) is not tested: ``test`` =
      ``'not_tested_constant'`` and ``p`` = NaN, so it stays out of any FDR
      family (``_fdr_bh`` ignores NaN).
    - Outliers removed within each group first (``remove_outliers``; None =
      ``REMOVE_OUTLIERS`` from config, with ``OUTLIER_IQR_K``).
    - Shapiro-Wilk normality on each group (needs n >= 3).
    - If both groups pass -> Welch's t-test + Cohen's d.
    - Otherwise           -> Mann-Whitney U + rank-biserial correlation.

    Effect direction is disease - control (positive => disease larger).
    Returns a dict of statistics.
    """
    from scipy import stats

    from config import OUTLIER_IQR_K, REMOVE_OUTLIERS
    if remove_outliers is None:
        remove_outliers = REMOVE_OUTLIERS

    d = np.asarray(disease_vals, float)
    d = d[~np.isnan(d)]
    c = np.asarray(control_vals, float)
    c = c[~np.isnan(c)]

    pooled = np.concatenate([d, c])
    if pooled.size and np.all(pooled == pooled[0]):
        return {
            "n_disease": int(d.size), "n_control": int(c.size),
            "n_outliers_disease": 0, "n_outliers_control": 0,
            "mean_disease": float(d.mean()) if d.size else np.nan,
            "mean_control": float(c.mean()) if c.size else np.nan,
            "median_disease": float(np.median(d)) if d.size else np.nan,
            "median_control": float(np.median(c)) if c.size else np.nan,
            "test": "not_tested_constant", "stat": np.nan, "p": np.nan,
            "effect_name": None, "effect": np.nan, "normal": None,
        }

    # Outliers within each group
    n_out_d = n_out_c = 0
    if remove_outliers:
        keep_d, keep_c = iqr_keep_mask(d, OUTLIER_IQR_K), iqr_keep_mask(c, OUTLIER_IQR_K)
        n_out_d, n_out_c = int((~keep_d).sum()), int((~keep_c).sum())
        d, c = d[keep_d], c[keep_c]

    res = {
        "n_disease": int(d.size), "n_control": int(c.size),
        "n_outliers_disease": n_out_d, "n_outliers_control": n_out_c,
        "mean_disease": float(d.mean()) if d.size else np.nan,
        "mean_control": float(c.mean()) if c.size else np.nan,
        "median_disease": float(np.median(d)) if d.size else np.nan,
        "median_control": float(np.median(c)) if c.size else np.nan,
        "test": None, "stat": np.nan, "p": np.nan,
        "effect_name": None, "effect": np.nan, "normal": None,
    }
    if d.size < 3 or c.size < 3:
        res["test"] = "insufficient_n"
        return res

    # Constant input breaks Shapiro; treat as non-normal.
    def _is_normal(x):
        if np.allclose(x, x[0]):
            return False
        try:
            return stats.shapiro(x).pvalue > alpha_normality
        except Exception:
            return False

    both_normal = _is_normal(d) and _is_normal(c)
    res["normal"] = bool(both_normal)

    if both_normal:
        t, p = stats.ttest_ind(d, c, equal_var=False)  # Welch
        res.update(test="welch_t", stat=float(t), p=float(p),
                   effect_name="cohens_d", effect=_cohens_d(d, c))
    else:
        u, p = stats.mannwhitneyu(d, c, alternative="two-sided")
        res.update(test="mann_whitney_u", stat=float(u), p=float(p),
                   effect_name="rank_biserial",
                   effect=_rank_biserial(d, c, u))
    return res


def _fdr_bh(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR (``statsmodels`` ``multipletests('fdr_bh')``).

    Returns (rejected, qvalues) aligned to the input. NaN p-values (e.g.
    constant features that were not tested) are passed through as NaN, are
    never rejected and are excluded from the family.
    """
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, float)
    q = np.full(p.shape, np.nan)
    rej = np.zeros(p.shape, bool)
    finite = ~np.isnan(p)
    if finite.any():
        rej[finite], q[finite], _, _ = multipletests(p[finite], alpha=alpha,
                                                     method="fdr_bh")
    return rej, q


def _mean_sem(mat):
    """Mean and standard error across participants (rows)."""
    mat = np.asarray(mat, float)
    mean = np.nanmean(mat, axis=0)
    n = np.sum(~np.isnan(mat), axis=0)
    sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return mean, sem


def _draw_group_betti(ax, betti_disease, betti_control, filter_thresholds, dim,
                      sig_mask, disease_name, control_name):
    """Group-mean Betti curve (mean +/- SEM) on the correlation-threshold axis."""
    for mat, name, colour in ((betti_disease, disease_name, "tab:red"),
                              (betti_control, control_name, "tab:blue")):
        if mat is None or len(mat) == 0:
            continue
        mean, sem = _mean_sem(mat)
        ax.plot(filter_thresholds, mean, marker="o", markersize=3, color=colour, label=name)
        ax.fill_between(filter_thresholds, mean - sem, mean + sem,
                        color=colour, alpha=0.2)

    if sig_mask is not None and np.any(sig_mask):
        ymax = ax.get_ylim()[1]
        ax.scatter(np.asarray(filter_thresholds)[sig_mask],
                   np.full(int(np.sum(sig_mask)), ymax * 0.98),
                   marker="*", color="black", s=60, zorder=5,
                   label="q < 0.05")
    _correlation_axis(ax)
    ax.set_ylabel(f"Betti number $b_{{{dim}}}$")
    ax.grid(True, alpha=0.3)


def plot_group_betti_curves(betti_disease, betti_control, filter_thresholds,
                            dim, out_path, title, sig_mask=None,
                            disease_name="Disease", control_name=CONTROL_GROUP):
    """Group-mean Betti curves (mean +/- SEM) for one homology dimension.
    ``betti_*`` are (n_subjects, n_thresholds) arrays. ``sig_mask`` (optional,
    length n_thresholds) marks thresholds with a significant group difference.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _draw_group_betti(ax, betti_disease, betti_control, filter_thresholds, dim,
                      sig_mask, disease_name, control_name)
    ax.set_title(f"Group-mean Betti curve $b_{{{dim}}}$\n{title}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_group_topology(betti_disease, betti_control, filter_thresholds, sig_mask,
                        land_disease, land_control, n_layers, samplings, dim,
                        out_path, title, disease_name, control_name):
    """Betti curve and persistence landscape of one homology dimension side
    by side: same task, same groups, same correlation axis (paper figure)."""
    fig, (ax_b, ax_l) = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    _draw_group_betti(ax_b, betti_disease, betti_control, filter_thresholds, dim,
                      sig_mask, disease_name, control_name)
    _draw_group_landscape(ax_l, land_disease, land_control, n_layers, samplings,
                          disease_name, control_name)
    ax_b.set_title(f"Betti curve $b_{{{dim}}}$", fontsize=11)
    ax_l.set_title(f"Persistence landscape H{dim}", fontsize=11)
    ax_b.legend(fontsize=8)
    ax_l.legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _subject_level_tests(task, kinematic, direction, dis_idx, ctl_idx, diagrams,
                         homology_dimensions, filter_thresholds, distance_values,
                         stats_dir, disease_name, control_name, pi_n_bins, n_perm,
                         cv_folds, pl_n_layers, pl_n_bins, seed, logreg_c, n_jobs):
    """Subject-level tests and figures of one (task, kinematic, direction)
    stratum: scalar features (FDR), group-mean Betti curves, persistence
    images (pixel-wise test + classifier) and persistence landscapes (L2
    permutation test). Returns the result rows (see ``run_group_comparison``).
    """
    out_rows = []

    # ---- scalar features per subject ----
    dis_feats = [scalar_features_from_diagram(diagrams[i], homology_dimensions)
                 for i in dis_idx]
    ctl_feats = [scalar_features_from_diagram(diagrams[i], homology_dimensions)
                 for i in ctl_idx]
    feature_names = list(dis_feats[0].keys())

    rows, pvals = [], []
    for fname in feature_names:
        dvals = [f[fname] for f in dis_feats]
        cvals = [f[fname] for f in ctl_feats]
        r = compare_feature(dvals, cvals)
        r.update(task=task, kinematic=kinematic, direction=direction,
                 feature=fname)
        rows.append(r)
        pvals.append(r["p"])

    # FDR across all features within this stratum.
    rejected, qvals = _fdr_bh(pvals)
    for r, q, rej in zip(rows, qvals, rejected):
        r["q_fdr"] = float(q) if not np.isnan(q) else np.nan
        # constant features are not tested and not part of the FDR family
        r["correction"] = "not_tested" if r["test"] == "not_tested_constant" else "fdr_bh"
        r["significant"] = bool(rej)
    out_rows.extend(rows)

    # ---- group-mean Betti curves per dimension ----
    betti_by_dim = {}   # kept for the combined Betti + landscape figure
    for k in homology_dimensions:
        b_dis = np.stack([
            betti_curve_from_diagram(diagrams[i], homology_dimensions,
                                     distance_values)[k]
            for i in dis_idx])
        b_ctl = np.stack([
            betti_curve_from_diagram(diagrams[i], homology_dimensions,
                                     distance_values)[k]
            for i in ctl_idx])

        # Pointwise test across thresholds + FDR over thresholds.
        pw_p = []
        for ti in range(len(filter_thresholds)):
            rr = compare_feature(b_dis[:, ti], b_ctl[:, ti])
            pw_p.append(rr["p"])
        _, pw_q = _fdr_bh(pw_p)
        sig_mask = np.array([(not np.isnan(q)) and q < 0.05 for q in pw_q])

        title = f"{task} | {kinematic} | {direction}"
        out_png = (stats_dir /
                   f"betti_group_{task}_{kinematic}_{direction}_H{k}.png")
        plot_group_betti_curves(
            b_dis, b_ctl, filter_thresholds, k, out_png, title,
            sig_mask=sig_mask, disease_name=disease_name,
            control_name=control_name)
        betti_by_dim[k] = (b_dis, b_ctl, sig_mask)

    # ---- persistence images: pixel-wise heatmap + classifier ----
    strat_title = f"{task} | {kinematic} | {direction}"
    try:
        dis_diags = [diagrams[i] for i in dis_idx]
        ctl_diags = [diagrams[i] for i in ctl_idx]

        # Pixel-wise test: one persistence-image fit on both groups together,
        # so all images share the same grid (giotto fits the grid to the data
        # of each call). The grid uses no group labels, so this is not a
        # leak for the test. The classifier below fits its own grid inside
        # every CV fold.
        all_diags = dis_diags + ctl_diags
        img_all, _, pi_samplings = persistence_images(
            all_diags, homology_dimensions, n_bins=pi_n_bins,
            return_samplings=True)
        n_d = len(dis_diags)
        img_dis, img_ctl = img_all[:n_d], img_all[n_d:]
        flat_all_labels = np.array([1] * n_d + [0] * len(ctl_diags))

        pixel_res = pi_pixelwise_difference(img_dis, img_ctl)
        plot_pi_difference(
            pixel_res, homology_dimensions,
            stats_dir / f"pi_diff_{task}_{kinematic}_{direction}.png",
            strat_title, samplings=pi_samplings)
        n_sig_pix = sum(int(pixel_res[di]["sig"].sum())
                        for di in range(len(homology_dimensions)))

        clf = pi_classifier_auc(all_diags, flat_all_labels, homology_dimensions,
                                pi_n_bins, n_splits=cv_folds, n_perm=n_perm,
                                seed=seed, C=logreg_c, n_jobs=n_jobs)
        out_rows.append({
            "task": task, "kinematic": kinematic, "direction": direction,
            "feature": "persistence_image_classifier_AUC",
            "test": "logreg_cv_permutation", "normal": None,
            "n_disease": n_d, "n_control": len(ctl_diags),
            "mean_disease": np.nan, "mean_control": np.nan,
            "median_disease": np.nan, "median_control": np.nan,
            "stat": clf["auc"], "p": clf["p_perm"],
            "q_fdr": np.nan,  # single test, not part of the feature FDR family
            "correction": "none",
            "significant": (not np.isnan(clf["p_perm"]))
                           and clf["p_perm"] < 0.05,
            "effect_name": "cv_AUC", "effect": clf["auc"],
        })
        print(f"  [{strat_title}] persistence image: "
              f"{n_sig_pix} pixel(s) FDR-sig; "
              f"classifier AUC={clf['auc']:.3f} "
              f"(perm p={clf['p_perm']}).")
    except Exception as e:  # keep the pipeline running on PI failure
        print(f"  [{strat_title}] persistence-image step skipped: {e}")

    # ---- persistence landscapes: group-mean figure + L2 perm test ----
    try:
        dis_diags = [diagrams[i] for i in dis_idx]
        ctl_diags = [diagrams[i] for i in ctl_idx]
        n_d = len(dis_diags)
        # One landscape fit on the pooled set -> shared sampling grid.
        land_all, samplings = persistence_landscapes(
            dis_diags + ctl_diags, homology_dimensions,
            n_layers=pl_n_layers, n_bins=pl_n_bins)
        land_dis, land_ctl = land_all[:n_d], land_all[n_d:]

        for di, k in enumerate(homology_dimensions):
            ch = _dim_channels(di, pl_n_layers)
            ld = land_dis[:, ch, :]
            lc = land_ctl[:, ch, :]
            perm = landscape_l2_permutation(ld, lc, n_perm=n_perm, seed=seed)
            plot_group_landscape(
                ld, lc, k, pl_n_layers, samplings[k],
                stats_dir / f"landscape_group_{task}_{kinematic}_{direction}_H{k}.png",
                strat_title, disease_name, control_name)
            b_dis, b_ctl, sig_mask = betti_by_dim[k]
            plot_group_topology(
                b_dis, b_ctl, filter_thresholds, sig_mask, ld, lc, pl_n_layers,
                samplings[k], k,
                stats_dir / f"topology_group_{task}_{kinematic}_{direction}_H{k}.png",
                strat_title, disease_name, control_name)
            out_rows.append({
                "task": task, "kinematic": kinematic, "direction": direction,
                "feature": f"H{k}_landscape_L2",
                "test": "landscape_l2_permutation", "normal": None,
                "n_disease": n_d, "n_control": len(ctl_diags),
                "mean_disease": np.nan, "mean_control": np.nan,
                "median_disease": np.nan, "median_control": np.nan,
                "stat": perm["l2"], "p": perm["p_perm"],
                "q_fdr": np.nan,  # single test, not part of the feature FDR family
                "correction": "none",
                "significant": (not np.isnan(perm["p_perm"]))
                               and perm["p_perm"] < 0.05,
                "effect_name": "landscape_L2", "effect": perm["l2"],
            })
            print(f"  [{strat_title}] H{k} landscape L2={perm['l2']:.4g} "
                  f"(perm p={perm['p_perm']}).")
    except Exception as e:
        print(f"  [{strat_title}] persistence-landscape step skipped: {e}")

    return out_rows


def run_group_comparison(items, diagrams, homology_dimensions,
                         filter_thresholds, distance_values, out_root,
                         disease_name, control_name, pi_n_bins, n_perm,
                         cv_folds, pl_n_layers, pl_n_bins, seed,
                         cross_cycle_scalars=None, logreg_c=1.0, n_jobs=1):
    """Group comparison of TDA features, per (task, kinematic, direction).

    Only subject-level items are used for the scalar/Betti/PI/landscape tests
    (cycles are not independent across subjects and must not be pooled).
    Comparison is run separately per (task, kinematic, direction) stratum so
    unlike graphs are never mixed. Per stratum with subject-level graphs of
    both groups it writes (``_subject_level_tests``):
      - scalar-feature statistics (into the combined CSV),
      - a group-mean Betti-curve figure per dimension,
      - a persistence-image difference heatmap (pixel-wise test, FDR) + a
        cross-validated classifier AUC (``logreg_c``) with a permutation
        p-value,
      - group-mean persistence landscapes + an L2 permutation test.

    ``cross_cycle_scalars`` (optional): dict
        {(task, kinematic, direction): {'disease': [means], 'control': [means]}}
        of per-subject mean consecutive-cycle bottleneck distances. When given,
        each stratum's topological stride-to-stride variability is added to the
        combined test table as feature 'cross_cycle_bottleneck_mean'. This
        test also runs without subject-level graphs (``TDA_LEVELS = ['cycle']``).

    ``n_jobs``: worker processes for the classifier permutations.
    """
    # Subject-level graphs, by stratum
    strata = defaultdict(list)  # (task, kinematic, direction) -> list of idx
    for i, it in enumerate(items):
        if it["level"] == "subject":
            strata[(it["task"], it["kinematic"], it["direction"])].append(i)

    all_keys = sorted(set(strata) | set(cross_cycle_scalars or {}))
    if not all_keys:
        print("\nNo subject-level graphs and no cross-cycle values — skipping "
              "the group comparison (cycle-level graphs are not pooled across subjects).")
        return

    stats_dir = out_root / "group_comparison"
    stats_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for (task, kinematic, direction) in all_keys:
        # Split subject-level indices by group.
        idxs = strata.get((task, kinematic, direction), [])
        dis_idx = [i for i in idxs if items[i]["group"] == disease_name]
        ctl_idx = [i for i in idxs if items[i]["group"] == control_name]
        if idxs and (not dis_idx or not ctl_idx):
            print(f"  [{task}/{kinematic}/{direction}] missing one group "
                  f"(disease={len(dis_idx)}, control={len(ctl_idx)}) — "
                  f"subject-level tests skipped.")

        if dis_idx and ctl_idx:
            all_rows.extend(_subject_level_tests(
                task, kinematic, direction, dis_idx, ctl_idx, diagrams,
                homology_dimensions, filter_thresholds, distance_values,
                stats_dir, disease_name, control_name, pi_n_bins, n_perm,
                cv_folds, pl_n_layers, pl_n_bins, seed, logreg_c, n_jobs))

        # ---- cross-cycle bottleneck variability rollup (if provided) ----
        if cross_cycle_scalars and (task, kinematic, direction) in cross_cycle_scalars:
            cc = cross_cycle_scalars[(task, kinematic, direction)]
            r = compare_feature(cc.get("disease", []), cc.get("control", []))
            r.update(task=task, kinematic=kinematic, direction=direction,
                     feature="cross_cycle_bottleneck_mean")
            # single test, not part of the feature FDR family
            r["q_fdr"] = np.nan
            r["correction"] = "none"
            r["significant"] = (not np.isnan(r["p"])) and r["p"] < 0.05
            all_rows.append(r)

    if not all_rows:
        print("\nGroup comparison produced no rows (no stratum had both groups).")
        return

    # ---- write the combined stats table (CSV + pickle) ----
    df = pd.DataFrame(all_rows)
    col_order = ["task", "kinematic", "direction", "feature", "test", "normal",
                 "n_disease", "n_control", "n_outliers_disease", "n_outliers_control",
                 "mean_disease", "mean_control",
                 "median_disease", "median_control", "stat", "p", "q_fdr",
                 "correction", "significant", "effect_name", "effect"]
    df = df[[c for c in col_order if c in df.columns]]
    csv_path = stats_dir / "tda_group_comparison.csv"
    pkl_path = stats_dir / "tda_group_comparison.pkl"
    df.to_csv(csv_path, index=False)
    df.to_pickle(pkl_path)

    sig_mask = df["significant"].astype(bool)
    fdr_mask = df["correction"] == "fdr_bh"
    n_const = int((df["test"] == "not_tested_constant").sum())
    print(f"\nGroup comparison written to {csv_path}")
    print(f"  {len(df) - n_const} test(s) across {len(all_keys)} stratum/strata: "
          f"{int((sig_mask & fdr_mask).sum())} significant scalar feature(s) after FDR, "
          f"{int((sig_mask & ~fdr_mask).sum())} significant single test(s) (uncorrected); "
          f"{n_const} constant feature(s) not tested.")
    for _, r in df[sig_mask].iterrows():
        q_txt = f"q={r['q_fdr']:.4g}" if r["correction"] == "fdr_bh" else "uncorrected"
        print(f"    * {r['task']}/{r['kinematic']}/{r['direction']} "
              f"{r['feature']}: {r['test']} p={r['p']:.4g} "
              f"{q_txt} {r['effect_name']}={r['effect']:.3f}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def tda_main(diagnosis, kinematics_list, task_names, tracking_systems, runs,
             pd_on, marker_list_affect, result_base_path, full,
             correlation_method):
    """Persistent homology of the kinectomes and group comparison (see module docstring).

    All TDA settings are read from ``config.py`` (``TDA_*``, ``N_JOBS``).
    Outputs go to ``result_base_path/tda/``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column(s) defining the clinical group (``DIAGNOSIS``).
    kinematics_list : list[str]
        Kinematic signal(s) (``KINEMATICS``; main.py checks it has one entry).
    task_names : list[str]
        Tasks to analyse (``TASK_NAMES``).
    tracking_systems : list[str]
        Tracking system(s) (``TRACKING_SYSTEMS``; one entry).
    runs : list[str]
        Medication condition (``RUN``; one entry). Participants in ``pd_on``
        are always loaded as ``'on'``, controls without a condition.
    pd_on : list[str]
        Clinical participants whose files lack the run token (``PD_ON``).
    marker_list_affect : list[str]
        Marker names in kinectome order (``MARKER_LIST_AFFECT``).
    result_base_path : str or Path
        Results folder (``RESULT_BASE_PATH``).
    full : bool
        Full (True) or directional (False) kinectomes (``FULL``).
    correlation_method : str
        Correlation method of the kinectomes (``CORRELATION``).
    """
    from config import (N_JOBS, TDA_CROSS_CYCLE_THRESHOLD, TDA_CV_FOLDS,
                        TDA_HOMOLOGY_DIMENSIONS, TDA_INFINITY_SENTINEL,
                        TDA_LANDSCAPE_BINS, TDA_LANDSCAPE_LAYERS, TDA_LEVELS,
                        TDA_LOGREG_C, TDA_N_PERMUTATIONS, TDA_PI_BINS,
                        TDA_RANDOM_SEED, TDA_THRESHOLD_START, TDA_THRESHOLD_STEP,
                        TDA_THRESHOLD_STOP)

    filter_thresholds = np.arange(TDA_THRESHOLD_START,
                                  TDA_THRESHOLD_STOP + 1e-9,
                                  TDA_THRESHOLD_STEP)
    distance_values = 1.0 - filter_thresholds

    out_root = Path(result_base_path) / "tda"
    out_root.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 64)
    print("TOPOLOGICAL DATA ANALYSIS (persistent homology)")
    print(f"Type: {'FULL' if full else 'DIRECTIONAL'} | levels: {TDA_LEVELS} | "
          f"dims: {TDA_HOMOLOGY_DIMENSIONS}")
    print(f"Thresholds t: {list(np.round(filter_thresholds, 3))}")
    print(f"Output: {out_root}")
    print("=" * 64)

    print("\nGathering kinectomes (matched groups, marker exclusion applied)...")
    items = _gather_matrices(diagnosis, kinematics_list, task_names,
                             tracking_systems, runs, pd_on, full,
                             correlation_method, marker_list_affect, TDA_LEVELS)
    if not items:
        print("No kinectomes found to analyse. Check KINECTOME_SAVE_PATH and TASK_NAMES.")
        return

    n_cycle = sum(1 for it in items if it['level'] == 'cycle')
    n_subject = sum(1 for it in items if it['level'] == 'subject')
    print(f"  {len(items)} graph(s) to analyse "
          f"({n_subject} subject-level, {n_cycle} cycle-level).")

    print("\nComputing persistence diagrams with FlagserPersistence "
          "(dense flag complexes can be slow)...")
    matrices = [it['matrix'] for it in items]
    diagrams = compute_persistence_diagrams(matrices, TDA_HOMOLOGY_DIMENSIONS,
                                            TDA_INFINITY_SENTINEL)

    progress = tqdm(list(zip(items, diagrams)), desc="Plotting", unit="graph")
    for it, diagram in progress:
        progress.set_description(f"Plotting {it['stem']}")
        out_dir = out_root / it['subdir']
        out_dir.mkdir(parents=True, exist_ok=True)
        betti = betti_curve_from_diagram(diagram, TDA_HOMOLOGY_DIMENSIONS, distance_values)
        plot_betti_curves(betti, filter_thresholds,
                          out_dir / f"{it['stem']}_betti_curve.png", it['stem'])
        plot_persistence_diagrams(diagram, TDA_HOMOLOGY_DIMENSIONS,
                                  TDA_INFINITY_SENTINEL,
                                  out_dir / f"{it['stem']}_persistence_diagram.png",
                                  it['stem'])
        plot_barcode(diagram, TDA_HOMOLOGY_DIMENSIONS, TDA_INFINITY_SENTINEL,
                     out_dir / f"{it['stem']}_barcode.png", it['stem'])

    print(f"\nPer-graph plots saved under {out_root}")
    print("  subject-level: one diagram per subject (intra-subject topology).")
    print("  cycle-level:   one diagram per gait cycle (inter-cycle topology).")

    disease_name = clinical_group_name(diagnosis)
    control_name = CONTROL_GROUP

    # -------------------------------------------------------------------- #
    # Cross-cycle survival (within-subject stride-to-stride topology).
    # Per subject: Betti-count-per-cycle strip at a fixed threshold + the
    # consecutive-cycle bottleneck-distance trace. The mean bottleneck
    # distance is a per-subject scalar ("topological gait variability") that
    # is rolled up into the group comparison below. Needs cycle-level data.
    # -------------------------------------------------------------------- #
    cross_cycle_scalars = None
    cyc_groups = _group_cycle_items(items)
    if cyc_groups:
        # Threshold for the count strip: the one closest to TDA_CROSS_CYCLE_THRESHOLD
        t_index = int(np.argmin(np.abs(filter_thresholds - TDA_CROSS_CYCLE_THRESHOLD)))
        cc_dir = out_root / "cross_cycle"
        cc_dir.mkdir(parents=True, exist_ok=True)
        cross_cycle_scalars = defaultdict(lambda: {"disease": [], "control": []})

        print("\n" + "=" * 64)
        print("CROSS-CYCLE SURVIVAL (within-subject, stride-to-stride)")
        print(f"  fixed threshold for count strip: t="
              f"{filter_thresholds[t_index]:.3f}")
        print("=" * 64)

        cc_progress = tqdm(sorted(cyc_groups.items()),
                           desc="Cross-cycle", unit="subject")
        for (sub, task, kin, direction, group), idx_list in cc_progress:
            cyc_diags = [diagrams[i] for i in idx_list]
            if len(cyc_diags) < 2:
                continue
            counts, d_at = cross_cycle_betti_counts(
                cyc_diags, TDA_HOMOLOGY_DIMENSIONS, distance_values, t_index)
            trace, mean_bn = cross_cycle_bottleneck(
                cyc_diags, TDA_HOMOLOGY_DIMENSIONS)

            title = f"{sub} | {task} | {kin} | {direction} ({group})"
            plot_cross_cycle(
                counts, d_at, trace,
                cc_dir / f"{sub}_{task}_{kin}_{direction}_crosscycle.png",
                title, TDA_HOMOLOGY_DIMENSIONS)

            key = (task, kin, direction)
            bucket = "disease" if group == disease_name else "control"
            if not np.isnan(mean_bn):
                cross_cycle_scalars[key][bucket].append(mean_bn)

        cross_cycle_scalars = {k: v for k, v in cross_cycle_scalars.items()}
        print(f"  per-subject cross-cycle plots saved under {cc_dir}")

    # -------------------------------------------------------------------- #
    # Group comparison: subject-level scalar features + group-mean Betti
    # curves + persistence-image heatmap/classifier + landscapes (needs the
    # 'subject' level), and the cross-cycle variability test (needs the
    # 'cycle' level; also runs with TDA_LEVELS = ['cycle'] only).
    # -------------------------------------------------------------------- #
    print("\n" + "=" * 64)
    print("GROUP COMPARISON (distribution-aware)")
    print("  normal (Shapiro) -> Welch t-test + Cohen's d")
    print("  non-normal       -> Mann-Whitney U + rank-biserial r")
    print("  FDR: Benjamini-Hochberg within each task/kinematic/direction")
    print("=" * 64)
    run_group_comparison(
        items, diagrams, TDA_HOMOLOGY_DIMENSIONS, filter_thresholds,
        distance_values, out_root, disease_name, control_name,
        pi_n_bins=TDA_PI_BINS, n_perm=TDA_N_PERMUTATIONS, cv_folds=TDA_CV_FOLDS,
        pl_n_layers=TDA_LANDSCAPE_LAYERS, pl_n_bins=TDA_LANDSCAPE_BINS,
        seed=TDA_RANDOM_SEED, cross_cycle_scalars=cross_cycle_scalars,
        logreg_c=TDA_LOGREG_C, n_jobs=N_JOBS,
    )

# =============================================================================
# Topological fingerprinting: can a subject's barcode be classified PD/control,
# and does discriminability vary across walking conditions?
# =============================================================================
# Two SEPARATE questions (kept apart deliberately):
#   (A) GROUP DISCRIMINABILITY - leave-one-out cross-validated classification of
#       PD vs control, per task. Held-out only: a subject is never in its own
#       training set, so the hit-rate means "unseen person classified correctly".
#       Reported per class, next to the majority-class baseline (~chance), so a
#       lazy "always predict PD" model cannot look like a fingerprint.
#   (B) INDIVIDUAL IDENTIFIABILITY - split each subject's gait cycles in half,
#       build a diagram from each half, and check whether a person's probe half
#       matches their own target half better than anyone else's (nearest
#       neighbour). Above-chance identification = a genuine personal fingerprint.
# Features: persistence images (+ optional scalar summaries) from the diagrams.
# Runs raw AND normalised (largest off-diagonal |r| scaled to 1, see
# _normalise_matrix) so that discrimination cannot be attributed to the overall
# coupling strength / speed alone.

def _normalise_matrix(M):
    """Divide a correlation matrix by its largest off-diagonal |r|.

    "Normalised" in the fingerprinting means: every value of the matrix is
    divided by ``m = max |M[i, j]|`` over the off-diagonal entries (i != j)
    of that matrix, so the strongest coupling becomes |w| = 1 and all
    off-diagonal values stay in [-1, 1] (distances ``1 - |w|`` stay in
    [0, 1]). The sign and the rank order of the edges are unchanged, so the
    filtration adds the edges in the same order as for the raw matrix; the
    edge filtration values become ``d_norm = 1 - (1 - d_raw) / m`` (the
    strongest edge enters at d = 0; vertices stay at d = 0). This removes
    the overall coupling level of the participant (a global scale factor)
    and keeps the relative structure. The diagonal is ignored later
    (distance 0). A matrix with m = 0 (or only NaN off the diagonal) is
    returned unchanged.
    """
    M = np.asarray(M, float)
    off = ~np.eye(M.shape[0], dtype=bool)
    vals = np.abs(M[off])
    m = np.nanmax(vals) if np.any(~np.isnan(vals)) else np.nan
    return M / m if np.isfinite(m) and m > 0 else M


def _scalar_feature_matrix(diagrams, homology_dimensions):
    """(n_samples, n_scalars) matrix of ``scalar_features_from_diagram``
    (columns in sorted feature-name order)."""
    rows = []
    for dgm in diagrams:
        f = scalar_features_from_diagram(dgm, homology_dimensions)
        rows.append([f[k] for k in sorted(f)])
    return np.asarray(rows, float)


def _fingerprint_features(diagrams, homology_dimensions, n_bins, use_scalars):
    """Diagrams -> (n_samples, n_features) matrix: persistence images (+scalars),
    with the image grid fitted on all given diagrams (used for the split-half
    identification, which fits no model)."""
    _, flat = persistence_images(diagrams, homology_dimensions, n_bins=n_bins)
    if not use_scalars:
        return flat
    return np.hstack([flat, _scalar_feature_matrix(diagrams, homology_dimensions)])


def _loo_splits(diagrams, homology_dimensions, n_bins, use_scalars):
    """Standardised features of every leave-one-out split.

    For held-out participant i, the persistence-image grid and the
    standardisation are fitted on the other participants only. The features
    do not depend on the labels, so they are computed once and reused for
    every label permutation.

    Returns
    -------
    list[tuple]
        Per participant i: ``(train_idx, Z_train, z_test)``.
    """
    from sklearn.preprocessing import StandardScaler

    pi_features = _FoldPersistenceImages(diagrams, homology_dimensions, n_bins)
    scalars = (_scalar_feature_matrix(diagrams, homology_dimensions)
               if use_scalars else None)
    n = len(diagrams)
    splits = []
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        F = pi_features.features(tr)
        if scalars is not None:
            F = np.hstack([F, scalars])
        scaler = StandardScaler().fit(F[tr])
        splits.append((tr, scaler.transform(F[tr]), scaler.transform(F[[i]])))
    return splits


def _loo_predict(splits, y, C, seed):
    """Leave-one-out predictions of a logistic regression (regularisation
    ``C``) on the precomputed splits of ``_loo_splits``; aligned with ``y``."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y)
    preds = np.empty(len(y), dtype=object)
    for i, (tr, Z_tr, z_te) in enumerate(splits):
        if len(np.unique(y[tr])) < 2:
            preds[i] = y[tr][0]
            continue
        clf = LogisticRegression(max_iter=5000, C=C, class_weight='balanced',
                                 random_state=seed)
        clf.fit(Z_tr, y[tr])
        preds[i] = clf.predict(z_te)[0]
    return preds


def _balanced_accuracy(y, preds, classes):
    """Mean over ``classes`` of the share of correct predictions."""
    accs = []
    for cl in classes:
        m = y == cl
        accs.append(float(np.mean(preds[m] == cl)) if m.any() else np.nan)
    return float(np.nanmean(accs))


def _loo_permutation_p(splits, y, classes, observed, n_perm, C, seed, n_jobs=1):
    """Label-permutation p-value of the leave-one-out balanced accuracy.

    The labels are shuffled ``n_perm`` times (seeded with ``seed``) and the
    whole leave-one-out classification is repeated; p = (#{null >= observed}
    + 1) / (n_perm + 1). Returns (p, null mean); NaN for ``n_perm`` = 0.
    """
    from joblib import Parallel, delayed

    if n_perm <= 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(y) for _ in range(n_perm)]
    null_preds = Parallel(n_jobs=n_jobs)(
        delayed(_loo_predict)(splits, yp, C, seed) for yp in perms)
    null = np.array([_balanced_accuracy(yp, pp, classes)
                     for yp, pp in zip(perms, null_preds)])
    p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return float(p), float(np.mean(null))


def _identify_accuracy(feats_a, feats_b):
    """Nearest-neighbour identification: does subject i's half-A match their own
    half-B better than anyone else's? Returns (accuracy, n).

    ``feats_a`` and ``feats_b`` must be on the same feature grid and scale
    (see ``tda_fingerprint_main``).
    """
    A = np.asarray(feats_a, float)
    B = np.asarray(feats_b, float)
    if A.shape[0] < 2:
        return float('nan'), A.shape[0]
    # correlation distance between feature vectors
    def _corr_dist(u, V):
        u = u - u.mean(); un = np.linalg.norm(u)
        Vc = V - V.mean(axis=1, keepdims=True)
        Vn = np.linalg.norm(Vc, axis=1)
        denom = (un * Vn)
        r = np.where(denom > 0, (Vc @ u) / np.where(denom > 0, denom, 1), 0.0)
        return 1.0 - r
    hits = 0
    for i in range(A.shape[0]):
        d = _corr_dist(A[i], B)
        if int(np.argmin(d)) == i:
            hits += 1
    return hits / A.shape[0], A.shape[0]


def _fp_load_subjects(diagnosis, task, kinematics_list, tracking_systems, runs,
                      pd_on, full, correlation_method, marker_list_affect):
    """Load subject-level kinectomes for one task, keeping sub_id, group and the
    per-cycle matrices (needed for the split-half identification test).

    Returns list of dicts: {sub_id, group, mean_corr, cycles} where mean_corr and
    cycles are CORRELATION matrices (not distances); conversion happens later so
    normalisation can be applied first. Directional kinectomes keep their
    (n, n, 3) shape; the directions are split in ``tda_fingerprint_main``.
    """
    from config import KINECTOME_SAVE_PATH, EXCLUDE_MARKERS_BY_TASK

    task_disease_ids, task_control_ids = get_matched_groups_for_task(diagnosis, [task])
    disease = list(task_disease_ids.get(task, []))
    control = list(task_control_ids.get(task, []))
    pk_name = clinical_group_name(diagnosis)

    exclude = EXCLUDE_MARKERS_BY_TASK.get(task, [])

    # main.py checks that KINEMATICS, TRACKING_SYSTEMS and RUN have one entry
    kinem = kinematics_list[0] if isinstance(kinematics_list, (list, tuple)) else kinematics_list
    tracksys = tracking_systems[0] if isinstance(tracking_systems, (list, tuple)) else tracking_systems
    run = runs[0] if isinstance(runs, (list, tuple)) else runs

    out = []
    for sub_id in disease + control:
        group = pk_name if sub_id in disease else CONTROL_GROUP
        sub_run = run_for_subject(sub_id, run, disease, pd_on)
        kinectomes = load_kinectomes(KINECTOME_SAVE_PATH, sub_id, task, tracksys,
                                     sub_run, kinem, full, correlation_method)
        if not kinectomes:
            continue
        if exclude:
            # Every kinectome is reduced with the ORIGINAL marker list
            kinectomes = [exclude_markers_from_kinectome(k, marker_list_affect, exclude)[0]
                          for k in kinectomes]
        cycles = [np.asarray(k, float) for k in kinectomes]
        out.append({'sub_id': sub_id, 'group': group,
                    'mean_corr': np.nanmean(np.stack(cycles, axis=0), axis=0),
                    'cycles': cycles})
    return out


def tda_fingerprint_main(diagnosis, kinematics_list, task_names, tracking_systems,
                         runs, pd_on, marker_list_affect,
                         result_base_path, full, correlation_method):
    """Topological fingerprinting per task (see module docstring).

    All settings are read from ``config.py`` (``TDA_HOMOLOGY_DIMENSIONS``,
    ``TDA_INFINITY_SENTINEL``, ``TDA_RANDOM_SEED``, ``TDA_FP_*`` and
    ``N_JOBS``). Only the FIRST entry of ``kinematics_list``,
    ``tracking_systems`` and ``runs`` is used (main.py checks that each has
    exactly one). Outputs go to ``result_base_path/tda/fingerprint/``:
    ``fingerprint_summary.csv`` (balanced accuracy, majority baseline and
    label-permutation p-value ``p_perm`` per task / direction / mode),
    ``fingerprint_predictions_<...>.csv`` and
    ``fingerprint_identification.csv``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column(s) defining the clinical group (``DIAGNOSIS``).
    kinematics_list : list[str]
        Kinematic signal(s) (``KINEMATICS``; main.py checks it has one entry).
    task_names : list[str]
        Tasks to analyse (``TASK_NAMES``).
    tracking_systems : list[str]
        Tracking system(s) (``TRACKING_SYSTEMS``; one entry).
    runs : list[str]
        Medication condition (``RUN``; one entry). Participants in ``pd_on``
        are always loaded as ``'on'``, controls without a condition.
    pd_on : list[str]
        Clinical participants whose files lack the run token (``PD_ON``).
    marker_list_affect : list[str]
        Marker names in kinectome order (``MARKER_LIST_AFFECT``).
    result_base_path : str or Path
        Results folder (``RESULT_BASE_PATH``).
    full : bool
        Full (True) or directional (False) kinectomes (``FULL``).
    correlation_method : str
        Correlation method of the kinectomes (``CORRELATION``).
    """
    from config import (N_JOBS, TDA_FP_IDENTIFY, TDA_FP_LOGREG_C, TDA_FP_MIN_CYCLES,
                        TDA_FP_MIN_IDENTIFY_SUBJECTS, TDA_FP_MIN_SUBJECTS,
                        TDA_FP_N_PERMUTATIONS, TDA_FP_NORMALIZE_MODES,
                        TDA_FP_PI_BINS, TDA_FP_USE_SCALARS,
                        TDA_HOMOLOGY_DIMENSIONS, TDA_INFINITY_SENTINEL,
                        TDA_RANDOM_SEED)

    hom = tuple(TDA_HOMOLOGY_DIMENSIONS)
    out_dir = Path(result_base_path) / "tda" / "fingerprint"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("TDA FINGERPRINTING - group classification + individual identification")
    print(f"tasks: {list(task_names)} | dims: {hom} | PI bins: {TDA_FP_PI_BINS}")
    print("=" * 70)

    # Full kinectomes: one graph per participant. Directional kinectomes: each
    # direction (AP, ML, V) is analysed separately, as in the rest of the pipeline.
    directions = ['full'] if full else ['AP', 'ML', 'V']

    def _dir(M, di):
        """The 2D matrix of one direction (the matrix itself for full kinectomes)."""
        return M if full else M[:, :, di]

    summary_rows, ident_rows = [], []
    for normalize in TDA_FP_NORMALIZE_MODES:
        for task in task_names:
            subs_data = _fp_load_subjects(diagnosis, task, kinematics_list,
                                          tracking_systems, runs, pd_on, full,
                                          correlation_method, marker_list_affect)
            if len(subs_data) < TDA_FP_MIN_SUBJECTS:
                print(f"\n  [{task}] normalize={normalize}: only {len(subs_data)} participants with "
                      f"{'full' if full else 'directional'} '{correlation_method}' kinectomes "
                      f"(need {TDA_FP_MIN_SUBJECTS}) - skipped. Compute them in Step 1 if needed.")
                continue

            labels = np.array([d['group'] for d in subs_data])
            subs = [d['sub_id'] for d in subs_data]
            if len(set(labels)) < 2:
                print(f"\n  [{task}]: only one group present - skipped.")
                continue

            for di, direction in enumerate(directions):
                mats = [(_normalise_matrix(_dir(d['mean_corr'], di)) if normalize
                         else _dir(d['mean_corr'], di)) for d in subs_data]

                dgms = compute_persistence_diagrams(
                    [weights_to_distance(M) for M in mats], hom, TDA_INFINITY_SENTINEL)
                # Image grid + standardisation fitted inside every LOO split
                splits = _loo_splits(dgms, hom, TDA_FP_PI_BINS, TDA_FP_USE_SCALARS)
                preds = _loo_predict(splits, labels, C=TDA_FP_LOGREG_C, seed=TDA_RANDOM_SEED)
                classes = sorted(set(labels))
                dir_tag = "" if full else f"_{direction}"
                tag = f"{task}{dir_tag}_{'norm' if normalize else 'raw'}"
                print(f"\n  [{task}{'' if full else ' ' + direction}] normalize={normalize}  "
                      f"(leave-one-out, held-out only)")
                per_class = {}
                for cl in classes:
                    m = labels == cl
                    hit = int(np.sum(preds[m] == cl))
                    n = int(m.sum())
                    per_class[cl] = (hit, n)
                    print(f"      {cl:>10}: {hit}/{n} correct ({100*hit/n:.0f}%)")
                baseline = max(float(np.mean(labels == cl)) for cl in classes)
                bal = _balanced_accuracy(labels, preds, classes)
                p_perm, null_mean = _loo_permutation_p(
                    splits, labels, classes, bal, TDA_FP_N_PERMUTATIONS,
                    C=TDA_FP_LOGREG_C, seed=TDA_RANDOM_SEED, n_jobs=N_JOBS)
                print(f"      balanced accuracy = {bal:.2f} | majority-class baseline "
                      f"= {baseline:.2f} (chance ~0.50 balanced) | label-permutation "
                      f"p = {p_perm:.4f} ({TDA_FP_N_PERMUTATIONS} permutations, "
                      f"null mean = {null_mean:.2f})")
                pd.DataFrame({'subject': subs, 'true': labels, 'predicted': preds}
                             ).to_csv(out_dir / f"fingerprint_predictions_{tag}.csv", index=False)
                row = {'task': task, 'direction': direction, 'normalize': normalize,
                       'n': len(labels), 'balanced_accuracy': bal, 'majority_baseline': baseline,
                       'p_perm': p_perm, 'n_permutations': TDA_FP_N_PERMUTATIONS,
                       'null_mean_balanced_accuracy': null_mean}
                for cl in classes:
                    row[f"{cl}_correct"] = per_class[cl][0]
                    row[f"{cl}_n"] = per_class[cl][1]
                summary_rows.append(row)

                # ---- (B) individual identifiability: split cycles in half ----
                if TDA_FP_IDENTIFY:
                    fa, fb, id_subs = [], [], []
                    for d in subs_data:
                        cyc = [_dir(c, di) for c in d['cycles']]
                        if len(cyc) < TDA_FP_MIN_CYCLES:
                            continue
                        half = len(cyc) // 2
                        A = np.nanmean(np.stack(cyc[:half]), axis=0)
                        B = np.nanmean(np.stack(cyc[half:2 * half]), axis=0)
                        if normalize:
                            A, B = _normalise_matrix(A), _normalise_matrix(B)
                        fa.append(A); fb.append(B); id_subs.append(d['sub_id'])
                    if len(id_subs) >= TDA_FP_MIN_IDENTIFY_SUBJECTS:
                        da = compute_persistence_diagrams(
                            [weights_to_distance(M) for M in fa], hom, TDA_INFINITY_SENTINEL)
                        db = compute_persistence_diagrams(
                            [weights_to_distance(M) for M in fb], hom, TDA_INFINITY_SENTINEL)
                        # Features of both halves from ONE persistence-image fit, so
                        # every pixel covers the same birth/persistence range in A and B
                        Xab = _fingerprint_features(da + db, hom, TDA_FP_PI_BINS, TDA_FP_USE_SCALARS)
                        # Standardise each feature so pixels and scalar summaries
                        # contribute on the same scale to the correlation distance
                        mu, sd = Xab.mean(axis=0), Xab.std(axis=0)
                        sd[sd == 0] = 1.0
                        Xab = (Xab - mu) / sd
                        Xa, Xb = Xab[:len(id_subs)], Xab[len(id_subs):]
                        acc, n = _identify_accuracy(Xa, Xb)
                        print(f"      identification: {acc*100:.0f}% ({int(round(acc*n))}/{n}) "
                              f"matched to themselves | chance = {100/n:.0f}%")
                        ident_rows.append({'task': task, 'direction': direction,
                                           'normalize': normalize, 'n_subjects': n,
                                           'identification_accuracy': acc, 'chance': 1.0 / n})
                    else:
                        print(f"      identification: fewer than {TDA_FP_MIN_IDENTIFY_SUBJECTS} subjects "
                              f"with >= {TDA_FP_MIN_CYCLES} cycles - skipped.")

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        df.to_csv(out_dir / "fingerprint_summary.csv", index=False)
        print("\n  === group classification across conditions ===")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if ident_rows:
        pd.DataFrame(ident_rows).to_csv(out_dir / "fingerprint_identification.csv", index=False)
    print(f"\n  saved to: {out_dir}")
    print("=" * 70 + "\n")