"""
data_loader.py — Gait events and kinectome loading.
====================================================

- ``detect_gait_events_from_data``: gait events from raw motion data.
- ``parse_kinectome_filename`` / ``load_kinectomes``: find and load saved
  kinectomes of one subject/task.
- ``exclude_markers_from_kinectome``: drop markers from a kinectome
  (analysis-time marker exclusion).
- ``expand_marker_list``: per-direction marker labels for full kinectomes.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils.detect_gait_events import detect_events_from_dataframe


def detect_gait_events_from_data(data: pd.DataFrame, fs: float) -> pd.DataFrame:
    """Detect gait events from raw motion capture data (Bonci et al. 2022).

    Initial contacts (ICs) are detected from the heel marker trajectories
    relative to the pelvis, along the walking direction. Settings from
    ``config.py``: ``TRIM_MODE`` ("cone" = gate with the walkway cone markers
    ``start_1/2``, ``end_1/2``), ``EVENT_FILTER_HZ``, ``POSITION_UNITS``,
    ``HEEL_MARKERS``, ``PSIS_MARKERS``, ``PELVIS_MARKERS``.

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data for one subject/task/run
        (``<marker>_POS_<x|y|z>`` columns).
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    pd.DataFrame
        BIDS-style events table with columns ``onset``, ``duration`` and
        ``event_type``. ``onset`` values are 0-based frame indices into
        ``data``. ``event_type`` values: ``'start'``, ``'stop'``,
        ``'initial_contact_left'``, ``'initial_contact_right'``.

    Raises
    ------
    KeyError
        If ``TRIM_MODE="cone"`` and the cone marker columns are missing.
    ValueError
        If no heel crosses the start line, or no pelvis marker is available.
    """
    from config import (EVENT_FILTER_HZ, HEEL_MARKERS, PELVIS_MARKERS, POSITION_UNITS,
                        PSIS_MARKERS, TRIM_MODE)
    results, frame_start, frame_end = detect_events_from_dataframe(
        data, fs=fs, fc=EVENT_FILTER_HZ, mm_to_m=(POSITION_UNITS == "mm"),
        use_cones=(TRIM_MODE == "cone"), heel_markers=HEEL_MARKERS,
        psis_markers=PSIS_MARKERS, pelvis_markers=PELVIS_MARKERS,
    )

    rows = [
        {'onset': frame_start, 'duration': 0, 'event_type': 'start'},
        {'onset': frame_end,   'duration': 0, 'event_type': 'stop'},
    ]
    for side in ['left', 'right']:
        if side not in results:
            continue
        label = f'initial_contact_{side}'
        for idx in results[side]['IC']:
            rows.append({'onset': int(idx), 'duration': 0, 'event_type': label})

    events_df = (pd.DataFrame(rows)
                 .sort_values('onset')
                 .reset_index(drop=True))

    return events_df


_KINECTOME_FILE_RE = re.compile(
    r'^sub-(?P<sub>[^_]+)_task-(?P<task>[^_]+)(?:_run-(?P<run>[^_]+))?'
    r'_tracksys-(?P<tracksys>[^_]+)_(?P<kinematics>[^_]+)'
    r'_kinct(?P<start>\d+)-(?P<end>\d+)_(?P<method>time_lag|[^_]+?)(?P<full>_full)?\.npy$'
)


def parse_kinectome_filename(filename):
    """Parse a kinectome file name written by Step 1.

    Format: ``sub-<id>_task-<task>[_run-<run>]_tracksys-<sys>_<kinematics>
    _kinct<start>-<end>_<method>[_full].npy``, where ``<method>`` is
    ``pears``, ``cross``, ``dcor`` or ``time_lag`` (lag matrices of ``cross``).

    Returns
    -------
    dict or None
        Keys ``sub``, ``task``, ``run`` (None if absent), ``tracksys``,
        ``kinematics``, ``start``, ``end``, ``method``, ``full`` (bool) and
        ``kind`` (``'corr'`` or ``'lag'``); None if the name does not match.
    """
    m = _KINECTOME_FILE_RE.match(filename)
    if m is None:
        return None
    info = m.groupdict()
    info['start'] = int(info['start'])
    info['end'] = int(info['end'])
    info['full'] = info['full'] is not None
    info['kind'] = 'lag' if info['method'] == 'time_lag' else 'corr'
    return info


def load_kinectomes(kinectome_dir, sub_id, task_name, tracksys, run, kinematics,
                    full, correlation_method):
    """Load the saved kinectomes of one subject/task, sorted by gait cycle onset.

    File names are matched exactly on every entity (task, run, tracking
    system, kinematics, correlation method, full/directional).

    Parameters
    ----------
    kinectome_dir : str or Path
        Kinectome folder (``KINECTOME_SAVE_PATH``), containing one
        ``sub-<id>/`` folder per subject with the ``.npy`` files.
    sub_id : str
        Subject identifier (e.g. ``'pp065'``).
    task_name : str
        Task name (e.g. ``'walkStroop'``).
    tracksys : str
        Tracking system (e.g. ``'omc'``).
    run : str or None
        Medication condition (``'on'``/``'off'``), or ``None`` for subjects
        without one (controls). If no file with the requested condition
        exists, files without a run token are used; for ``run=None``, files
        with any run token are used if none without exists.
    kinematics : str
        Kinematic signal (e.g. ``'acc'``).
    full : bool
        Whether to load full (combined-direction) kinectomes.
    correlation_method : str
        Correlation method used to build the kinectomes (e.g. ``'pears'``).

    Returns
    -------
    list[np.ndarray] or None
        Kinectome arrays sorted by gait cycle onset, or None if no matching
        files are found.
    """
    sub_dir = Path(kinectome_dir) / f'sub-{sub_id}'
    if not sub_dir.exists():
        return None

    candidates = []
    for f in sub_dir.iterdir():
        info = parse_kinectome_filename(f.name)
        if (info is not None and info['kind'] == 'corr' and info['sub'] == sub_id
                and info['task'] == task_name and info['tracksys'] == tracksys
                and info['kinematics'] == kinematics and info['method'] == correlation_method
                and info['full'] == bool(full)):
            candidates.append((info, f))

    if run:
        selected = [c for c in candidates if c[0]['run'] == run]
        if not selected:
            selected = [c for c in candidates if c[0]['run'] is None]
    else:
        selected = [c for c in candidates if c[0]['run'] is None]
        if not selected:
            selected = candidates

    if not selected:
        return None

    selected.sort(key=lambda c: (c[0]['start'], c[0]['end']))
    return [np.load(f) for _, f in selected]


def extract_onset_indices(filename):
    """Extract the gait cycle bounds ``(start, end)`` from a kinectome file
    name (``...kinct<start>-<end>...``), or ``(None, None)``."""
    match = re.search(r'kinct(\d+)-(\d+)', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


def exclude_markers_from_kinectome(kinectome: np.ndarray, marker_list: list,
                                    exclude: list) -> tuple:
    """Remove markers from a kinectome matrix.

    Works for directional kinectomes (``(n, n, 3)``) and for full kinectomes
    (``(3n, 3n)``, marker-major with AP/ML/V per marker). For a full
    kinectome, ``marker_list`` may hold either the ``n`` marker names (each
    marker's three rows are removed together) or the ``3n`` per-direction
    labels.

    The function never modifies its inputs. When reducing several kinectomes,
    always pass the ORIGINAL ``marker_list``, not the list returned for the
    previous kinectome.

    Parameters
    ----------
    kinectome : np.ndarray
        Kinectome matrix.
    marker_list : list[str]
        Marker labels of the rows/columns (see above).
    exclude : list[str]
        Labels to remove (same naming as ``marker_list``).

    Returns
    -------
    kinectome_reduced : np.ndarray
    marker_list_reduced : list[str]
        ``marker_list`` without the excluded labels (same naming as the input).
    """
    n = kinectome.shape[0]
    marker_list = list(marker_list)
    keep = [i for i, m in enumerate(marker_list) if m not in exclude]
    marker_list_reduced = [marker_list[i] for i in keep]

    if n == len(marker_list):
        keep_idx = keep
    elif n == 3 * len(marker_list) and kinectome.ndim == 2:
        keep_idx = [3 * i + d for i in keep for d in range(3)]
    else:
        raise ValueError(f"Kinectome of shape {kinectome.shape} does not match "
                         f"{len(marker_list)} marker labels.")

    if kinectome.ndim == 2:
        kinectome_reduced = kinectome[np.ix_(keep_idx, keep_idx)]
    else:
        kinectome_reduced = kinectome[np.ix_(keep_idx, keep_idx, list(range(kinectome.shape[2])))]
    return kinectome_reduced, marker_list_reduced


def expand_marker_list(marker_list):
    """Expand marker names to per-direction labels for full kinectomes.

    Parameters
    ----------
    marker_list : list[str]
        Marker names (e.g. 22 markers).

    Returns
    -------
    list[str]
        Marker names with an ``_AP``, ``_ML`` and ``_V`` suffix each
        (e.g. 66 labels), in the row order of a full kinectome.
    """
    expanded_list = []

    directions = ['AP', 'ML', 'V']

    for marker in marker_list:
        for direction in directions:
            new_marker_name = f'{marker}_{direction}'

            expanded_list.append(new_marker_name)

    return expanded_list

def kinectome_cache_key(kinectome_dir, sub_ids):
    """Short hash identifying the saved kinectome files of ``sub_ids``.

    Changes whenever a kinectome file of one of these subjects is added,
    removed or rewritten (name, size, modification time), or the kinectome
    folder changes. Include it in the key of any cached analysis result so
    that re-running Step 1 invalidates the cache.
    """
    import hashlib
    h = hashlib.sha1(str(Path(kinectome_dir).resolve()).encode())
    for sub_id in sorted(set(sub_ids)):
        sub_dir = Path(kinectome_dir) / f'sub-{sub_id}'
        if not sub_dir.exists():
            continue
        for f in sorted(sub_dir.iterdir()):
            if f.suffix == '.npy':
                st = f.stat()
                h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]
