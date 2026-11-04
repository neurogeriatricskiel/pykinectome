"""
data_loader.py — Gait events and kinectome loading.
====================================================

- ``detect_gait_events_from_data``: gait events from raw motion data.
- ``load_kinectomes``: load saved kinectomes of one subject/task.
- ``exclude_markers_from_kinectome``: drop markers from a kinectome
  (analysis-time marker exclusion).
- ``expand_marker_list``: per-direction marker labels for full kinectomes.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils.detect_gait_events import detect_events_from_dataframe


def detect_gait_events_from_data(data: pd.DataFrame, fs: float,
                                  fc: float = 7.0,
                                  mm_to_m: bool = True) -> pd.DataFrame:
    """Detect gait events from raw motion capture data (Bonci et al. 2022).

    Initial contacts (ICs) are detected from the heel marker trajectories,
    gated by the walkway cone markers.

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data for one subject/task/run. Must contain:

        - ``l_heel_POS_x``, ``l_heel_POS_y``, ``l_heel_POS_z``
        - ``r_heel_POS_x``, ``r_heel_POS_y``, ``r_heel_POS_z``
        - ``l_psis_POS_x``, ``r_psis_POS_x``  (pelvis reference)
        - ``start_1_POS_x``, ``start_1_POS_y``, ``start_2_POS_x``, ``start_2_POS_y``
        - ``end_1_POS_x``,   ``end_1_POS_y``,   ``end_2_POS_x``,   ``end_2_POS_y``

    fs : float
        Sampling frequency in Hz (e.g. 200).
    fc : float, optional
        Low-pass filter cut-off frequency in Hz. Default 7 Hz, as in the
        original Bonci et al. (2022) implementation.
    mm_to_m : bool, optional
        Convert marker positions from mm to m before processing. Default True.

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
        If the walkway cone marker columns are missing.
    ValueError
        If no heel crosses the start line.

    See Also
    --------
    src.data_utils.detect_gait_events : Bonci et al. (2022) implementation.
    """
    results, frame_start, frame_end = detect_events_from_dataframe(
        data, fs=fs, fc=fc, mm_to_m=mm_to_m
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


def load_kinectomes(base_path, sub_id, task_name, tracksys, run, kinematics,
                    full, correlation_method):
    """Load the saved kinectomes of one subject/task, sorted by gait cycle onset.

    Parameters
    ----------
    base_path : str or Path
        Kinectome folder (``KINECTOME_SAVE_PATH``), containing one
        ``sub-<id>/`` folder per subject with the ``.npy`` files.
    sub_id : str
        Subject identifier (e.g. ``'pp065'``).
    task_name : str
        Task name (e.g. ``'walkStroop'``).
    tracksys : str
        Tracking system (e.g. ``'omc'``).
    run : str or None
        Run condition (``'on'``, ``'off'``, or ``None`` for controls).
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
    try:
        kinectome_dir = Path(base_path) / f'sub-{sub_id}'

        if not kinectome_dir.exists():
            return None

        file_list = [f.name for f in kinectome_dir.iterdir() if f.suffix == '.npy']

        # Tokens that must all appear in the file name
        base_tokens = [task_name, tracksys, kinematics, correlation_method]
        if full:
            base_tokens.append('full')

        # Tokens that must NOT appear
        excl = []
        if not full:
            excl.append('full')

        def matches(f, run_token=None):
            tokens = base_tokens + ([run_token] if run_token else [])
            return (all(x in f for x in tokens)
                    and all(x not in f for x in excl)
                    and (not run_token or not any(f"run-{r}" in f for r in ['on', 'off'] if r != run_token)))

        if run:
            # Try with run token first (clinical subjects)
            relevant_files = [f for f in file_list if matches(f, run_token=run)]
            # Fall back to no run token (in case subject was saved without it)
            if not relevant_files:
                relevant_files = [f for f in file_list if matches(f)
                                  and not any(f"run-{r}" in f for r in ['on', 'off'])]
        else:
            # Controls — no run token in file name
            relevant_files = [f for f in file_list if matches(f)
                              and not any(f"run-{r}" in f for r in ['on', 'off'])]
            # Fall back: if nothing found without run token, try with any run token
            if not relevant_files:
                relevant_files = [f for f in file_list if matches(f)]

        sorted_files = sorted(relevant_files, key=lambda f: extract_onset_indices(f)[0])

        if not sorted_files:
            return None

        return [np.load(kinectome_dir / f) for f in sorted_files]

    except (FileNotFoundError, OSError):
        return None


def extract_onset_indices(filename):
    """Extract the gait cycle bounds from a kinectome file name.

    Kinectome files encode the gait cycle as ``kinct<start>-<end>``.

    Parameters
    ----------
    filename : str
        Kinectome file name (e.g.
        ``sub-pp001_task-walkStroop_tracksys-omc_acc_kinct1234-1456_pears_full.npy``).

    Returns
    -------
    tuple[int, int] or tuple[None, None]
        ``(start_frame, end_frame)``, or ``(None, None)`` if the pattern is
        not found.
    """
    match = re.search(r'kinct(\d+)-(\d+)', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


def exclude_markers_from_kinectome(kinectome: np.ndarray, marker_list: list,
                                    exclude: list) -> tuple:
    """Remove specified markers from a kinectome matrix.

    Drops the rows and columns of the excluded markers. Works for both 2D
    (full kinectome) and 3D (n_markers x n_markers x 3 directions) arrays.

    Parameters
    ----------
    kinectome : np.ndarray
        Kinectome matrix of shape ``(n, n)`` or ``(n, n, 3)``.
    marker_list : list[str]
        Ordered marker names corresponding to kinectome rows/columns.
    exclude : list[str]
        Marker names to remove.

    Returns
    -------
    kinectome_reduced : np.ndarray
        Kinectome with excluded markers removed.
    marker_list_reduced : list[str]
        Marker list with excluded markers removed.
    """
    keep_idx = [i for i, m in enumerate(marker_list) if m not in exclude]
    marker_list_reduced = [marker_list[i] for i in keep_idx]

    if kinectome.ndim == 2:
        kinectome_reduced = kinectome[np.ix_(keep_idx, keep_idx)]
    else:
        kinectome_reduced = kinectome[np.ix_(keep_idx, keep_idx,
                                             list(range(kinectome.shape[2])))]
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