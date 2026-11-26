"""
trim_data.py — Trimming and marker reduction.
==============================================

- ``trim_to_walking_window``: crop the recording to the walking window.
- ``merge_marker_clusters``: merge multi-marker clusters (e.g. four thigh
  markers) into one point each and keep only the markers that are needed.
"""

import re

import pandas as pd


def trim_to_walking_window(data: pd.DataFrame, sub_id: str, task_name: str,
                            run: str, mode: str = "cone",
                            fs: float = 200,
                            frame_start: int = None,
                            frame_end: int = None) -> pd.DataFrame:
    """Trim raw motion capture data to the walking window.

    Supports two modes (set ``TRIM_MODE`` in ``config.py``):

    ``"cone"``
        Crops the data to the walkway gate defined by the cone markers
        (Bonci et al. 2022; ``find_walkway_bounds``).

    ``"none"``
        No trimming; the DataFrame is returned unchanged.

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data.
    sub_id, task_name, run :
        Used for logging.
    mode : str, optional
        ``"cone"`` (default) or ``"none"``.
    fs : float, optional
        Sampling frequency in Hz (used for ``mode="cone"``).
    frame_start, frame_end : int, optional
        Gate bounds already found during gait event detection. If either is
        ``None``, the bounds are detected here.

    Returns
    -------
    pd.DataFrame or None
        Trimmed DataFrame (index reset to 0), the original DataFrame
        (``mode="none"``), or ``None`` on failure.
    """
    if mode == "none":
        return data.reset_index(drop=True)

    if mode == "cone":
        if frame_start is None or frame_end is None:
            from config import POSITION_UNITS
            from src.data_utils.detect_gait_events import find_walkway_bounds
            try:
                frame_start, frame_end = find_walkway_bounds(
                    data, mm_to_m=(POSITION_UNITS == "mm"), fs=fs)
            except (KeyError, ValueError) as e:
                print(f"  Warning: cone detection failed for {sub_id}, {task_name}, "
                      f"run-{run}: {e}. Skipping.")
                return None

        return data.iloc[frame_start:frame_end].reset_index(drop=True)

    raise ValueError(
        f"Unknown TRIM_MODE '{mode}'. Expected 'cone' or 'none'. "
        "Add custom modes in src/preprocessing/trim_data.py."
    )


def merge_marker_clusters(data: pd.DataFrame, clusters: dict, keep_markers: list,
                          sub_id: str, task_name: str) -> pd.DataFrame | None:
    """Merge marker clusters into single points and keep only needed markers.

    For every entry ``new_marker: pattern`` of ``clusters``, the markers whose
    names match the regular expression ``pattern`` are averaged per axis
    (missing samples of single cluster markers are ignored) into the columns
    ``<new_marker>_POS_<x|y|z>``. Afterwards only the position columns of
    ``keep_markers`` are returned.

    Parameters
    ----------
    data : pd.DataFrame
        Trimmed motion capture data (``<marker>_POS_<x|y|z>`` columns).
    clusters : dict[str, str]
        ``MARKER_CLUSTERS`` from ``config.py``.
    keep_markers : list[str]
        Markers to keep (after merging), e.g. ``MARKER_LIST`` plus the pelvis
        markers.
    sub_id, task_name : str
        Used for logging.

    Returns
    -------
    pd.DataFrame or None
        Position columns of ``keep_markers``, or ``None`` if a cluster or a
        marker is missing.
    """
    data = data.copy()
    pos_cols = [c for c in data.columns if re.search(r'_POS_[xyz]$', c)]
    base_names = sorted({c[:-len('_POS_x')] for c in pos_cols})

    for new_marker, pattern in clusters.items():
        members = [m for m in base_names if re.match(pattern, m)]
        if not members:
            print(f"  Missing cluster '{new_marker}' (no marker matches '{pattern}') "
                  f"for {sub_id} during {task_name}. Skipping.")
            return None
        for ax in 'xyz':
            data[f'{new_marker}_POS_{ax}'] = data[[f'{m}_POS_{ax}' for m in members]].mean(axis=1)

    keep_cols = [f'{m}_POS_{ax}' for m in keep_markers for ax in 'xyz']
    missing = [c for c in keep_cols if c not in data.columns]
    if missing:
        print(f"  Missing marker column(s) {missing} for {sub_id} during {task_name}. Skipping.")
        return None
    return data[keep_cols]
