"""
detect_gait_events.py — Gait event detection from optical motion capture.
==========================================================================

Detects initial contacts (ICs) from the left and right heel markers using the
Bonci et al. (2022) method, ported from MATLAB.

The heel is compared with the pelvis along the current walking direction
(direction of the pelvis velocity), so recordings may contain walking in any
lab direction, and turns. With cone markers (``start_1/start_2`` and
``end_1/end_2``), ICs are only kept between the start and end lines.

The pipeline entry point is ``detect_events_from_dataframe``, called through
``data_loader.detect_gait_events_from_data``.

Reference:
    Bonci et al. (2022).
    An Algorithm for Accurate Marker-Based Gait Event Detection in
    Healthy and Pathological Populations During Complex Motor Tasks.
    Front. Bioeng. Biotechnol., 02 June 2022.
    https://doi.org/10.3389/fbioe.2022.868928

Author: Ported to Python from MATLAB (Bonci, MOBILISE-D project)
"""

import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks


# ══════════════════════════════════════════════════════════════════════════════
# Signal processing helpers
# ══════════════════════════════════════════════════════════════════════════════

def butter_lowpass(data: np.ndarray, cutoff: float, fs: float,
                   order: int = 4) -> np.ndarray:
    """Zero-phase 4th-order Butterworth low-pass filter (mirrors MATLAB filtfilt)."""
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='low')
    if len(data) > 3 * max(len(a), len(b)):
        return filtfilt(b, a, data, axis=0)
    return data


def filter_marker(traj: np.ndarray, fs: float, fc: float,
                  mm_to_m: bool) -> np.ndarray:
    """
    Convert units (optional) and low-pass filter a [N x 3] marker trajectory.
    Filters each continuous non-NaN segment independently (mirrors dataFiltering.m).
    """
    traj = traj.copy().astype(float)
    if mm_to_m:
        traj /= 1000.0
    nan_mask = np.isnan(traj[:, 0])
    if nan_mask.all():
        return traj

    out      = traj.copy()
    changes  = np.where(np.diff(nan_mask.astype(int)))[0] + 1
    segments = np.split(np.arange(len(traj)), changes)
    for seg in segments:
        if len(seg) < 1 or nan_mask[seg[0]]:
            continue
        if len(seg) > 50:   # mirrors MATLAB's >50 sample guard
            out[seg, :] = butter_lowpass(traj[seg, :], fc, fs)
        else:
            out[seg, :] = traj[seg, :]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Walkway gating — start / end cone detection
# ══════════════════════════════════════════════════════════════════════════════

def find_walkway_bounds(df: pd.DataFrame, mm_to_m: bool, fs: float = 200) -> tuple[int, int]:
    """
    Determine the active frame range for gait event detection.

    Strategy
    --------
    1. Compute the midpoint of the two start markers and the two end markers.
    2. Define the walking direction as the unit vector from start_mid to end_mid.
    3. Project both heel markers onto that direction.
    4. frame_start = first frame where *either* heel projection exceeds 0
       (heel has crossed the start line).
    5. frame_end   = first frame where *either* heel projection exceeds the
       full walkway length (heel past the end line).
       If the end line is never crossed (e.g. back-and-forth / turning tasks),
       frame_end falls back to the last frame of the recording and a warning
       is printed. Detection continues normally in both cases.

    Returns
    -------
    frame_start, frame_end : int
        0-based frame indices (inclusive) into the original signal.
    """
    N = len(df)

    # Check cone marker columns are present before accessing them
    cone_cols = ['start_1_POS_x', 'start_1_POS_y', 'start_2_POS_x', 'start_2_POS_y',
                 'end_1_POS_x',   'end_1_POS_y',   'end_2_POS_x',   'end_2_POS_y']
    missing = [c for c in cone_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Cone marker column(s) missing from data: {missing}. "
            "These are required for walkway gate detection (TRIM_MODE='cone'). "
            "If your data has no cone markers, set TRIM_MODE='none' in config.py."
        )

    # midpoints of the two cone pairs (cones are static -- use first frame)
    start_mid = np.array([
        (df['start_1_POS_x'].iloc[0] + df['start_2_POS_x'].iloc[0]) / 2,
        (df['start_1_POS_y'].iloc[0] + df['start_2_POS_y'].iloc[0]) / 2,
    ])
    end_mid = np.array([
        (df['end_1_POS_x'].iloc[0] + df['end_2_POS_x'].iloc[0]) / 2,
        (df['end_1_POS_y'].iloc[0] + df['end_2_POS_y'].iloc[0]) / 2,
    ])

    walk_vec  = end_mid - start_mid
    walk_len  = np.linalg.norm(walk_vec)
    walk_unit = walk_vec / walk_len

    print(f"  Walkway length from markers: {walk_len / 1000:.3f} m")

    # Project both heels onto the walking direction (XY plane only)
    l_heel_xy = df[['l_heel_POS_x', 'l_heel_POS_y']].values.astype(float)
    r_heel_xy = df[['r_heel_POS_x', 'r_heel_POS_y']].values.astype(float)

    l_proj = (l_heel_xy - start_mid) @ walk_unit
    r_proj = (r_heel_xy - start_mid) @ walk_unit

    # Merge: prefer left heel, fall back to right where left is NaN
    proj = np.where(np.isnan(l_proj), r_proj, l_proj)

    # -- Start crossing (mandatory) -------------------------------------------
    past_start = np.where(proj > 0)[0]
    if len(past_start) == 0:
        raise ValueError(
            "No frames found where a heel crosses the start line. "
            "Check that start_1/start_2 marker columns are present and named correctly.")
    frame_start = int(past_start[0])

    # -- End crossing (optional) ----------------------------------------------
    past_end = np.where(proj > walk_len)[0]
    if len(past_end) == 0:
        frame_end = N - 1
        print(f"  NOTE: end line never crossed (back-and-forth / turning task). "
              f"Gate extends to last frame ({frame_end}).")
    else:
        frame_end = int(past_end[0])

    print(f"  Walkway gate: frames {frame_start} to {frame_end}  "
          f"({(frame_end - frame_start) / fs:.2f} s)")

    return frame_start, frame_end


# ══════════════════════════════════════════════════════════════════════════════
# Pelvis reference and walking direction
# ══════════════════════════════════════════════════════════════════════════════

def _marker_xy(df: pd.DataFrame, marker: str) -> np.ndarray | None:
    cols = [f'{marker}_POS_x', f'{marker}_POS_y']
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].values.astype(float)


def compute_pelvis_xy(df: pd.DataFrame, psis_markers, pelvis_markers,
                      mm_to_m: bool) -> np.ndarray:
    """Horizontal pelvis reference position for IC detection, shape (N, 2).

    Mean of the PSIS markers (as in Bonci et al. 2022 / Zeni et al. 2008);
    if none of them is usable, the mean of all available pelvis markers.
    Remaining gaps are filled by linear interpolation.

    Raises
    ------
    ValueError
        If no pelvis marker is available.
    """
    for markers in (psis_markers, pelvis_markers):
        trajs = [t for t in (_marker_xy(df, m) for m in markers) if t is not None]
        if not trajs:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN frames
            xy = np.nanmean(np.stack(trajs), axis=0)
        if np.all(np.isnan(xy)):
            continue
        if markers is not psis_markers:
            print(f"  NOTE: PSIS markers unavailable, using the mean of {list(markers)} "
                  f"as pelvis reference.")
        if mm_to_m:
            xy = xy / 1000.0
        return pd.DataFrame(xy).interpolate(limit_direction='both').values

    raise ValueError(f"No pelvis marker found (looked for {list(psis_markers)} and "
                     f"{list(pelvis_markers)}); gait events cannot be detected.")


def walking_direction(pelvis_xy: np.ndarray, fs: float, fc: float = 0.5,
                      min_speed: float = 0.1) -> np.ndarray:
    """Unit vector of the horizontal walking direction for every frame, (N, 2).

    Direction of the pelvis velocity (m/s), low-pass filtered at ``fc`` Hz to
    remove the within-stride oscillation. Frames slower than ``min_speed``
    (standing, turning on the spot) get the direction interpolated from the
    neighbouring frames.
    """
    vel = np.gradient(pelvis_xy, axis=0) * fs
    vel = butter_lowpass(vel, fc, fs, order=2)
    speed = np.linalg.norm(vel, axis=1)
    heading = vel / np.where(speed > 0, speed, np.nan)[:, None]
    heading[speed < min_speed] = np.nan
    if np.all(np.isnan(heading)):
        raise ValueError(f"The pelvis never moves faster than {min_speed} m/s; "
                         f"no walking direction can be determined.")
    heading = pd.DataFrame(heading).interpolate(limit_direction='both').values
    return heading / np.linalg.norm(heading, axis=1)[:, None]


# ══════════════════════════════════════════════════════════════════════════════
# IC detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_IC_bonci(heel_ap: np.ndarray, fs: float) -> np.ndarray:
    """
    Detect Initial Contacts using Bonci et al. (2022).

    ICs are positive peaks of the heel position relative to the pelvis along
    the walking direction (heel furthest in front of the pelvis), where the
    velocity changes from positive to negative.

    Parameters
    ----------
    heel_ap : heel position minus pelvis position, projected on the walking
              direction [m], full signal length
    fs      : sampling frequency [Hz]

    Returns
    -------
    IC : 0-based frame indices (in the full signal) of detected ICs
    """
    peaks, _ = find_peaks(heel_ap, prominence=0.05)
    vel = np.diff(heel_ap) * fs

    IC = []
    for p in peaks:
        if p == 0 or p >= len(vel):
            continue
        if vel[p - 1] > 0 and vel[p] < 0:
            IC.append(p)
    return np.array(IC, dtype=int)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry point — detect directly from a DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def detect_events_from_dataframe(df: pd.DataFrame, fs: float,
                                  fc: float = 7.0,
                                  mm_to_m: bool = True,
                                  use_cones: bool = True,
                                  heel_markers=('l_heel', 'r_heel'),
                                  psis_markers=('l_psis', 'r_psis'),
                                  pelvis_markers=('l_asis', 'r_asis', 'l_psis', 'r_psis'),
                                  ) -> tuple[dict, int, int]:
    """Detect gait events directly from a motion capture DataFrame.

    Runs the Bonci et al. (2022) detection on an already-loaded DataFrame.
    The heel and pelvis are compared along the current walking direction
    (from the pelvis velocity), so participants may walk in any direction of
    the lab and may turn (e.g. back-and-forth walking).

    Detects:
    - Walking window (``frame_start``, ``frame_end``): from the cone markers
      (``use_cones=True``) or the whole recording.
    - Left and right initial contacts (ICs) within the window.

    Parameters
    ----------
    df : pd.DataFrame
        Raw motion capture data with ``<marker>_POS_<x|y|z>`` columns for the
        heel and pelvis markers (and the cone markers ``start_1/2``,
        ``end_1/2`` if ``use_cones``).
    fs : float
        Sampling frequency in Hz.
    fc : float, optional
        Low-pass filter cutoff in Hz.  Default 7 Hz (Bonci et al. 2022).
    mm_to_m : bool, optional
        Convert marker positions from mm to m before processing.  Default True.
    use_cones : bool, optional
        Gate the events with the walkway cone markers.
    heel_markers : tuple[str, str]
        Left and right heel marker names.
    psis_markers, pelvis_markers : sequence of str
        Pelvis reference markers (PSIS preferred, any pelvis marker as fallback).

    Returns
    -------
    results : dict
        Per-side detection results.  Keys: ``'left'``, ``'right'``.
        Each value is a dict with key ``'IC'``: array of 0-based frame indices
        of detected initial contacts (in full-signal frame space).
    frame_start : int
        First frame of the walking window (0-based).
    frame_end : int
        End of the walking window (0-based; exclusive when used for slicing).
    """
    N = len(df)

    if use_cones:
        frame_start, frame_end = find_walkway_bounds(df, mm_to_m, fs=fs)
    else:
        frame_start, frame_end = 0, N - 1

    pelvis_xy = compute_pelvis_xy(df, psis_markers, pelvis_markers, mm_to_m)
    pelvis_flt = butter_lowpass(pelvis_xy, fc, fs)
    heading = walking_direction(pelvis_flt, fs)

    results = {}
    for side, marker in zip(['left', 'right'], heel_markers):
        heel_cols = [f'{marker}_POS_x', f'{marker}_POS_y', f'{marker}_POS_z']

        if not all(c in df.columns for c in heel_cols):
            print(f"  WARNING: heel columns missing for {side} ({marker}) — skipping this side.")
            continue

        heel_flt = filter_marker(df[heel_cols].values.astype(float), fs, fc, mm_to_m)
        heel_ap = np.einsum('ij,ij->i', heel_flt[:, :2] - pelvis_flt, heading)

        IC_all = detect_IC_bonci(heel_ap, fs)
        IC = IC_all[(IC_all >= frame_start) & (IC_all <= frame_end)]

        print(f"  {side.capitalize()} ICs in gate: {len(IC)}")
        results[side] = {'IC': IC}

    return results, frame_start, frame_end
