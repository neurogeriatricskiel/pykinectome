"""
detect_gait_events.py — Gait event detection from optical motion capture.
==========================================================================

Detects initial contacts (ICs) from the left and right heel markers using the
Bonci et al. (2022) method, ported from MATLAB.

ICs are only kept between the start and end walkway cone markers
(``start_1/start_2`` and ``end_1/end_2``); the gate is derived from the
marker positions in each recording.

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
# Pelvis reference
# ══════════════════════════════════════════════════════════════════════════════

def compute_pelvis_ap(df: pd.DataFrame, mm_to_m: bool) -> np.ndarray | None:
    """Mid-pelvis AP reference for IC detection.

    Uses mid-PSIS x as the primary reference (mirrors GE_Zeni.m).
    If one or both PSIS markers are missing or fully NaN, falls back to
    mid-ASIS x, then to the average of all available pelvic markers.
    Any remaining NaN gaps are filled by linear interpolation.

    All four pelvic markers (L/R ASIS, L/R PSIS) are rigidly connected,
    so any available subset gives a valid AP reference.

    Parameters
    ----------
    df : pd.DataFrame
        Raw motion capture data.
    mm_to_m : bool
        Convert from mm to m before returning.

    Returns
    -------
    np.ndarray or None
        Pelvis AP signal, or None if no pelvic markers are found at all.
    """
    pelvic_candidates = [
        ['l_psis_POS_x', 'r_psis_POS_x'],   # preferred: mid-PSIS
        ['l_asis_POS_x', 'r_asis_POS_x'],   # fallback: mid-ASIS
        ['l_psis_POS_x'],                    # single PSIS
        ['r_psis_POS_x'],
        ['l_asis_POS_x'],                    # single ASIS
        ['r_asis_POS_x'],
    ]

    mid_x = None
    used = None
    for cols in pelvic_candidates:
        available = [c for c in cols if c in df.columns]
        if not available:
            continue
        signals = np.array([df[c].values.astype(float) for c in available])
        candidate = np.nanmean(signals, axis=0)
        if not np.all(np.isnan(candidate)):
            mid_x = candidate
            used = available
            break

    if mid_x is None:
        return None

    if len(used) < 2:
        print(f"  WARNING: only {used[0]} available for pelvis AP reference.")
    elif used != ['l_psis_POS_x', 'r_psis_POS_x']:
        print(f"  NOTE: using {used} as pelvis AP reference (preferred PSIS markers unavailable).")

    if mm_to_m:
        mid_x = mid_x / 1000.0

    return pd.Series(mid_x).interpolate(method='linear', limit_direction='both').values


# ══════════════════════════════════════════════════════════════════════════════
# IC detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_IC_bonci(heel_x: np.ndarray, pelvis_x: np.ndarray,
                   fs: float) -> np.ndarray:
    """
    Detect Initial Contacts using Bonci et al. (2022).

    ICs are positive peaks of (heel_x - pelvis_x) where the velocity
    transitions from positive to negative (zero-crossing at the peak).

    Parameters
    ----------
    heel_x   : filtered AP heel position [m], full signal length
    pelvis_x : AP pelvis reference [m],       full signal length
    fs       : sampling frequency [Hz]

    Returns
    -------
    IC : 0-based frame indices (in the full signal) of detected ICs
    """
    rel      = heel_x - pelvis_x
    peaks, _ = find_peaks(rel, prominence=0.05)
    vel      = np.diff(rel) * fs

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
                                  mm_to_m: bool = True) -> tuple[dict, int, int]:
    """Detect gait events directly from a motion capture DataFrame.

    Runs the Bonci et al. (2022) detection on an already-loaded DataFrame.

    Detects:
    - Walkway gate (``frame_start``, ``frame_end``) from cone markers.
    - Left and right initial contacts (ICs) within the gate.

    Parameters
    ----------
    df : pd.DataFrame
        Raw motion capture data.  Must contain:

        - ``l_heel_POS_x/y/z``, ``r_heel_POS_x/y/z`` — heel markers
        - ``l_psis_POS_x``, ``r_psis_POS_x`` — pelvis reference markers
        - ``start_1_POS_x/y``, ``start_2_POS_x/y`` — start cone markers
        - ``end_1_POS_x/y``,   ``end_2_POS_x/y``   — end cone markers

    fs : float
        Sampling frequency in Hz.
    fc : float, optional
        Low-pass filter cutoff in Hz.  Default 7 Hz (Bonci et al. 2022).
    mm_to_m : bool, optional
        Convert marker positions from mm to m before processing.  Default True.

    Returns
    -------
    results : dict
        Per-side detection results.  Keys: ``'left'``, ``'right'``.
        Each value is a dict with key ``'IC'``: array of 0-based frame indices
        of detected initial contacts (in full-signal frame space).
    frame_start : int
        First frame of the walkway gate (0-based).
    frame_end : int
        Last frame of the walkway gate (0-based).
    """
    N = len(df)

    # Walkway gate from cone markers
    frame_start, frame_end = find_walkway_bounds(df, mm_to_m, fs=fs)

    # Pelvis AP reference (full signal)
    pelvis_x_full = compute_pelvis_ap(df, mm_to_m)

    results = {}
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        heel_cols = [f'{prefix}_heel_POS_x',
                     f'{prefix}_heel_POS_y',
                     f'{prefix}_heel_POS_z']

        if not all(c in df.columns for c in heel_cols):
            print(f"  WARNING: heel columns missing for {side} — skipping.")
            continue

        heel_raw = df[heel_cols].values.astype(float)
        heel_flt = filter_marker(heel_raw, fs, fc, mm_to_m)

        if pelvis_x_full is None:
            print("  WARNING: pelvis markers not found — using mean heel x.")
            pelvis_x = np.full(N, np.nanmean(heel_flt[:, 0]))
        else:
            pelvis_x = pelvis_x_full

        IC_all = detect_IC_bonci(heel_flt[:, 0], pelvis_x, fs)
        IC = IC_all[(IC_all >= frame_start) & (IC_all <= frame_end)]

        print(f"  {side.capitalize()} ICs in gate: {len(IC)}")
        results[side] = {'IC': IC}

    return results, frame_start, frame_end