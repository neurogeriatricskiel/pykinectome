"""
preprocessing.py — Preprocessing chain for motion capture data.
================================================================

Applies the preprocessing chain to the raw motion capture data of one
subject/task/run and returns data ready for kinectome computation. All
settings come from ``config.py`` (section 6).

The trimming step (cropping to the walking window) has two modes, set by
``TRIM_MODE``:

``"cone"``
    The walking window is detected from the walkway cone markers in the raw
    data (Bonci et al. 2022).

``"none"``
    No trimming; the full recording is used.

To add a custom trimming strategy (e.g. based on force plates or a trigger
channel), implement it in ``trim_data.py`` and add a new mode string there.

The rotation into the walking direction is not done here but per gait-cycle
window in ``src/kinectome.py`` (``align.rotate_to_heading``), using the
pelvis positions returned by ``all_preprocessing``.
"""

from src.preprocessing import align, differentiation, interpolate, trim_data


def all_preprocessing(data, sub_id, task_name, run, tracksys, kinematics, fs,
                      frame_start=None, frame_end=None):
    """Apply the preprocessing chain to raw motion capture data.

    Steps, in order:

    1. Trim to the walking window (``TRIM_MODE``).
    2. Merge marker clusters (``MARKER_CLUSTERS``) and keep the markers of
       ``MARKER_LIST`` and ``PELVIS_MARKERS``.
    3. Gap-fill (``GAP_FILL_MAX_SAMPLES``) and low-pass filter
       (``POSITION_FILTER_HZ``) — optical motion capture (``tracksys="omc"``)
       only.
    4. Differentiate position to velocity or acceleration
       (``ACCELERATION_FILTER_HZ``), keeping one row per frame.

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data as loaded from disk.
    sub_id, task_name, run : str
        Used for logging.
    tracksys : str
        Tracking system (e.g. ``'omc'``). Gap-filling and filtering are
        applied to OMC data only.
    kinematics : str
        Signal for kinectome computation: ``'pos'``, ``'vel'`` or ``'acc'``.
    fs : float
        Sampling frequency in Hz.
    frame_start, frame_end : int, optional
        Walkway gate bounds already found during gait event detection. When
        given, trimming reuses them instead of detecting them again.

    Returns
    -------
    signals : pd.DataFrame or None
        Kinematic signals (``<marker>_<POS|VEL|ACC>_<x|y|z>``) in the lab
        frame, one row per frame of the trimmed recording (rows may be NaN),
        or ``None`` if a step fails (e.g. missing markers).
    pelvis_xy : np.ndarray or None
        Horizontal pelvis centre position per row of ``signals`` (for the
        rotation into the walking direction).
    """
    from config import (ACCELERATION_FILTER_HZ, GAP_FILL_MAX_SAMPLES, MARKER_CLUSTERS,
                        MARKER_LIST, PELVIS_MARKERS, POSITION_FILTER_HZ, POSITION_UNITS,
                        TRIM_MODE)

    # ── Step 1: Trim to the walking window ────────────────────────────────────
    trimmed = trim_data.trim_to_walking_window(
        data, sub_id, task_name, run, mode=TRIM_MODE, fs=fs,
        frame_start=frame_start, frame_end=frame_end
    )
    if trimmed is None or trimmed.empty:
        return None, None

    # ── Step 2: Merge clusters, keep the needed markers ───────────────────────
    keep = list(dict.fromkeys(list(MARKER_LIST) + list(PELVIS_MARKERS)))
    positions = trim_data.merge_marker_clusters(trimmed, MARKER_CLUSTERS, keep, sub_id, task_name)
    if positions is None or positions.empty:
        return None, None

    # ── Step 3: Gap-fill and filter (OMC only) ────────────────────────────────
    if tracksys == 'omc':
        positions = interpolate.fill_gaps(
            positions, sub_id, task_name, fc=POSITION_FILTER_HZ,
            threshold=GAP_FILL_MAX_SAMPLES, fs=fs,
        )

    pelvis_xy = align.pelvis_centre_xy(positions, PELVIS_MARKERS)
    positions = positions[[f'{m}_POS_{ax}' for m in MARKER_LIST for ax in 'xyz']]

    # ── Step 4: Differentiate to the requested kinematic signal ───────────────
    to_metres = 1 / 1000 if POSITION_UNITS == "mm" else 1.0
    if kinematics == 'pos':
        signals = positions
    elif kinematics == 'vel':
        signals = differentiation.velocity(positions, fs, to_metres=to_metres)
    elif kinematics == 'acc':
        signals = differentiation.acceleration(positions, fs, cutoff_hz=ACCELERATION_FILTER_HZ,
                                               to_metres=to_metres)
    else:
        raise ValueError(f"Unknown kinematics '{kinematics}'. Expected 'pos', 'vel', or 'acc'.")

    return signals, pelvis_xy
