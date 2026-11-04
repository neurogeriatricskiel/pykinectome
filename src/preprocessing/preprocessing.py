"""
preprocessing.py — Preprocessing chain for motion capture data.
================================================================

Applies the full preprocessing chain to the raw motion capture data of one
subject/task/run and returns data ready for kinectome computation.

The trimming step (cropping to the active walking window) has two modes,
set by ``TRIM_MODE`` in ``config.py``:

``"cone"``
    The walking window is detected from the walkway cone markers in the raw
    data (Bonci et al. 2022). The cone marker columns are dropped afterwards.

``"none"``
    No trimming; the full recording is used as-is.

To add a custom trimming strategy (e.g. based on force plates or a trigger
channel), implement it in ``trim_data.py`` and add a new mode string there.
"""

from src.preprocessing import align, differentiation, interpolate, trim_data


def all_preprocessing(data, sub_id, task_name, run, tracksys, kinematics, fs,
                      frame_start=None, frame_end=None):
    """Apply the full preprocessing chain to raw motion capture data.

    Steps, in order:

    1. Trim to the active walking window (mode set by ``TRIM_MODE``).
    2. Check for long NaN streaks.
    3. Reduce multi-marker clusters to single points.
    4. Gap-fill and low-pass filter (OMC only).
    5. Rotate so the x-axis aligns with the walking direction (PCA, OMC only).
    6. Differentiate position to velocity or acceleration (if requested).

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data as loaded from disk. For ``TRIM_MODE="cone"``
        it must contain the walkway cone marker columns (``start_1/2``,
        ``end_1/2``).
    sub_id : str
        Subject identifier (e.g. ``'pp065'``), used for logging.
    task_name : str
        Task name (e.g. ``'walkStroop'``), used for logging.
    run : str or None
        Run condition (``'on'``, ``'off'`` or ``None``), used for logging.
    tracksys : str
        Tracking system (e.g. ``'omc'``). Gap-filling and rotation are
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
    pd.DataFrame or None
        Preprocessed data, or ``None`` if any step fails (e.g. missing
        markers).
    """
    from config import TRIM_MODE

    # ── Step 1: Trim to active walking window ─────────────────────────────────
    trimmed_data = trim_data.trim_to_walking_window(
        data, sub_id, task_name, run, mode=TRIM_MODE, fs=fs,
        frame_start=frame_start, frame_end=frame_end
    )

    if trimmed_data is None or trimmed_data.empty:
        return None

    # ── Step 2: Long NaN streaks ──────────────────────────────────────────────
    trimmed_data, _ = trim_data.remove_long_nans(
        trimmed_data, sub_id, task_name, run
    )

    if trimmed_data is None or trimmed_data.empty:
        return None

    # ── Step 3: Reduce cluster markers to single points ───────────────────────
    reduced_data = trim_data.reduce_dimensions_clusters(trimmed_data, sub_id, task_name)

    if reduced_data is None or reduced_data.empty:
        return None

    # ── Step 4: Gap-fill and filter (OMC only) ────────────────────────────────
    if tracksys == 'omc':
        # fc        = cut-off frequency (Hz) of the Butterworth low-pass filter
        # threshold = maximum gap length (frames) that is filled
        interpolated_data = interpolate.fill_gaps(
            reduced_data, sub_id, task_name, fc=6, threshold=271
        )

        # ── Step 5: Rotate so x-axis aligns with walking direction (PCA) ──────
        rotated_data = align.rotate_data(interpolated_data, sub_id, task_name)
    else:
        rotated_data = reduced_data

    if rotated_data is None or rotated_data.empty:
        return None

    # ── Step 6: Differentiate to requested kinematic signal ───────────────────
    if kinematics == 'pos':
        diff_data = rotated_data
    elif kinematics == 'vel':
        diff_data = differentiation.velocity(rotated_data, fs)
    elif kinematics == 'acc':
        diff_data = differentiation.acceleration(rotated_data, fs)
    else:
        raise ValueError(
            f"Unknown kinematics '{kinematics}'. "
            "Expected 'pos', 'vel', or 'acc'."
        )

    return diff_data