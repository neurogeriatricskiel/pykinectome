"""
differentiation.py — Velocity and acceleration from marker positions.

Rows are never dropped: the first sample of the velocity and the first two
samples of the acceleration are NaN, and missing positions stay missing, so
that row ``i`` of the output always belongs to frame ``i`` of the input (the
gait event indices refer to these frames).
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def _filtfilt_segments(values: np.ndarray, b, a) -> np.ndarray:
    """Zero-phase filter every contiguous non-NaN segment separately.

    Segments too short to filter (<= 3 * filter order padding) are set to NaN.
    """
    out = np.full_like(values, np.nan, dtype=float)
    padlen = 3 * max(len(a), len(b))
    valid = ~np.isnan(values)
    edges = np.diff(np.concatenate(([0], valid.astype(int), [0])))
    for start, stop in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if stop - start > padlen:
            out[start:stop] = filtfilt(b, a, values[start:stop])
    return out


def velocity(data: pd.DataFrame, fs: float, to_metres: float = 1 / 1000):
    """Velocity from position data by finite differences.

    Parameters
    ----------
    data : pd.DataFrame
        Position data (columns ``<marker>_POS_<x|y|z>``).
    fs : float
        Sampling frequency in Hz.
    to_metres : float, optional
        Factor converting the position unit to metres (1/1000 for mm).

    Returns
    -------
    pd.DataFrame
        Velocity in m/s (columns ``<marker>_VEL_<x|y|z>``), same index as
        ``data``; the first row is NaN.
    """
    velocity_df = data.diff() * fs * to_metres
    velocity_df.columns = [col.replace('_POS', '_VEL') for col in velocity_df.columns]
    return velocity_df


def acceleration(data: pd.DataFrame, fs: float, cutoff_hz: float = 4.0,
                 to_metres: float = 1 / 1000):
    """Acceleration from position data by finite differences.

    The acceleration is low-pass filtered with a zero-phase 2nd-order
    Butterworth filter, separately on every contiguous segment without
    missing samples.

    Parameters
    ----------
    data : pd.DataFrame
        Position data (columns ``<marker>_POS_<x|y|z>``).
    fs : float
        Sampling frequency in Hz.
    cutoff_hz : float, optional
        Cut-off frequency of the low-pass filter (``ACCELERATION_FILTER_HZ``).
    to_metres : float, optional
        Factor converting the position unit to metres (1/1000 for mm).

    Returns
    -------
    pd.DataFrame
        Filtered acceleration in m/s² (columns ``<marker>_ACC_<x|y|z>``),
        same index as ``data``; the first two rows are NaN.
    """
    acceleration_df = velocity(data, fs, to_metres).diff() * fs
    acceleration_df.columns = [col.replace('_VEL', '_ACC') for col in acceleration_df.columns]

    b, a = butter(N=2, Wn=cutoff_hz / (0.5 * fs), btype='low', analog=False)
    return acceleration_df.apply(lambda col: _filtfilt_segments(col.to_numpy(dtype=float), b, a),
                                 axis=0)
