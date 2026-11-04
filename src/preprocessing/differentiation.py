"""
differentiation.py — Velocity and acceleration from marker positions.
"""

import pandas as pd
from scipy.signal import butter, filtfilt


def velocity(data: pd.DataFrame, fs: int):
    """Compute velocity from position data using finite differences.

    Parameters
    ----------
    data : pd.DataFrame
        Position data in mm (columns ``<marker>_POS_<x|y|z>``).
    fs : int
        Sampling frequency in Hz.

    Returns
    -------
    pd.DataFrame
        Velocity in m/s (columns ``<marker>_VEL_<x|y|z>``).
    """
    # Change in position (delta s)
    delta_s = data.diff()

    # Time interval (delta t)
    delta_t = 1 / fs

    velocity_df = delta_s / delta_t

    # Drop the first row (NaN values due to shifting)
    velocity_df = velocity_df.dropna()

    velocity_df.columns = [col.replace('_POS', '_VEL') for col in velocity_df.columns]

    return velocity_df / 1000  # mm/s -> m/s


def acceleration(data: pd.DataFrame, fs: int):
    """Compute acceleration from position data using finite differences.

    The acceleration is low-pass filtered with a zero-phase 2nd-order
    Butterworth filter (cut-off 4 Hz).

    Parameters
    ----------
    data : pd.DataFrame
        Position data in mm (columns ``<marker>_POS_<x|y|z>``).
    fs : int
        Sampling frequency in Hz.

    Returns
    -------
    pd.DataFrame
        Filtered acceleration in m/s² (columns ``<marker>_ACC_<x|y|z>``).
    """
    # Velocity (already in m/s)
    velocity_df = velocity(data, fs)

    # Time interval (delta t)
    delta_t = 1 / fs

    # Acceleration as the derivative of velocity
    acceleration_df = velocity_df.diff() / delta_t

    # Drop the first row (NaN values due to shifting)
    acceleration_df = acceleration_df.dropna()

    acceleration_df.columns = [col.replace('_VEL', '_ACC') for col in acceleration_df.columns]

    # Butterworth low-pass filter (order=2, cutoff=4 Hz)
    cutoff_freq = 4  # Hz
    nyquist = 0.5 * fs
    b, a = butter(N=2, Wn=cutoff_freq / nyquist, btype='low', analog=False)

    acceleration_df = acceleration_df.apply(lambda col: filtfilt(b, a, col), axis=0)

    return acceleration_df