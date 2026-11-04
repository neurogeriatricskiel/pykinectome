"""
interpolate.py — Gap-filling and low-pass filtering of marker trajectories.
"""

import kineticstoolkit as ktk
import numpy as np
import pandas as pd


def fill_gaps(data: pd.DataFrame, sub_id: str, task_name: str, fc: float, threshold: float) -> pd.DataFrame:
    """Fill gaps in the marker trajectories and low-pass filter them.

    Gaps of up to ``threshold`` consecutive missing samples are filled
    (``kineticstoolkit.TimeSeries.fill_missing_samples``); longer gaps stay
    NaN and are reported. The data are then filtered with a 2nd-order
    Butterworth low-pass filter (``kineticstoolkit.filters.butter``).

    Parameters
    ----------
    data : pd.DataFrame
        Marker position data.
    sub_id : str
        Subject identifier (used for logging).
    task_name : str
        Task name (used for logging).
    fc : float
        Cut-off frequency of the low-pass filter in Hz.
    threshold : int
        Maximum length (in samples) of a gap that is filled.

    Returns
    -------
    pd.DataFrame
        Gap-filled and filtered data.
    """
    ts = ktk.TimeSeries()
    time = np.array(range(0, len(data['l_toe_POS_x'])))/200
    ts.time = time.reshape(time.shape[0])

    for col in data.columns:
        ts = ts.add_data(col, np.array(data[col]))

    filled_markers = ts.fill_missing_samples(max_missing_samples=threshold)

    filled_df = pd.DataFrame(filled_markers.data)

    # Report columns that still contain NaN streaks after gap-filling
    for col in filled_df:
        max_nan_streak = 0
        is_nan = filled_df[col].isna().astype(int)
        nan_streaks = is_nan.groupby((is_nan != is_nan.shift()).cumsum()).cumsum()
        max_streak = nan_streaks.max()

        if max_streak > max_nan_streak:
            max_nan_streak = max_streak

            if max_nan_streak != 0:
                print('\n', task_name)
                print(max_nan_streak, col)

    if pd.DataFrame(filled_markers.data).isnull().values.any():
        print(f'{sub_id} {task_name} has NaNs')

    # Low-pass filter (default order = 2)
    filled_markers = ktk.filters.butter(filled_markers, fc=fc)

    return pd.DataFrame(filled_markers.data)