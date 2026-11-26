"""
interpolate.py — Gap-filling and low-pass filtering of marker trajectories.
"""

import kineticstoolkit as ktk
import numpy as np
import pandas as pd


def _longest_nan_run(values: np.ndarray) -> int:
    is_nan = np.isnan(values).astype(int)
    if not is_nan.any():
        return 0
    edges = np.diff(np.concatenate(([0], is_nan, [0])))
    return int((np.where(edges == -1)[0] - np.where(edges == 1)[0]).max())


def fill_gaps(data: pd.DataFrame, sub_id: str, task_name: str, fc: float,
              threshold: int, fs: float) -> pd.DataFrame:
    """Fill gaps in the marker trajectories and low-pass filter them.

    Gaps of up to ``threshold`` consecutive missing samples are filled
    (``kineticstoolkit.TimeSeries.fill_missing_samples``, linear); longer gaps
    stay NaN and are reported. The data are then filtered with a 2nd-order
    zero-phase Butterworth low-pass filter (``kineticstoolkit.filters.butter``).

    Parameters
    ----------
    data : pd.DataFrame
        Marker position data.
    sub_id, task_name : str
        Used for logging.
    fc : float
        Cut-off frequency of the low-pass filter in Hz.
    threshold : int
        Maximum length (in samples) of a gap that is filled.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    pd.DataFrame
        Gap-filled and filtered data (same index and columns as ``data``).
    """
    ts = ktk.TimeSeries()
    ts.time = np.arange(len(data)) / fs

    for col in data.columns:
        ts = ts.add_data(col, data[col].to_numpy(dtype=float))

    filled = ts.fill_missing_samples(max_missing_samples=threshold)

    unfilled = {col: _longest_nan_run(filled.data[col]) for col in data.columns}
    unfilled = {c: n for c, n in unfilled.items() if n > 0}
    if unfilled:
        worst = max(unfilled, key=unfilled.get)
        print(f"  {sub_id} {task_name}: gaps longer than {threshold} samples remain in "
              f"{len(unfilled)} column(s) (longest: {unfilled[worst]} samples in {worst}); "
              f"gait cycles containing them are skipped.")

    filtered = ktk.filters.butter(filled, fc=fc)

    return pd.DataFrame({col: filtered.data[col] for col in data.columns}, index=data.index)
