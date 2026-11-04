"""
trim_data.py — Trimming and marker reduction.
==============================================

- ``trim_to_walking_window``: crop the recording to the walkway gate.
- ``remove_long_nans``: check the data for long NaN streaks.
- ``reduce_dimensions_clusters``: reduce multi-marker clusters (head,
  sternum, thighs, shanks, wrists) to one point each.
"""

import pandas as pd


def trim_to_walking_window(data: pd.DataFrame, sub_id: str, task_name: str,
                            run: str, mode: str = "cone",
                            fs: float = 200,
                            frame_start: int = None,
                            frame_end: int = None) -> pd.DataFrame:
    """Trim raw motion capture data to the active walking window.

    Supports two modes (set ``TRIM_MODE`` in ``config.py``):

    ``"cone"``
        Crops the data to the walkway gate defined by the cone markers
        (Bonci et al. 2022; ``find_walkway_bounds``). The cone marker
        columns (``start_1/2``, ``end_1/2``) are dropped afterwards.

    ``"none"``
        No trimming; the DataFrame is returned unchanged.

    Parameters
    ----------
    data : pd.DataFrame
        Raw motion capture data. For ``mode="cone"`` it must contain
        ``start_1_POS_x/y``, ``start_2_POS_x/y``, ``end_1_POS_x/y``,
        ``end_2_POS_x/y``, ``l_heel_POS_x/y`` and ``r_heel_POS_x/y``.
    sub_id : str
        Subject identifier (used for logging).
    task_name : str
        Task name (used for logging).
    run : str or None
        Run condition (used for logging).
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
        Trimmed DataFrame without cone columns (``mode="cone"``), the
        original DataFrame (``mode="none"``), or ``None`` on failure.
    """
    if mode == "none":
        return data

    if mode == "cone":
        # Reuse pre-computed bounds if provided (avoids running detection twice)
        if frame_start is None or frame_end is None:
            from src.data_utils.detect_gait_events import find_walkway_bounds
            try:
                frame_start, frame_end = find_walkway_bounds(data, mm_to_m=True, fs=fs)
            except Exception as e:
                print(f"Warning: cone detection failed for {sub_id}, {task_name}, "
                      f"run-{run}: {e}. Skipping.")
                return None

        trimmed = data.iloc[frame_start:frame_end].copy()

        # Drop cone marker columns — no longer needed after trimming
        trimmed = trimmed.drop(
            columns=data.filter(regex=r'(start_)\d+_POS_(x|y|z|err)').columns,
            errors='ignore'
        )
        trimmed = trimmed.drop(
            columns=data.filter(regex=r'(end_)\d+_POS_(x|y|z|err)').columns,
            errors='ignore'
        )
        trimmed = trimmed.reset_index(drop=True)
        return trimmed

    raise ValueError(
        f"Unknown TRIM_MODE '{mode}'. Expected 'cone' or 'none'. "
        "Add custom modes in src/preprocessing/trim_data.py."
    )


def reduce_dimensions_clusters(data: pd.DataFrame, sub_id: str, task_name: str) -> pd.DataFrame:
    """Reduce multi-marker clusters to a single midpoint each.

    - 4-marker thigh and shank clusters -> one midpoint per segment
    - 3 sternum markers -> one midpoint
    - 4 head markers -> one midpoint
    - 2 wrist markers -> one midpoint per wrist

    The original cluster columns, ``_err`` columns, and the upper-arm,
    forearm and heel markers are dropped.

    Parameters
    ----------
    data : pd.DataFrame
        Trimmed motion capture data.
    sub_id : str
        Subject identifier (used for logging).
    task_name : str
        Task name (used for logging).

    Returns
    -------
    pd.DataFrame or None
        Reduced data, or ``None`` if a required marker column is missing.
    """
    try:
        # Ensure a copy to avoid modifying a slice
        data = data.copy()

        data.loc[:, 'l_th_POS_x'] = data.filter(regex=r'l_th\d+_POS_x').mean(axis=1)
        data.loc[:, 'l_th_POS_y'] = data.filter(regex=r'l_th\d+_POS_y').mean(axis=1)
        data.loc[:, 'l_th_POS_z'] = data.filter(regex=r'l_th\d+_POS_z').mean(axis=1)

        data.loc[:, 'r_th_POS_x'] = data.filter(regex=r'r_th\d+_POS_x').mean(axis=1)
        data.loc[:, 'r_th_POS_y'] = data.filter(regex=r'r_th\d+_POS_y').mean(axis=1)
        data.loc[:, 'r_th_POS_z'] = data.filter(regex=r'r_th\d+_POS_z').mean(axis=1)

        data.loc[:, 'l_sk_POS_x'] = data.filter(regex=r'l_sk\d+_POS_x').mean(axis=1)
        data.loc[:, 'l_sk_POS_y'] = data.filter(regex=r'l_sk\d+_POS_y').mean(axis=1)
        data.loc[:, 'l_sk_POS_z'] = data.filter(regex=r'l_sk\d+_POS_z').mean(axis=1)

        data.loc[:, 'r_sk_POS_x'] = data.filter(regex=r'r_sk\d+_POS_x').mean(axis=1)
        data.loc[:, 'r_sk_POS_y'] = data.filter(regex=r'r_sk\d+_POS_y').mean(axis=1)
        data.loc[:, 'r_sk_POS_z'] = data.filter(regex=r'r_sk\d+_POS_z').mean(axis=1)

        data.loc[:, 'ster_POS_x'] = data.filter(regex=r'm_ster\d+_POS_x').mean(axis=1)
        data.loc[:, 'ster_POS_y'] = data.filter(regex=r'm_ster\d+_POS_y').mean(axis=1)
        data.loc[:, 'ster_POS_z'] = data.filter(regex=r'm_ster\d+_POS_z').mean(axis=1)

        data.loc[:, 'head_POS_x'] = data.filter(regex=r'^[lr][bf]_hd_POS_x$').mean(axis=1)
        data.loc[:, 'head_POS_y'] = data.filter(regex=r'^[lr][bf]_hd_POS_y$').mean(axis=1)
        data.loc[:, 'head_POS_z'] = data.filter(regex=r'^[lr][bf]_hd_POS_z$').mean(axis=1)

        data.loc[:, 'l_wrist_POS_x'] = data[['l_wrr_POS_x', 'l_wru_POS_x']].mean(axis=1)
        data.loc[:, 'l_wrist_POS_y'] = data[['l_wrr_POS_y', 'l_wru_POS_y']].mean(axis=1)
        data.loc[:, 'l_wrist_POS_z'] = data[['l_wrr_POS_z', 'l_wru_POS_z']].mean(axis=1)

        data.loc[:, 'r_wrist_POS_x'] = data[['r_wrr_POS_x', 'r_wru_POS_x']].mean(axis=1)
        data.loc[:, 'r_wrist_POS_y'] = data[['r_wrr_POS_y', 'r_wru_POS_y']].mean(axis=1)
        data.loc[:, 'r_wrist_POS_z'] = data[['r_wrr_POS_z', 'r_wru_POS_z']].mean(axis=1)

        # Drop original columns
        data = data.drop(columns=data.filter(regex=r'(l_th|r_th|l_sk|r_sk)\d+_POS_(x|y|z)').columns)
        data = data.drop(columns=data.filter(regex=r'[lr][bf]_hd_POS_[xyz]$').columns)
        data = data.drop(columns=data.filter(regex=r'(m_ster)\d+_POS_(x|y|z)').columns)
        data = data.drop(columns=data.filter(regex='_err').columns)
        data = data.drop(columns=data.filter(regex=r'_(wrr|wru)(?!st)').columns)
        data = data.drop(columns=data.filter(regex=r'_ua_POS_[xyz]$'))
        data = data.drop(columns=data.filter(regex=r'_frm_POS_[xyz]$'))
        data = data.drop(columns=data.filter(regex=r'_heel_POS_[xyz]$'))

        return data

    except KeyError as e:
        print(f"Missing key(s) in DataFrame: {e} for subject {sub_id} during {task_name}")
        return None


def remove_long_nans(data: pd.DataFrame, sub_id, task_name, run, nan_threshold=300):
    """Check the data for long NaN streaks.

    Parameters
    ----------
    data : pd.DataFrame
        Motion tracking data with NaNs.
    sub_id, task_name, run :
        Used for logging.
    nan_threshold : int, optional
        Minimum NaN streak length considered for removal.

    Returns
    -------
    data : pd.DataFrame
        The input data.
    streak_idx : tuple[int, int] or None
        Start and end index of the longest NaN streak, if determined.
    """
    max_nan_streak = 0
    streak_idx = None

    for col in data.columns:
        # Convert NaN to 1, non-NaN to 0
        is_nan = data[col].isna().astype(int)

        # Create groups of consecutive NaN values
        streak_groups = (is_nan != is_nan.shift()).cumsum()

        # Calculate streak lengths for each group
        streak_lengths = is_nan.groupby(streak_groups).cumsum()

        # Find the maximum streak in this column
        max_streak = streak_lengths.max()

        if max_streak is None or max_nan_streak == 0:
            return data, None

        elif max_streak > max_nan_streak:
            max_nan_streak = max_streak
            nan_col = col

            # Find the group with the longest streak
            max_group = streak_groups[streak_lengths == max_streak].iloc[0]
            # Get indices where this group starts and ends
            streak_idx = (streak_lengths[streak_groups == max_group].index[0], streak_lengths[streak_groups == max_group].index[-1])

    if streak_idx[1] - streak_idx[0] > 400:
        print(f'{sub_id} has {streak_idx[1] - streak_idx[0]} NaNs in {nan_col} during {task_name}')

    return data, streak_idx