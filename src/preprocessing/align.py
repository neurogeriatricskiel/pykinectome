"""
align.py — Rotation of marker data into the walking direction.

Every gait-cycle window is rotated about the vertical axis so that

- x points in the walking direction of that window (anterior-posterior, AP),
- y points to the participant's left (medio-lateral, ML),
- z stays vertical (V).

The walking direction of a window is the horizontal displacement of the
pelvis centre from the first to the last frame of the window. Because the
rotation is proper (no mirroring) and defined per window, the sign of the
AP and ML axes is the same in every window, whichever way the participant
walks through the lab (e.g. back-and-forth walking with turns).
"""

import numpy as np
import pandas as pd


def pelvis_centre_xy(position_data: pd.DataFrame, pelvis_markers: list) -> np.ndarray:
    """Mean horizontal position of the pelvis markers per frame, shape (N, 2)."""
    x = position_data[[f'{m}_POS_x' for m in pelvis_markers]].mean(axis=1, skipna=False)
    y = position_data[[f'{m}_POS_y' for m in pelvis_markers]].mean(axis=1, skipna=False)
    return np.column_stack([x.to_numpy(), y.to_numpy()])


def window_heading(pelvis_xy: np.ndarray, start: int, end: int) -> np.ndarray | None:
    """Unit vector of the pelvis displacement between frames ``start`` and
    ``end - 1``, or None if it cannot be determined (missing data, no
    displacement)."""
    disp = pelvis_xy[end - 1] - pelvis_xy[start]
    norm = np.linalg.norm(disp)
    if not np.isfinite(norm) or norm == 0:
        return None
    return disp / norm


def rotate_to_heading(data: pd.DataFrame, heading: np.ndarray) -> pd.DataFrame:
    """Rotate the horizontal components of every marker so that x points
    along ``heading`` and y to the left of it (z unchanged).

    Works for any signal with ``<marker>_<SIG>_x/_y`` columns (positions,
    velocities, accelerations).
    """
    c, s = heading
    rotated = data.copy()
    for x_col in [col for col in data.columns if col.endswith('_x')]:
        y_col = x_col[:-2] + '_y'
        if y_col not in data.columns:
            continue
        x, y = data[x_col].to_numpy(), data[y_col].to_numpy()
        rotated[x_col] = c * x + s * y
        rotated[y_col] = -s * x + c * y
    return rotated
