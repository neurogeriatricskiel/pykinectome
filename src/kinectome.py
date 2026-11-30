"""
kinectome.py — Compute and save kinectomes.
============================================

A kinectome is the matrix of pairwise correlations between the kinematic
signals of all tracked body segments within one gait-cycle window. This
module runs Step 1 of the pipeline:

1. Build the clinical group and the control pool (``groups.define_groups``).
2. For every subject / task / tracking system / run:
   a. load the raw motion data (``DATA_LOADER_CLASS``),
   b. detect gait events on the raw data (Bonci et al. 2022),
   c. preprocess (trim, merge clusters, gap-fill, filter, differentiate),
   d. split into gait-cycle windows, rotate each window into its walking
      direction and resample it to ``CYCLE_LENGTH`` samples,
   e. compute one kinectome per window,
   f. reorder rows/columns by less- and more-affected body side,
   g. save each kinectome as a ``.npy`` file in
      ``KINECTOME_SAVE_PATH/sub-<id>/``.

All analysis steps read the kinectomes from ``KINECTOME_SAVE_PATH``, so this
step only needs to run once.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import interpolate
from statsmodels.stats.dist_dependence_measures import distance_correlation
from tqdm import tqdm

from src.data_utils import data_loader, groups
from src.data_utils.select_subjects import subject_number
from src.preprocessing.align import rotate_to_heading, window_heading
from src.preprocessing.preprocessing import all_preprocessing


# =============================================================================
# Gait cycles
# =============================================================================

def find_full_leftRight_cycles(events: pd.DataFrame, data: pd.DataFrame):
    """Build overlapping gait-cycle windows from pre-detected gait events.

    Each window spans from a right initial contact (IC) to the second
    following left IC, so it contains one complete left and one complete
    right gait cycle. Consecutive windows overlap because the algorithm
    advances one right IC at a time.

    Parameters
    ----------
    events : pd.DataFrame
        Events table as returned by ``data_loader.detect_gait_events_from_data``.
        Must have columns ``onset`` and ``event_type`` with values ``'start'``,
        ``'stop'``, ``'initial_contact_left'``, ``'initial_contact_right'``.
        Onset values are in full-signal (untrimmed) frame space.
    data : pd.DataFrame
        Preprocessed (trimmed) motion data. Used only to check that window end
        frames do not exceed the data length.

    Returns
    -------
    gait_cycles : list[tuple[int, int]]
        ``(start_frame, end_frame)`` pairs in 0-based trimmed-data frame space.
    start_onset : int
        Walking-window start frame in the original untrimmed signal. Used to
        label the saved kinectome files.
    """
    start_onset = int(events.loc[events['event_type'] == 'start', 'onset'].values[0])
    stop_onset = int(events.loc[events['event_type'] == 'stop', 'onset'].values[0])

    # Shift IC indices to trimmed-data frame space (0-based from start_onset)
    events = events.copy()
    events['onset'] = events['onset'] - start_onset
    valid_events = events[(events['onset'] >= 0) & (events['onset'] <= (stop_onset - start_onset))]

    icl = valid_events.loc[valid_events['event_type'] == 'initial_contact_left', 'onset'].to_numpy()
    icr = valid_events.loc[valid_events['event_type'] == 'initial_contact_right', 'onset'].to_numpy()

    gait_cycles = []
    for start_cycle in icr[:-1]:
        later_left = icl[icl > start_cycle]
        if len(later_left) < 2:
            break
        end_cycle = later_left[1]
        if end_cycle <= len(data):
            gait_cycles.append((int(start_cycle), int(end_cycle)))

    return gait_cycles, start_onset


# =============================================================================
# Correlation measures
# =============================================================================

def timelag_cross_correlation_matrix(data: pd.DataFrame, marker_list: list):
    """Compute the maximum normalised cross-correlation between all signal pairs.

    Parameters
    ----------
    data : pd.DataFrame
        Signals of one gait cycle (one column per signal).
    marker_list : list[str]
        Column names to include, in kinectome order.

    Returns
    -------
    corr_matrix : np.ndarray
        Maximum (by absolute value) cross-correlation for each pair; 1 on the
        diagonal.
    lag_matrix : np.ndarray
        Lag at which that maximum occurs, as a percentage of the gait cycle.
        A positive value at ``lag_matrix[i, j]`` means signal j leads signal i
        by that percentage of the gait cycle.
    """
    n_markers = len(marker_list)
    corr_matrix = np.eye(n_markers)
    lag_matrix = np.zeros((n_markers, n_markers))

    gait_cycle_frames = len(data)

    for i in range(n_markers):
        for j in range(i + 1, n_markers):  # upper triangle only (symmetric)
            sig1, sig2 = data[marker_list[i]].values, data[marker_list[j]].values

            corr = np.correlate(sig1 - sig1.mean(), sig2 - sig2.mean(), mode='full')
            corr /= np.sqrt(np.sum((sig1 - sig1.mean())**2) * np.sum((sig2 - sig2.mean())**2))

            lags = np.arange(-len(sig1) + 1, len(sig1))
            max_idx = np.argmax(np.abs(corr))

            lag_percentage = (lags[max_idx] / gait_cycle_frames) * 100
            corr_matrix[i, j] = corr_matrix[j, i] = corr[max_idx]
            lag_matrix[i, j] = round(lag_percentage, 0)
            lag_matrix[j, i] = round(-lag_percentage, 0)

    return corr_matrix, lag_matrix


def distance_correlation_matrix(data: pd.DataFrame, markers_list: list):
    """Compute the distance correlation between all signal pairs."""
    return np.array([[distance_correlation(data[m1], data[m2]) for m2 in markers_list]
                     for m1 in markers_list])


def correlation_matrices(cycle_data: pd.DataFrame, columns: list, method: str):
    """Correlation (and, for ``'cross'``, lag) matrix of the given columns."""
    if method == 'dcor':
        return distance_correlation_matrix(cycle_data[columns], columns), None
    if method == 'cross':
        return timelag_cross_correlation_matrix(cycle_data[columns], columns)
    if method == 'pears':
        return cycle_data[columns].corr(method='pearson').to_numpy(), None
    raise ValueError(f"Unknown CORRELATION '{method}'. Expected 'pears', 'cross' or 'dcor'.")


# =============================================================================
# Kinectome computation
# =============================================================================

def resample(cycle_data: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Linearly resample every column of one gait-cycle window to ``n_samples``."""
    original = np.arange(len(cycle_data))
    target = np.linspace(0, len(cycle_data) - 1, n_samples)
    return pd.DataFrame({col: interpolate.interp1d(original, cycle_data[col].to_numpy(),
                                                   kind='linear')(target)
                         for col in cycle_data.columns})


def calculate_kinectome(data: pd.DataFrame, pelvis_xy: np.ndarray, events: pd.DataFrame,
                        sub_id: str, task_name: str, run: str, tracksys: str,
                        kinematics: str, marker_list: list, full_kinectomes: bool,
                        correlation_method: str, demographics_row: pd.DataFrame):
    """Compute and save the kinectomes of all gait cycles of one subject/task/run.

    For every gait-cycle window: rotate into the walking direction of the
    window (``align.rotate_to_heading``), resample to ``CYCLE_LENGTH``
    samples, compute the correlation matrix, reorder it by less-/more-affected
    side and save it. Windows with any missing sample, or without a defined
    walking direction, are skipped (and counted), so every saved kinectome
    covers the whole body.

    Parameters
    ----------
    data : pd.DataFrame
        Kinematic signals from ``all_preprocessing`` (lab frame, one row per
        frame of the trimmed recording).
    pelvis_xy : np.ndarray
        Horizontal pelvis centre per row of ``data``.
    events : pd.DataFrame
        Gait events (columns ``onset``, ``event_type``) detected on the raw data.
    sub_id, task_name, tracksys : str
        Identifiers used in the file names.
    run : str or None
        Medication condition (``'on'``/``'off'``), or ``None`` (no
        ``run-`` token in the file name).
    kinematics : str
        ``'pos'``, ``'vel'`` or ``'acc'``.
    marker_list : list[str]
        Ordered marker names (``MARKER_LIST``).
    full_kinectomes : bool
        True: one combined kinectome (all markers x AP/ML/V). False: separate
        AP, ML and V kinectomes (n_markers x n_markers x 3).
    correlation_method : str
        ``'pears'``, ``'cross'`` (also saves the time-lag matrices) or ``'dcor'``.
    demographics_row : pd.DataFrame
        Demographics row(s) of the subject (for the affected side).

    Returns
    -------
    int
        Number of saved kinectomes.
    """
    from config import CYCLE_LENGTH, KINECTOME_SAVE_PATH

    gait_cycles, start_onset = find_full_leftRight_cycles(events, data)

    K = kinematics.upper()
    axes = ['x', 'y', 'z']   # AP, ML, V after rotation
    ordered_columns = [f"{m}_{K}_{ax}" for m in marker_list for ax in axes]
    missing_cols = [c for c in ordered_columns if c not in data.columns]
    if missing_cols:
        print(f"  Missing columns {missing_cols} for sub-{sub_id}, task-{task_name}. Skipping.")
        return 0

    out_dir = Path(KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    reorder_idx = affected_side_order(marker_list, demographics_row, full_kinectomes)
    # Sorting by side relabels left and right markers, i.e. it mirrors the body
    # when the more-affected side is the right one. A mirror image also reverses
    # the ML axis, so ML is negated then: ML always points towards the
    # more-affected side of the pelvis/lower limbs (one rule per participant,
    # also for the arms when their more-affected side differs). This changes the
    # sign of AP x ML and ML x V correlations of full kinectomes only;
    # directional kinectomes (ML x ML) are unchanged.
    mirror_ml = more_affected_sides(demographics_row)[1] == 'right'
    ml_columns = [f"{m}_{K}_y" for m in marker_list]

    run_token = f"_run-{run}" if run else ""
    full_token = "_full" if full_kinectomes else ""
    n_saved, n_missing, n_heading = 0, 0, 0

    for start, end in tqdm(gait_cycles, desc=f"---Subject: {sub_id}, Task: {task_name}---"):
        window = data.iloc[start:end][ordered_columns]
        if window.isna().any().any():
            n_missing += 1
            continue
        heading = window_heading(pelvis_xy, start, end)
        if heading is None:
            n_heading += 1
            continue

        cycle = resample(rotate_to_heading(window, heading), CYCLE_LENGTH)
        if mirror_ml:
            cycle[ml_columns] = -cycle[ml_columns]

        if full_kinectomes:
            corr, lag = correlation_matrices(cycle, ordered_columns, correlation_method)
            corr = corr[np.ix_(reorder_idx, reorder_idx)]
            lag = None if lag is None else lag[np.ix_(reorder_idx, reorder_idx)]
        else:
            n = len(marker_list)
            corr = np.zeros((n, n, 3))
            lag = np.zeros((n, n, 3)) if correlation_method == 'cross' else None
            for d, ax in enumerate(axes):
                cols = [f"{m}_{K}_{ax}" for m in marker_list]
                c_d, l_d = correlation_matrices(cycle, cols, correlation_method)
                corr[:, :, d] = c_d
                if lag is not None:
                    lag[:, :, d] = l_d
            corr = corr[np.ix_(reorder_idx, reorder_idx, [0, 1, 2])]
            lag = None if lag is None else lag[np.ix_(reorder_idx, reorder_idx, [0, 1, 2])]

        # e.g. sub-pp065_task-walkStroop_run-on_tracksys-omc_acc_kinct1234-1456_pears_full.npy
        # (window bounds in frames of the untrimmed recording)
        stem = (f"sub-{sub_id}_task-{task_name}{run_token}_tracksys-{tracksys}_{kinematics}"
                f"_kinct{start + start_onset}-{end + start_onset}")
        np.save(out_dir / f"{stem}_{correlation_method}{full_token}.npy", corr)
        if lag is not None:
            np.save(out_dir / f"{stem}_time_lag{full_token}.npy", lag)
        n_saved += 1

    if n_missing or n_heading:
        print(f"  sub-{sub_id}, task-{task_name}: {n_saved} kinectomes saved; skipped "
              f"{n_missing} window(s) with missing samples and {n_heading} without a "
              f"walking direction.")
    return n_saved


def _already_computed(sub_id, task_name, tracksys, run, kinematics, full, correlation_method):
    """True if matching kinectomes of this subject/task already exist."""
    from config import KINECTOME_SAVE_PATH
    sub_dir = Path(KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
    if not sub_dir.exists():
        return False
    for f in sub_dir.iterdir():
        info = data_loader.parse_kinectome_filename(f.name)
        if (info is not None and info['kind'] == 'corr' and info['task'] == task_name
                and info['tracksys'] == tracksys and info['kinematics'] == kinematics
                and info['method'] == correlation_method and info['full'] == bool(full)
                and info['run'] == run):
            return True
    return False


def calculate_all_kinectomes(diagnosis, kinematics_list, task_names, tracking_systems, runs,
                             pd_on, raw_data_path, fs, marker_list, full,
                             correlation_method) -> None:
    """Compute and save kinectomes for all subjects (pipeline Step 1).

    Iterates over the clinical group and the control pool, kinematic
    signals, tasks, tracking systems and (clinical group only) medication
    conditions; loads, preprocesses and splits the motion data into gait
    cycles; and saves one kinectome per gait cycle. Subject/task
    combinations whose kinectomes already exist in ``KINECTOME_SAVE_PATH``
    are skipped (delete them to recompute).

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) defining the clinical group.
    kinematics_list : list[str]
        Kinematic signals: ``'pos'``, ``'vel'`` and/or ``'acc'``.
    task_names : list[str]
        Walking tasks to process.
    tracking_systems : list[str]
        Tracking systems to process (e.g. ``['omc']``).
    runs : list[str]
        Medication conditions of the clinical group (e.g. ``['on']``).
        Subjects in ``pd_on`` are always processed as ``'on'``; controls have
        no condition.
    pd_on : list[str]
        Clinical subjects measured ON whose raw file names lack ``run-on``.
    raw_data_path : str or Path
        Root of the raw motion data (passed to ``DATA_LOADER_CLASS``).
    fs : float
        Sampling frequency in Hz.
    marker_list : list[str]
        Ordered marker names to include in the kinectome.
    full : bool
        True for full kinectomes, False for directional ones.
    correlation_method : str
        ``'pears'``, ``'cross'`` or ``'dcor'``.
    """
    from config import DATA_LOADER_CLASS

    loader = DATA_LOADER_CLASS(raw_data_path=raw_data_path)
    clinical_ids, control_ids = groups.define_groups(diagnosis)

    for sub_id in clinical_ids + control_ids:
        if sub_id in clinical_ids:
            sub_runs = list(dict.fromkeys(groups.run_for_subject(sub_id, r, clinical_ids, pd_on)
                                          for r in runs))
        else:
            sub_runs = [None]
        for kinematics in kinematics_list:
            for task_name in task_names:
                for tracksys in tracking_systems:
                    for run in sub_runs:
                        if _already_computed(sub_id, task_name, tracksys, run, kinematics,
                                             full, correlation_method):
                            print(f"  Skipping sub-{sub_id}, task-{task_name}, run-{run} — "
                                  f"kinectomes already exist.")
                            continue

                        data = loader.load_raw_data(sub_id, task_name, tracksys, run)
                        if data is None:
                            continue

                        # Gait events on the raw data (cone columns still present)
                        try:
                            events = data_loader.detect_gait_events_from_data(data, fs=fs)
                        except (KeyError, ValueError) as e:
                            print(f"  Skipping sub-{sub_id}, task-{task_name}: {e}")
                            continue
                        if events is None or events.empty:
                            print(f"  Event detection failed for sub-{sub_id}, task-{task_name}. Skipping.")
                            continue

                        start = int(events.loc[events['event_type'] == 'start', 'onset'].values[0])
                        stop = int(events.loc[events['event_type'] == 'stop', 'onset'].values[0])

                        signals, pelvis_xy = all_preprocessing(
                            data, sub_id, task_name, run, tracksys, kinematics, fs,
                            frame_start=start, frame_end=stop,
                        )
                        if signals is None:
                            continue

                        calculate_kinectome(
                            signals, pelvis_xy, events, sub_id, task_name, run, tracksys,
                            kinematics, marker_list, full, correlation_method,
                            find_demographics_row(sub_id, run),
                        )


# =============================================================================
# More-/less-affected side
# =============================================================================

_UPDRS_UPPER = {
    'right': ['updrs_3_3_rigidity_rue', 'updrs_3_4_finger_taps_r',
              'updrs_3_5_hand_movement_r', 'updrs_3_6_pro_sub_hand_r'],
    'left':  ['updrs_3_3_rigidity_lue', 'updrs_3_4_finger_taps_l',
              'updrs_3_5_hand_movement_l', 'updrs_3_6_pro_sub_hand_l'],
}
_UPDRS_LOWER = {
    'right': ['updrs_3_3_rigidity_rle', 'updrs_3_7_foot_tap_r', 'updrs_3_8_leg_agility_r'],
    'left':  ['updrs_3_3_rigidity_lle', 'updrs_3_7_foot_tap_l', 'updrs_3_8_leg_agility_l'],
}


def more_affected_sides(demographics_row):
    """More-affected side (``'left'``/``'right'``) of the upper limbs and of
    the pelvis/lower limbs.

    **UPDRS mode** (all UPDRS III item columns present and not all missing):
    the side with the higher sum of items 3.3-3.6 (upper limbs) or 3.3, 3.7,
    3.8 (lower limbs) is more affected. On a tie, the non-dominant side
    (``handedness``: 0 = right-handed, 1 = left-handed; missing or other
    values = right-handed) is more affected.

    **Default mode** (no UPDRS data, e.g. controls): ``AFFECTED_SIDE_DEFAULT``.

    Returns
    -------
    upper_ma, lower_ma : str
    """
    from config import AFFECTED_SIDE_DEFAULT

    cols = [c for d in (_UPDRS_UPPER, _UPDRS_LOWER) for side in d.values() for c in side]
    has_updrs = (demographics_row is not None and not demographics_row.empty
                 and all(c in demographics_row.columns for c in cols)
                 and not demographics_row[cols].isnull().all().all())
    if not has_updrs:
        return AFFECTED_SIDE_DEFAULT, AFFECTED_SIDE_DEFAULT

    handedness = 'right'
    if 'handedness' in demographics_row.columns:
        h = demographics_row['handedness'].iloc[0]
        if h == 1:
            handedness = 'left'

    def side(items):
        left = demographics_row[items['left']].sum().sum()
        right = demographics_row[items['right']].sum().sum()
        if left > right:
            return 'left'
        if right > left:
            return 'right'
        return 'left' if handedness == 'right' else 'right'   # tie: non-dominant side

    return side(_UPDRS_UPPER), side(_UPDRS_LOWER)


def affected_side_order(marker_list, demographics_row, full):
    """Row/column order of a kinectome sorted by less- and more-affected side.

    Markers keep the order of ``marker_list``, except that every left/right
    pair (``l_<name>`` / ``r_<name>``) becomes (less-affected, more-affected)
    at the position of its first member. Pairs whose name is in
    ``UPPER_LIMB_MARKERS`` follow the upper-limb side, all others the
    lower-limb side (``more_affected_sides``). The result matches
    ``MARKER_LIST_AFFECT``.

    Parameters
    ----------
    marker_list : list[str]
        ``MARKER_LIST`` (column order of the computed kinectome).
    demographics_row : pd.DataFrame
        Demographics row(s) of the subject.
    full : bool
        Full kinectome (3 rows per marker, AP/ML/V) or directional.

    Returns
    -------
    list[int]
        Indices to reorder the rows and columns of the kinectome.
    """
    from config import UPPER_LIMB_MARKERS

    upper_ma, lower_ma = more_affected_sides(demographics_row)
    pos = {m: i for i, m in enumerate(marker_list)}
    order, seen = [], set()
    for m in marker_list:
        if m[:2] not in ('l_', 'r_'):
            order.append(pos[m])
            continue
        name = m[2:]
        if name in seen:
            continue
        seen.add(name)
        if f'l_{name}' not in pos or f'r_{name}' not in pos:
            raise ValueError(f"Marker '{m}' has no partner on the other side in MARKER_LIST.")
        ma = upper_ma if name in UPPER_LIMB_MARKERS else lower_ma
        la = 'right' if ma == 'left' else 'left'
        order += [pos[f'{la[0]}_{name}'], pos[f'{ma[0]}_{name}']]

    if full:
        return [3 * i + d for i in order for d in range(3)]
    return order


def find_demographics_row(sub_id, run):
    """Return the demographics row(s) of one subject.

    Parameters
    ----------
    sub_id : str
        Subject identifier (e.g. ``'pp008'``).
    run : str or None
        Medication condition (``'on'``/``'off'``) for clinical subjects, or
        ``None`` for controls.

    Returns
    -------
    pd.DataFrame
        Matching rows of the demographics file, filtered by
        ``MEDICATION_COLUMN`` when ``run`` is given.
    """
    from config import MEDICATION_COLUMN, SUBJECT_ID_PREFIX
    demographics_df = groups.read_demographics()
    subject_rows = demographics_df[demographics_df['id'] == subject_number(sub_id, SUBJECT_ID_PREFIX)]

    if run is None or MEDICATION_COLUMN is None or MEDICATION_COLUMN not in subject_rows.columns:
        return subject_rows

    return subject_rows[subject_rows[MEDICATION_COLUMN].astype(str).str.lower() == str(run).lower()]
