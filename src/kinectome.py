"""
kinectome.py — Compute and save kinectomes.
============================================

A kinectome is the matrix of pairwise correlations between the kinematic
signals of all tracked body segments within one gait cycle. This module runs
Step 1 of the pipeline:

1. Build the clinical and control groups (``groups.define_groups``).
2. For every subject / task / tracking system / run:
   a. load the raw motion data,
   b. detect gait events on the raw data (Bonci et al. 2022),
   c. preprocess (trim, gap-fill, filter, rotate, differentiate),
   d. split into gait cycles and resample each cycle to 500 samples,
   e. compute one kinectome per gait cycle,
   f. reorder rows/columns by more- and less-affected body side,
   g. save each kinectome as a ``.npy`` file.

Kinectomes are saved to ``BASE_PATH/derived_data/sub-<id>/kinectomes/`` and
to ``KINECTOME_SAVE_PATH/sub-<id>/``. All analysis steps read them from
``KINECTOME_SAVE_PATH``, so this step only needs to run once.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import interpolate
from statsmodels.stats.dist_dependence_measures import distance_correlation
from tqdm import tqdm

from src.data_utils import data_loader, groups
from src.preprocessing.preprocessing import all_preprocessing


# =============================================================================
# Gait cycles
# =============================================================================

def find_full_leftRight_cycles(events: pd.DataFrame, data: pd.DataFrame):
    """Build overlapping gait cycle windows from pre-detected gait events.

    Each cycle spans from a right initial contact (IC) to the second subsequent
    left IC, giving one complete left and one complete right gait cycle per
    window. Consecutive windows overlap because the algorithm advances one
    right IC at a time.

    Parameters
    ----------
    events : pd.DataFrame
        Events table as returned by ``data_loader.detect_gait_events_from_data``.
        Must have columns ``onset`` and ``event_type`` with values ``'start'``,
        ``'stop'``, ``'initial_contact_left'``, ``'initial_contact_right'``.
        Onset values are in full-signal (untrimmed) frame space.
    data : pd.DataFrame
        Preprocessed (trimmed) motion capture data. Used only to check that
        cycle end frames do not exceed the data length.

    Returns
    -------
    gait_cycles : list[tuple[int, int]]
        ``(start_frame, end_frame)`` pairs in 0-based trimmed-data frame space.
    start_onset : int
        Walkway gate start frame in the original untrimmed signal. Used to
        label the saved kinectome files.
    """
    start_onset = int(events.loc[events['event_type'] == 'start', 'onset'].values[0])
    stop_onset  = int(events.loc[events['event_type'] == 'stop',  'onset'].values[0])

    # Shift IC indices to trimmed-data frame space (0-based from start_onset)
    events = events.copy()
    events['onset'] = events['onset'] - start_onset

    valid_events = events[
        (events['onset'] >= 0) & (events['onset'] <= (stop_onset - start_onset))
    ]

    icl_indices = valid_events[valid_events['event_type'] == 'initial_contact_left']['onset'].values
    icr_indices = valid_events[valid_events['event_type'] == 'initial_contact_right']['onset'].values

    gait_cycles = []
    i, j = 0, 0

    while i < len(icr_indices) - 1 and j < len(icl_indices) - 1:
        start_cycle = icr_indices[i]
        end_cycle = None

        for j in range(len(icl_indices)):
            if icl_indices[j] > start_cycle:
                if j + 1 < len(icl_indices):
                    end_cycle = icl_indices[j + 1]
                    break

        if end_cycle and start_cycle >= 0 and end_cycle <= len(data):
            gait_cycles.append((int(start_cycle), int(end_cycle)))

        i += 1

    return gait_cycles, start_onset


def segment_data(data: pd.DataFrame, cycle_indices: tuple):
    """Extract the samples of one gait cycle.

    Parameters
    ----------
    data : pd.DataFrame
        Preprocessed motion capture data.
    cycle_indices : tuple[int, int]
        ``(start_index, end_index)`` of the gait cycle.

    Returns
    -------
    pd.DataFrame
        The rows of ``data`` belonging to this gait cycle.
    """
    cycle_data = data[cycle_indices[0]:cycle_indices[1]]

    return cycle_data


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
        Maximum (by absolute value) cross-correlation for each pair.
    lag_matrix : np.ndarray
        Lag at which that maximum occurs, as a percentage of the gait cycle.
        A positive value at ``lag_matrix[i, j]`` means signal j leads signal i
        by that percentage of the gait cycle.
    """
    n_markers = len(marker_list)
    corr_matrix = np.zeros((n_markers, n_markers))
    lag_matrix = np.zeros((n_markers, n_markers))

    gait_cycle_frames = len(data)

    for i in range(n_markers):
        for j in range(i + 1, n_markers):  # upper triangle only (symmetric)
            sig1, sig2 = data[marker_list[i]].values, data[marker_list[j]].values

            # Normalised cross-correlation
            corr = np.correlate(sig1 - sig1.mean(), sig2 - sig2.mean(), mode='full')
            corr /= np.sqrt(np.sum((sig1 - sig1.mean())**2) * np.sum((sig2 - sig2.mean())**2))

            # Maximum correlation and the corresponding lag
            lags = np.arange(-len(sig1) + 1, len(sig1))
            max_idx = np.argmax(np.abs(corr))

            corr_matrix[i, j] = corr[max_idx]

            # Lag as a percentage of the gait cycle
            lag_percentage = (lags[max_idx] / gait_cycle_frames) * 100
            lag_matrix[i, j] = round(lag_percentage, 0)

            # Mirror into the lower triangle
            corr_matrix[j, i] = corr[max_idx]
            lag_matrix[j, i] = round(-lag_percentage, 0)

    return corr_matrix, lag_matrix


def distance_correlation_matrix(data: pd.DataFrame, markers_list: list):
    """Compute the distance correlation between all signal pairs.

    Parameters
    ----------
    data : pd.DataFrame
        Signals of one gait cycle (one column per signal).
    markers_list : list[str]
        Column names to include, in kinectome order.

    Returns
    -------
    np.ndarray
        Distance correlation matrix.
    """
    dcor = np.array([[distance_correlation(data[m1], data[m2]) for m2 in markers_list] for m1 in markers_list])

    return dcor


# =============================================================================
# Kinectome computation
# =============================================================================

def calculate_kinectome(data: pd.DataFrame, events: pd.DataFrame,
                        sub_id: str, task_name: str, run: str, tracksys: str,
                        kinematics: str, base_path: str,
                        marker_list: list, full_kinectomes: bool,
                        correlation_method: str):
    """Compute and save the kinectomes of all gait cycles of one subject/task/run.

    Every gait cycle is resampled to 500 samples before the correlation
    matrix is computed. A cycle is skipped if any marker in ``marker_list``
    is missing, so every saved kinectome covers the whole body.

    Parameters
    ----------
    data : pd.DataFrame
        Preprocessed motion capture data (trimmed, gap-filled, rotated,
        differentiated).
    events : pd.DataFrame
        Gait events table with columns ``onset`` and ``event_type``, detected
        on the raw data in ``calculate_all_kinectomes``.
    sub_id : str
        Subject identifier (e.g. ``'pp065'``).
    task_name : str
        Task name (e.g. ``'walkStroop'``).
    run : str or None
        Run condition (``'on'``, ``'off'``, or ``None`` for controls).
    tracksys : str
        Tracking system (e.g. ``'omc'``).
    kinematics : str
        Kinematic signal used: ``'pos'``, ``'vel'``, or ``'acc'``.
    base_path : str or Path
        Root data directory. Kinectomes are saved under
        ``base_path/derived_data/sub-<id>/kinectomes/``.
    marker_list : list[str]
        Ordered list of marker names to include in the kinectome.
    full_kinectomes : bool
        If True, compute one combined kinectome (all directions, 66 x 66).
        If False, compute separate AP, ML and V kinectomes (22 x 22 x 3).
    correlation_method : str
        ``'pears'`` (Pearson), ``'cross'`` (maximum cross-correlation; also
        saves the corresponding time-lag matrices) or ``'dcor'`` (distance
        correlation).

    Returns
    -------
    None
        Kinectomes are saved to disk as ``.npy`` files.
    """
    from config import KINECTOME_SAVE_PATH

    gait_cycles, start_onset = find_full_leftRight_cycles(events, data)

    for cycle_indices in tqdm(gait_cycles, desc=f"---Subject: {sub_id}, Task: {task_name}---"):

        gait_cycle_data = segment_data(data, cycle_indices)

        # Resample every gait cycle to the same length before computing
        original_length = len(gait_cycle_data)
        target_length = 500

        original_indices = np.arange(original_length)
        target_indices = np.linspace(0, original_length-1, target_length)

        interpolated_data = {}
        for column in gait_cycle_data.columns:
            f = interpolate.interp1d(original_indices, gait_cycle_data[column], kind='linear')
            interpolated_data[column] = f(target_indices)

        gait_cycle_data = pd.DataFrame(interpolated_data)

        # A marker is only usable if its x, y and z columns are all present.
        K = kinematics.upper()
        present_markers = [
            m for m in marker_list
            if all(f"{m}_{K}_{ax}" in gait_cycle_data.columns for ax in ("x", "y", "z"))
        ]

        # Guarantee whole-body kinectomes: if ANY requested marker is missing or
        # incomplete, skip this cycle entirely rather than save a reduced matrix.
        missing_markers = [m for m in marker_list if m not in present_markers]
        if missing_markers:
            print(f"  Missing/incomplete markers for sub-{sub_id}, task-{task_name}: "
                  f"{missing_markers} — skipping this cycle to keep kinectomes full-size.")
            continue

        # Order columns by marker_list (marker-major, x/y/z-minor)
        ordered_columns = []
        for marker in marker_list:
            ordered_columns.extend([f"{marker}_{K}_x",
                                    f"{marker}_{K}_y",
                                    f"{marker}_{K}_z"])

        gait_cycle_data = gait_cycle_data[ordered_columns]

        if full_kinectomes:
            # One kinectome over all coordinates (x, y and z together)
            num_markers = len(marker_list)
            all_markers = list(gait_cycle_data.columns)
            correlation_matrix_full = np.zeros((num_markers*3, num_markers*3))
            timelag_matrix_full = np.zeros((num_markers*3, num_markers*3))

            if correlation_method == 'dcor':
                correlation_matrix_full = distance_correlation_matrix(gait_cycle_data[all_markers], all_markers)
            elif correlation_method == 'cross':
                corr_lag_results_full = timelag_cross_correlation_matrix(gait_cycle_data[all_markers], all_markers)
                correlation_matrix_full = corr_lag_results_full[0]
                timelag_matrix_full = corr_lag_results_full[1]
            else:  # default - Pearson's
                correlation_matrix_full = np.array(gait_cycle_data[all_markers].corr(method='pearson', min_periods=1))

        else:
            # Separate kinectomes for the AP (x), ML (y) and V (z) directions
            num_markers = len(marker_list)
            correlation_matrices = np.zeros((num_markers, num_markers, 3))
            timelag_matrices = np.zeros((num_markers, num_markers, 3))

            for i, coord in enumerate([f'_{K}_x', f'_{K}_y', f'_{K}_z']):
                markers = [m + coord for m in marker_list]
                if correlation_method == 'dcor':
                    correlation_matrices[:, :, i] = distance_correlation_matrix(gait_cycle_data[markers], markers)
                elif correlation_method == 'cross':
                    corr_lag_results = timelag_cross_correlation_matrix(gait_cycle_data[markers], markers)
                    correlation_matrices[:, :, i] = corr_lag_results[0]
                    timelag_matrices[:, :, i] = corr_lag_results[1]
                else:  # default - Pearson's
                    correlation_matrices[:, :, i] = gait_cycle_data[markers].corr(method='pearson', min_periods=1)

        # Output directory
        kinectome_path = Path(base_path) / "derived_data" / f"sub-{sub_id}" / "kinectomes"
        kinectome_path.mkdir(parents=True, exist_ok=True)

        # File name, e.g.
        #   sub-pp065_task-walkStroop_run-on_tracksys-omc_acc_kinct1234-1456_pears_full.npy
        # 'run-<run>' is omitted for controls, '_full' for directional kinectomes,
        # and the cycle bounds are given in frames of the untrimmed recording.
        run_token = f"_run-{run}" if run else ""
        full_token = "_full" if full_kinectomes else ""
        method_token = correlation_method if correlation_method in ('dcor', 'cross') else 'pears'
        file_stem = (f"sub-{sub_id}_task-{task_name}{run_token}_tracksys-{tracksys}_{kinematics}"
                     f"_kinct{cycle_indices[0]+start_onset}-{cycle_indices[1]+start_onset}")

        file_name = f"{file_stem}_{method_token}{full_token}.npy"
        file_path = os.path.join(kinectome_path, file_name)

        if correlation_method == 'cross':
            file_name_timeLag = f"{file_stem}_time_lag{full_token}.npy"
            file_path_timeLag = os.path.join(kinectome_path, file_name_timeLag)

        # Reorder rows/columns by more- and less-affected body side
        demographics_row = find_demographics_row(sub_id, run)

        to_be_reordered = correlation_matrix_full if full_kinectomes else correlation_matrices

        reordered_correlation_matrix = reorder_kinectome_by_affected_side(to_be_reordered, marker_list, demographics_row, full_kinectomes)
        np.save(file_path, reordered_correlation_matrix[0])

        if correlation_method == 'cross':
            to_be_reordered_lag = timelag_matrix_full if full_kinectomes else timelag_matrices
            reordered_timelag_matrices = reorder_kinectome_by_affected_side(to_be_reordered_lag, marker_list, demographics_row, full_kinectomes)
            np.save(file_path_timeLag, reordered_timelag_matrices[0])

        # Copy to KINECTOME_SAVE_PATH (read by all analysis steps)
        if KINECTOME_SAVE_PATH is not None:
            local_path = Path(KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
            local_path.mkdir(parents=True, exist_ok=True)
            np.save(local_path / file_name, reordered_correlation_matrix[0])
            if correlation_method == 'cross':
                np.save(local_path / file_name_timeLag, reordered_timelag_matrices[0])


def calculate_all_kinectomes(diagnosis, kinematics_list, task_names, tracking_systems, runs, pd_on, raw_data_path, fs,
                             base_path, marker_list, full, correlation_method) -> None:
    """Compute and save kinectomes for all subjects (pipeline Step 1).

    Iterates over subjects, kinematic signals, tasks, tracking systems and
    runs; loads, preprocesses and splits the motion data into gait cycles;
    and saves one kinectome per gait cycle. Subject/task combinations whose
    kinectomes already exist in ``KINECTOME_SAVE_PATH`` are skipped.

    Special handling:
        - Subjects listed in ``pd_on`` are always processed with ``run='on'``.
        - Control subjects have no medication condition and are saved with
          ``run=None`` (no ``run-`` token in the file name).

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
        Medication conditions for the clinical group (e.g. ``['on']``).
    pd_on : list[str]
        Clinical-group subject IDs measured in the medication-ON condition.
    raw_data_path : str or Path
        Root of the raw (BIDS) motion data.
    fs : float
        Sampling frequency in Hz.
    base_path : str or Path
        Root data directory; kinectomes are saved under ``base_path/derived_data/``.
    marker_list : list[str]
        Ordered marker names to include in the kinectome.
    full : bool
        True for full (66 x 66) kinectomes, False for directional (22 x 22 x 3).
    correlation_method : str
        ``'pears'``, ``'cross'`` or ``'dcor'``.

    Returns
    -------
    None
    """
    from config import KINECTOME_SAVE_PATH
    from src.data_utils.bids_data_loader import BIDSDataLoader

    loader = BIDSDataLoader(base_path=base_path, raw_data_path=raw_data_path)

    disease_sub_ids, matched_control_sub_ids = groups.define_groups(diagnosis)

    for sub_id in disease_sub_ids + matched_control_sub_ids:
        for kinematics in kinematics_list:
            for task_name in task_names:
                for tracksys in tracking_systems:
                    for run in runs:
                        if sub_id in pd_on:
                            run = 'on'

                        # Skip only if kinectomes of the SAME full-ness already exist.
                        # Full kinectomes carry a "_full" suffix; direction-wise ones do not.
                        local_dir = Path(KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
                        run_token = run if run else ""

                        def _matches(f):
                            if not f.endswith(".npy"):
                                return False
                            if not (task_name in f and tracksys in f and kinematics in f
                                    and correlation_method in f):
                                return False
                            # full-ness must match: "_full" present iff we want full
                            is_full_file = "_full" in f
                            if is_full_file != bool(full):
                                return False
                            if run_token:
                                return run_token in f
                            return not any(f"run-{r}" in f for r in ["on", "off"])

                        already_done = local_dir.exists() and any(
                            _matches(p.name) for p in local_dir.iterdir()
                        )
                        if already_done:
                            print(f"  Skipping sub-{sub_id}, task-{task_name} — {'full ' if full else ''}kinectomes already exist.")
                            continue

                        # Load raw data via the data loader
                        data = loader.load_raw_data(sub_id, task_name, tracksys, run)

                        if data is None:
                            continue

                        # Detect gait events on the raw data, while the walkway
                        # cone columns are still present (preprocessing drops them).
                        try:
                            events = data_loader.detect_gait_events_from_data(data, fs=fs)
                        except (KeyError, ValueError) as e:
                            print(f"  Skipping sub-{sub_id}, task-{task_name}: {e}")
                            continue

                        if events is None or events.empty:
                            print(f"  Event detection failed for sub-{sub_id}, task-{task_name}. Skipping.")
                            continue

                        # Walkway gate bounds from the detected events, so trimming
                        # does not re-run the detection
                        _start = int(events.loc[events['event_type'] == 'start', 'onset'].values[0])
                        _stop  = int(events.loc[events['event_type'] == 'stop',  'onset'].values[0])

                        # Preprocess: trim, gap-fill, filter, rotate, differentiate
                        preprocessed_data = all_preprocessing(
                            data, sub_id, task_name, run, tracksys, kinematics, fs,
                            frame_start=_start, frame_end=_stop
                        )

                        if preprocessed_data is None:
                            continue

                        # Controls have no run label in their file names
                        if sub_id in matched_control_sub_ids:
                            run = None

                        # Compute and save kinectomes for every detected gait cycle
                        calculate_kinectome(
                            preprocessed_data, events, sub_id, task_name, run, tracksys,
                            kinematics, base_path,
                            marker_list, full, correlation_method
                        )

    return


# =============================================================================
# More-/less-affected side
# =============================================================================

def reorder_kinectome_by_affected_side(kinectome, marker_list, demographics_row, full):
    """Reorder kinectome markers by more- and less-affected body side.

    Two modes, selected automatically based on available data:

    **UPDRS mode** (PD data with UPDRS III scores):
        The more-affected side is determined by summing UPDRS III scores for
        the upper (3.3, 3.4, 3.5, 3.6) and lower (3.3, 3.7, 3.8) extremities.
        Requires columns ``updrs_3_3_rigidity_rue`` etc. in the demographics file.

    **Left/right mode** (fallback, e.g. controls or no UPDRS data):
        ``AFFECTED_SIDE_DEFAULT`` (``config.py``) is labelled more-affected
        (``_ma``) and the other side less-affected (``_la``).

    Parameters
    ----------
    kinectome : np.ndarray
        Kinectome matrix of shape ``(n_markers, n_markers, 3)`` or
        ``(n_markers*3, n_markers*3)`` for full kinectomes.
    marker_list : list[str]
        Ordered marker names matching the kinectome rows/columns.
    demographics_row : pd.DataFrame
        One-row DataFrame for this subject from the demographics file.
    full : bool
        Whether this is a full (combined-direction) kinectome.

    Returns
    -------
    reordered_kinectome : np.ndarray
    reordered_labels : list[str]
    """
    from config import AFFECTED_SIDE_DEFAULT

    # Detect whether UPDRS columns are available
    updrs_cols = ['updrs_3_3_rigidity_rue', 'updrs_3_4_finger_taps_r',
                  'updrs_3_5_hand_movement_r', 'updrs_3_6_pro_sub_hand_r',
                  'updrs_3_3_rigidity_lue', 'updrs_3_4_finger_taps_l',
                  'updrs_3_5_hand_movement_l', 'updrs_3_6_pro_sub_hand_l',
                  'updrs_3_3_rigidity_rle', 'updrs_3_7_foot_tap_r', 'updrs_3_8_leg_agility_r',
                  'updrs_3_3_rigidity_lle', 'updrs_3_7_foot_tap_l', 'updrs_3_8_leg_agility_l']

    has_updrs = (demographics_row is not None
                 and not demographics_row.empty
                 and all(c in demographics_row.columns for c in updrs_cols)
                 and not demographics_row[updrs_cols].isnull().all().all())

    if has_updrs:
        # ── UPDRS mode ────────────────────────────────────────────────────────
        r_upper = demographics_row[['updrs_3_3_rigidity_rue', 'updrs_3_4_finger_taps_r',
                                     'updrs_3_5_hand_movement_r', 'updrs_3_6_pro_sub_hand_r']].sum().sum()
        l_upper = demographics_row[['updrs_3_3_rigidity_lue', 'updrs_3_4_finger_taps_l',
                                     'updrs_3_5_hand_movement_l', 'updrs_3_6_pro_sub_hand_l']].sum().sum()
        r_lower = demographics_row[['updrs_3_3_rigidity_rle', 'updrs_3_7_foot_tap_r',
                                     'updrs_3_8_leg_agility_r']].sum().sum()
        l_lower = demographics_row[['updrs_3_3_rigidity_lle', 'updrs_3_7_foot_tap_l',
                                     'updrs_3_8_leg_agility_l']].sum().sum()

        handedness_number = demographics_row.get('handedness').sum()
        if handedness_number == 0 or handedness_number == 999:
            handedness = 'right'
        elif handedness_number == 1:
            handedness = 'left'
        elif pd.isna(handedness_number):
            handedness = 'right'
        else:
            handedness = 'right'

    else:
        # ── Left/right mode (no UPDRS data available) ─────────────────────────
        print(f"  No UPDRS data found — using left/right convention "
              f"(affected={AFFECTED_SIDE_DEFAULT}). "
              f"Set AFFECTED_SIDE_DEFAULT in config.py to change.")
        upper_ma = AFFECTED_SIDE_DEFAULT
        upper_la = 'right' if AFFECTED_SIDE_DEFAULT == 'left' else 'left'
        lower_ma = upper_ma
        lower_la = upper_la

    def determine_more_affected(left_metric, right_metric, handedness):
        """Return ``(more_affected, less_affected)`` as ``'left'``/``'right'``.

        The side with the higher UPDRS III sum is more affected. Upper
        extremity: 3.3 (rigidity), 3.4 (finger tapping), 3.5 (hand movements),
        3.6 (pronation/supination). Lower extremity: 3.3 (rigidity),
        3.7 (toe tapping), 3.8 (leg agility).

        If the scores are equal, the dominant hand is taken as the less
        affected side. Without handedness data the person is assumed to be
        right-handed (10.6% of the world's population is left-handed,
        DOI: 10.1037/bul0000229).
        """
        if left_metric > right_metric:
            return 'left', 'right'
        elif right_metric > left_metric:
            return 'right', 'left'
        else:
            # Tie: non-dominant side is considered more affected
            if handedness == 'right':
                return 'left', 'right'
            elif handedness == 'left':
                return 'right', 'left'
            else:  # ambidextrous: default to left = more affected
                return 'left', 'right'

    if has_updrs:
        upper_ma, upper_la = determine_more_affected(l_upper, r_upper, handedness)
        lower_ma, lower_la = determine_more_affected(l_lower, r_lower, handedness)

    def relabel(label):
        """Map a left/right marker name to its more-/less-affected name."""
        upper_markers = ['sho', 'elbl', 'wrist', 'hand']
        lower_markers = ['asis', 'psis', 'th', 'sk', 'ank', 'toe']
        for marker in upper_markers:
            if f'l_{marker}' == label:
                return f'{marker}_ma' if upper_ma == 'left' else f'{marker}_la'
            if f'r_{marker}' == label:
                return f'{marker}_ma' if upper_ma == 'right' else f'{marker}_la'
        for marker in lower_markers:
            if f'l_{marker}' == label:
                return f'{marker}_ma' if lower_ma == 'left' else f'{marker}_la'
            if f'r_{marker}' == label:
                return f'{marker}_ma' if lower_ma == 'right' else f'{marker}_la'
        # Midline markers keep their name
        return label

    # Saved marker order (matches MARKER_LIST_AFFECT in config.py)
    desired_order = [
        'head', 'ster',
        'sho_la', 'sho_ma', 'elbl_la', 'elbl_ma', 'wrist_la', 'wrist_ma', 'hand_la', 'hand_ma',
        'asis_la', 'asis_ma', 'psis_la', 'psis_ma',
        'th_la', 'th_ma', 'sk_la', 'sk_ma', 'ank_la', 'ank_ma', 'toe_la', 'toe_ma'
    ]

    if not full:
        # Directional kinectomes: (n_markers, n_markers, 3)
        relabeled = [relabel(lbl) for lbl in marker_list]
        label_to_index = {label: i for i, label in enumerate(relabeled)}

        # Keep only labels that exist in the data
        valid_order = [label for label in desired_order if label in label_to_index]
        sorted_idx = [label_to_index[label] for label in valid_order]

        reordered_kinectome = kinectome[sorted_idx][:, sorted_idx, :]
        reordered_labels = [relabeled[i] for i in sorted_idx]

        return reordered_kinectome, reordered_labels

    else:
        # Full kinectomes: (n_markers*3, n_markers*3), marker-major / direction-minor
        directions = ['AP', 'ML', 'V']

        marker_to_pos = {marker: i for i, marker in enumerate(marker_list)}
        relabeled_markers = [relabel(marker) for marker in marker_list]

        # Row/column indices in the desired order (three per marker)
        reorder_indices = []
        for marker in desired_order:
            original_markers = []
            for i, relabeled in enumerate(relabeled_markers):
                if relabeled == marker:
                    original_markers.append(marker_list[i])

            if not original_markers:
                continue

            for orig_marker in original_markers:
                orig_pos = marker_to_pos[orig_marker]
                for direction_idx in range(3):
                    reorder_indices.append(orig_pos * 3 + direction_idx)

        reordered_kinectome = kinectome[reorder_indices, :][:, reorder_indices]

        reordered_labels = []
        for marker in desired_order:
            for direction in directions:
                if any(relabeled == marker for relabeled in relabeled_markers):
                    reordered_labels.append(f"{marker}_{direction}")

        return reordered_kinectome, reordered_labels


def find_demographics_row(sub_id, run):
    """Return the demographics row(s) of one subject.

    Parameters
    ----------
    sub_id : str
        Subject identifier in ``pp###`` format (e.g. ``'pp008'``).
    run : str or None
        Medication condition (``'on'``/``'off'``) for clinical subjects, or
        ``None`` for controls.

    Returns
    -------
    pd.DataFrame
        Matching rows of the demographics file (``DEMOGRAPHICS_PATH``),
        filtered by ``med_state`` when ``run`` is given.
    """
    from config import DEMOGRAPHICS_PATH
    demographics_path = Path(DEMOGRAPHICS_PATH)
    if demographics_path.suffix.lower() == '.csv':
        demographics_df = pd.read_csv(demographics_path)
    else:
        demographics_df = pd.read_excel(demographics_path)

    numeric_id = int(sub_id[2:])  # 'pp008' -> 8
    subject_rows = demographics_df[demographics_df['id'] == numeric_id]

    if run is None:
        # Control subject (no run condition)
        return subject_rows

    # Clinical subject: filter by medication state ('ON' / 'OFF')
    run_str = str(run).upper()
    row = subject_rows[subject_rows['med_state'].str.upper() == run_str]

    return row