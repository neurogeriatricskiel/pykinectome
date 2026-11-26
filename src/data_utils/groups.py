"""
groups.py — Group definition and age matching.
===============================================

- ``define_groups``: clinical group and control pool (Step 1 computes
  kinectomes for both).
- ``get_matched_groups_for_task``: age-matched groups restricted to subjects
  with saved kinectomes. This is the single source of group membership for
  all analysis modules.
- ``clinical_group_name`` / ``CONTROL_GROUP``: group labels used in all
  outputs.
- ``run_for_subject``: the medication condition under which a subject's
  files are stored.
- ``read_demographics``: the demographics table (cached).
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data_utils import select_subjects

CONTROL_GROUP = "Control"


def clinical_group_name(diagnosis):
    """Name of the clinical group: first DIAGNOSIS column without the
    ``diagnosis_`` prefix, capitalised (``'diagnosis_parkinson'`` ->
    ``'Parkinson'``)."""
    col = diagnosis[0] if isinstance(diagnosis, (list, tuple)) else diagnosis
    name = col[len("diagnosis_"):] if col.startswith("diagnosis_") else col
    return name.capitalize()


@lru_cache(maxsize=None)
def _read_demographics_cached(path_str):
    path = Path(path_str)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path)
    return pd.read_excel(path)


def read_demographics():
    """The demographics table at ``config.DEMOGRAPHICS_PATH`` (read once)."""
    from config import DEMOGRAPHICS_PATH
    return _read_demographics_cached(str(DEMOGRAPHICS_PATH)).copy()


def run_for_subject(sub_id, run, clinical_ids, pd_on=()):
    """Medication condition under which a subject's files are stored.

    ``'on'`` for subjects in ``PD_ON``, ``None`` for anyone who is not in the
    clinical group (controls have no condition), otherwise ``run``.
    """
    if sub_id in pd_on:
        return 'on'
    if sub_id not in clinical_ids:
        return None
    return run


def define_groups(diagnosis):
    """Return the clinical group and the control pool.

    Behaviour is controlled by ``GROUP_MODE`` in ``config.py``:

    ``"auto"``
        Clinical group = participants with a 1 in any ``DIAGNOSIS`` column
        (measured in ``RUN[0]`` if ``MEDICATION_COLUMN`` is set); control
        pool = participants with a 1 in any ``CONTROL_COLUMNS`` column.

    ``"manual"``
        ``TREATMENT_IDS`` and ``CONTROL_IDS`` from ``config.py``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column names (e.g. ``['diagnosis_parkinson']``).
        Only used in ``"auto"`` mode.

    Returns
    -------
    treatment_ids : list[str]
    control_pool_ids : list[str]
        All candidate controls; the age-matched subset is chosen per task in
        ``get_matched_groups_for_task``.
    """
    from config import (CONTROL_COLUMNS, CONTROL_IDS, GROUP_MODE, MEDICATION_COLUMN,
                        RUN, SUBJECT_ID_PREFIX, TREATMENT_IDS)

    if GROUP_MODE == "manual":
        if not TREATMENT_IDS or not CONTROL_IDS:
            raise ValueError("GROUP_MODE is 'manual' but TREATMENT_IDS and/or CONTROL_IDS "
                             "are empty in config.py.")
        return list(TREATMENT_IDS), list(CONTROL_IDS)

    if GROUP_MODE != "auto":
        raise ValueError(f"GROUP_MODE in config.py must be 'auto' or 'manual', got '{GROUP_MODE}'.")

    demographics_df = read_demographics()
    treatment_ids = select_subjects.select_subjects_ids(
        demographics_df, diagnosis, run=RUN[0], medication_column=MEDICATION_COLUMN,
        prefix=SUBJECT_ID_PREFIX,
    )
    control_ids = select_subjects.select_subjects_ids(
        demographics_df, CONTROL_COLUMNS, prefix=SUBJECT_ID_PREFIX,
    )
    overlap = set(treatment_ids) & set(control_ids)
    if overlap:
        print(f"  WARNING: {len(overlap)} participant(s) are in both groups and are "
              f"removed from the control pool: {sorted(overlap)}")
        control_ids = [c for c in control_ids if c not in overlap]
    return treatment_ids, control_ids


def has_kinectomes(sub_id, task, kinectome_dir=None):
    """True if ``sub_id`` has saved kinectomes for ``task`` that match the
    current KINEMATICS, TRACKING_SYSTEMS, FULL and CORRELATION settings."""
    from config import CORRELATION, FULL, KINECTOME_SAVE_PATH, KINEMATICS, TRACKING_SYSTEMS
    from src.data_utils.data_loader import parse_kinectome_filename
    d = Path(kinectome_dir or KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
    if not d.exists():
        return False
    for f in d.iterdir():
        info = parse_kinectome_filename(f.name)
        if (info is not None and info["task"] == task and info["kind"] == "corr"
                and info["tracksys"] == TRACKING_SYSTEMS[0] and info["kinematics"] == KINEMATICS[0]
                and info["full"] == bool(FULL) and info["method"] == CORRELATION):
            return True
    return False


def get_matched_groups_for_task(diagnosis, task_names):
    """Return age-matched subject IDs, restricted to subjects with kinectomes.

    This is the single entry point for group membership used by ALL analysis
    modules.

    Both groups are filtered to subjects with kinectome files in
    ``KINECTOME_SAVE_PATH``. Controls are then matched 1:1 by age to the
    clinical group (greedy nearest-neighbour, without replacement), drawing
    from the control pool of ``define_groups``.

    With ``MATCH_SUBJECTS_ACROSS_TASKS = True`` and more than one task, the
    matching is done once on subjects who have every task, and the same
    roster is used for all tasks. Otherwise each task is matched separately.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) from the demographics file.
    task_names : list[str]
        Tasks to build matched groups for.

    Returns
    -------
    task_disease_ids : dict[str, list[str]]
        ``{task_name: [sub_id, ...]}``.
    task_control_ids : dict[str, list[str]]
        ``{task_name: [sub_id, ...]}``.
    """
    from config import MATCH_SUBJECTS_ACROSS_TASKS, SUBJECT_ID_PREFIX

    disease_sub_ids, control_pool = define_groups(diagnosis)
    demo = read_demographics()

    task_disease_ids = {}
    task_control_ids = {}

    # ── Cross-task matching ──────────────────────────────────────────────────
    # Match ONCE on the subjects who have EVERY task, then reuse that identical
    # roster for all tasks, so a task-to-task comparison is within-subject.
    if MATCH_SUBJECTS_ACROSS_TASKS and len(task_names) > 1:
        avail_disease = [s for s in disease_sub_ids
                         if all(has_kinectomes(s, t) for t in task_names)]
        avail_controls_pool = [s for s in control_pool
                               if all(has_kinectomes(s, t) for t in task_names)]
        matched = select_subjects.age_match_controls(
            demo, control_ids=avail_controls_pool, treatment_ids=avail_disease,
            prefix=SUBJECT_ID_PREFIX,
        )
        print(f"  Cross-task match over {task_names}: disease n={len(avail_disease)}, "
              f"control n={len(matched)} (age-matched from "
              f"{len(avail_controls_pool)} controls with all tasks)")
        for task in task_names:
            task_disease_ids[task] = list(avail_disease)
            task_control_ids[task] = list(matched)
        return task_disease_ids, task_control_ids

    # ── Per-task matching ────────────────────────────────────────────────────
    for task in task_names:
        avail_disease = [s for s in disease_sub_ids if has_kinectomes(s, task)]
        avail_controls_pool = [s for s in control_pool if has_kinectomes(s, task)]

        matched = select_subjects.age_match_controls(
            demo, control_ids=avail_controls_pool, treatment_ids=avail_disease,
            prefix=SUBJECT_ID_PREFIX,
        )

        task_disease_ids[task] = avail_disease
        task_control_ids[task] = matched

        print(f"  Task {task}: disease n={len(avail_disease)}, "
              f"control n={len(matched)} (age-matched from {len(avail_controls_pool)} available)")

    return task_disease_ids, task_control_ids
