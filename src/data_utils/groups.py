"""
groups.py — Group definition and age matching.
===============================================

- ``define_groups``: clinical and control subject IDs (used when computing
  kinectomes).
- ``get_matched_groups_for_task``: age-matched groups restricted to subjects
  with saved kinectomes. This is the single source of group matching for all
  analysis modules.
"""

from pathlib import Path

import pandas as pd

from src.data_utils import select_subjects


def define_groups(diagnosis):
    """Return subject ID lists for the clinical group and matched controls.

    Behaviour is controlled by ``GROUP_MODE`` in ``config.py``:

    ``"auto"``
        Groups are derived from the demographics file at
        ``DEMOGRAPHICS_PATH``. Participants are selected by diagnosis column,
        and a size-matched control group is built by age (oldest first).

    ``"manual"``
        Subject IDs are read directly from ``TREATMENT_IDS`` and
        ``CONTROL_IDS`` in ``config.py``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column names (e.g. ``['diagnosis_parkinson']``).
        Only used in ``"auto"`` mode.

    Returns
    -------
    treatment_ids : list[str]
        Subject IDs of the clinical group.
    control_ids : list[str]
        Subject IDs of the control group.

    Raises
    ------
    ValueError
        If ``GROUP_MODE`` is not ``"auto"`` or ``"manual"``.
    """
    from config import GROUP_MODE
    if GROUP_MODE == "auto":
        return _define_groups_from_demographics(diagnosis)
    elif GROUP_MODE == "manual":
        return _define_groups_manual()
    else:
        raise ValueError(
            f"GROUP_MODE in config.py must be 'auto' or 'manual', got '{GROUP_MODE}'."
        )


def _define_groups_from_demographics(diagnosis):
    """Derive groups from the demographics file (auto mode).

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column names to filter on.

    Returns
    -------
    disease_sub_ids : list[str]
    matched_control_sub_ids : list[str]
    """
    from config import DEMOGRAPHICS_PATH
    if DEMOGRAPHICS_PATH.suffix.lower() == '.csv':
        demographics_df = pd.read_csv(DEMOGRAPHICS_PATH)
    else:
        demographics_df = pd.read_excel(DEMOGRAPHICS_PATH)

    for diag in diagnosis:
        run = 'on' if diag == 'diagnosis_parkinson' else None

        disease_sub_ids = select_subjects.select_subjects_ids(
            demographics_df, diagnosis=diag, run=run
        )
        all_control_sub_ids = select_subjects.select_subjects_ids(
            demographics_df, diagnosis=['diagnosis_old', 'diagnosis_young']
        )
        matched_control_sub_ids = select_subjects.make_control_group(
            demographics_df,
            control_ids=all_control_sub_ids,
            treatment_ids=disease_sub_ids,
        )

    return disease_sub_ids, matched_control_sub_ids


def _define_groups_manual():
    """Return groups from the ID lists in ``config.py`` (manual mode).

    Returns
    -------
    treatment_ids : list[str]
    control_ids : list[str]

    Raises
    ------
    ImportError
        If ``TREATMENT_IDS`` or ``CONTROL_IDS`` are not defined in config.
    """
    try:
        from config import TREATMENT_IDS, CONTROL_IDS
    except ImportError:
        raise ImportError(
            "GROUP_MODE is 'manual' but TREATMENT_IDS and/or CONTROL_IDS are "
            "not defined in config.py.  Please uncomment and fill in those lists."
        )
    return TREATMENT_IDS, CONTROL_IDS


def get_matched_groups_for_task(diagnosis, task_names):
    """Return age-matched subject IDs, restricted to subjects with kinectomes.

    This is the single entry point for group matching used by ALL analysis
    modules. Use it instead of ``define_groups()`` whenever a matched group
    is needed.

    Both groups are filtered to subjects with kinectome files in
    ``KINECTOME_SAVE_PATH``. Controls are then matched 1:1 by age to the
    clinical group (greedy nearest-neighbour, without replacement), drawing
    from all controls in the demographics file.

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
    from config import KINECTOME_SAVE_PATH, DEMOGRAPHICS_PATH, MATCH_SUBJECTS_ACROSS_TASKS

    disease_sub_ids, matched_control_sub_ids = define_groups(diagnosis)

    def has_kinectomes(sub_id, task):
        d = Path(KINECTOME_SAVE_PATH) / f"sub-{sub_id}"
        if not d.exists():
            return False
        return any(task in f.name for f in d.iterdir() if f.suffix == '.npy')

    demo = (pd.read_csv(DEMOGRAPHICS_PATH)
            if DEMOGRAPHICS_PATH.suffix.lower() == '.csv'
            else pd.read_excel(DEMOGRAPHICS_PATH))

    task_disease_ids = {}
    task_control_ids = {}

    # ── Cross-task matching ──────────────────────────────────────────────────
    # Match ONCE on the subjects who have EVERY task, then reuse that identical
    # roster for all tasks. A task-to-task comparison is then within-subject:
    # the same people (and the same age-matched controls) appear in every task,
    # so a task difference cannot come from who had which recording. Groups
    # stay 1:1 age-matched; n may be smaller (equal in both groups) if some
    # subjects lack one of the tasks.
    if MATCH_SUBJECTS_ACROSS_TASKS and len(task_names) > 1:
        avail_disease = [s for s in disease_sub_ids
                         if all(has_kinectomes(s, t) for t in task_names)]
        all_ctrl = select_subjects.select_subjects_ids(
            demo, diagnosis=['diagnosis_old', 'diagnosis_young']
        )
        avail_controls_pool = [s for s in all_ctrl
                               if all(has_kinectomes(s, t) for t in task_names)]
        matched = select_subjects.age_match_controls(
            demo, control_ids=avail_controls_pool, treatment_ids=avail_disease,
        )
        print(f"  Cross-task match over {task_names}: disease n={len(avail_disease)}, "
              f"control n={len(matched)} (age-matched from "
              f"{len(avail_controls_pool)} controls with all tasks)")
        for task in task_names:
            task_disease_ids[task] = avail_disease
            task_control_ids[task] = matched
        return task_disease_ids, task_control_ids

    # ── Per-task matching ────────────────────────────────────────────────────
    for task in task_names:
        avail_disease = [s for s in disease_sub_ids if has_kinectomes(s, task)]

        # Pool of all controls with kinectomes for this task, drawn from the
        # full control population (not only those pre-selected by define_groups)
        all_ctrl = select_subjects.select_subjects_ids(
            demo, diagnosis=['diagnosis_old', 'diagnosis_young']
        )
        avail_controls_pool = [s for s in all_ctrl if has_kinectomes(s, task)]

        # Greedy nearest-neighbour age matching (without replacement)
        matched = select_subjects.age_match_controls(
            demo,
            control_ids=avail_controls_pool,
            treatment_ids=avail_disease,
        )

        task_disease_ids[task] = avail_disease
        task_control_ids[task] = matched

        print(f"  Task {task}: disease n={len(avail_disease)}, "
              f"control n={len(matched)} (age-matched from {len(avail_controls_pool)} available)")

    return task_disease_ids, task_control_ids