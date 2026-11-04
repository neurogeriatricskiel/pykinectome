"""
select_subjects.py — Subject selection and control matching.
=============================================================

Subject IDs are returned in ``pp###`` format (e.g. ``'pp001'``).
"""

from typing import Literal


def select_subjects_ids(demographics_df, diagnosis: str | list[str], run: None | Literal["off", "on"] = None) -> list[str]:
    """Select subject IDs by diagnosis and, optionally, medication state.

    Parameters
    ----------
    demographics_df : pandas.DataFrame
        Demographic and diagnostic information, with columns ``id``,
        ``med_state`` and one binary column per diagnosis.
    diagnosis : str or list[str]
        Diagnosis column(s) to filter by; a value of ``1`` indicates the
        condition.
    run : None or Literal["off", "on"], optional
        Medication state to filter for. Only applied to diagnosis columns
        containing ``"parkinson"``. Defaults to ``None`` (ignored).

    Returns
    -------
    list[str]
        Subject IDs in ``pp###`` format.
    """
    diagnosis = [diagnosis] if isinstance(diagnosis, str) else diagnosis
    sub_ids = []
    for d in diagnosis:
        if ("parkinson" in d) and (run is not None):
            sub_ids += demographics_df[(demographics_df[d]==1) & (demographics_df["med_state"]==run)]["id"].unique().tolist()
        else:
            sub_ids += demographics_df[(demographics_df[d]==1)]["id"].unique().tolist()

    return [f"pp{int(s):>03d}" for s in sub_ids]  # pp001 format


def make_control_group(demographics_df, control_ids: list[str], treatment_ids: list[str]):
    """Select the oldest controls, as many as there are clinical subjects.

    Parameters
    ----------
    demographics_df : pandas.DataFrame
        Demographic information, with columns ``id`` and ``age``.
    control_ids : list[str]
        IDs of all controls.
    treatment_ids : list[str]
        IDs of the clinical group (sets the group size).

    Returns
    -------
    list[str]
        Control subject IDs in ``pp###`` format.
    """
    n_subs = len(treatment_ids)

    # All controls sorted from oldest to youngest
    demo_pp_ids = demographics_df["id"].apply(lambda x: f"pp{int(str(x).split('-')[0]):>03d}")
    all_control_demographics_df = demographics_df[demo_pp_ids.isin(control_ids)].sort_values(by='age', ascending=False)

    # Match the size of the clinical group
    matched_control_demographics_df = all_control_demographics_df[:n_subs]

    sub_ids = matched_control_demographics_df['id'].unique().tolist()

    return [f"pp{int(s):>03d}" for s in sub_ids]  # pp001 format


def age_match_controls(demographics_df, control_ids, treatment_ids):
    """Match controls to clinical subjects by minimising age difference.

    Greedy 1:1 nearest-neighbour matching without replacement: for each
    clinical subject (in the order given), the closest available control by
    age is assigned.

    Parameters
    ----------
    demographics_df : pd.DataFrame
        Demographics table with columns ``id`` and ``age``.
    control_ids : list[str]
        Pool of available control IDs (``pp###`` format).
    treatment_ids : list[str]
        Clinical group IDs (``pp###`` format). Sets the target size.

    Returns
    -------
    list[str]
        Age-matched control IDs (same length as ``treatment_ids``, or fewer
        if not enough controls are available).
    """
    def to_pp(x):
        return f"pp{int(str(x).split('-')[0]):>03d}"

    demo_pp = demographics_df.copy()
    demo_pp['pp_id'] = demo_pp['id'].apply(to_pp)

    disease_ages = (demo_pp[demo_pp['pp_id'].isin(treatment_ids)]
                    .set_index('pp_id')['age']
                    .to_dict())
    control_ages = (demo_pp[demo_pp['pp_id'].isin(control_ids)]
                    .set_index('pp_id')['age']
                    .to_dict())

    if not disease_ages or not control_ages:
        return []

    available = dict(control_ages)  # mutable pool
    matched = []

    for sub_id in treatment_ids:
        if not available:
            break
        d_age = disease_ages.get(sub_id)
        if d_age is None:
            continue
        closest = min(available, key=lambda c: abs(available[c] - d_age))
        matched.append(closest)
        del available[closest]

    return matched