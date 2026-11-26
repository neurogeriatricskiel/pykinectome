"""
select_subjects.py — Subject selection and age matching.
========================================================

Subject IDs are ``<SUBJECT_ID_PREFIX><number, 3 digits>`` (e.g. ``'pp001'``);
the number is the ``id`` column of the demographics file.
"""


def format_subject_id(number, prefix="pp"):
    """Demographics ``id`` (e.g. ``8`` or ``"8-2"``) -> subject ID (``'pp008'``)."""
    return f"{prefix}{int(str(number).split('-')[0]):03d}"


def subject_number(sub_id, prefix="pp"):
    """Subject ID (``'pp008'``) -> demographics ``id`` number (``8``)."""
    if not sub_id.startswith(prefix):
        raise ValueError(f"Subject ID '{sub_id}' does not start with SUBJECT_ID_PREFIX '{prefix}'.")
    return int(sub_id[len(prefix):])


def select_subjects_ids(demographics_df, columns, run=None, medication_column=None,
                        prefix="pp") -> list[str]:
    """Select subject IDs with a 1 in any of the given binary columns.

    Parameters
    ----------
    demographics_df : pandas.DataFrame
        Demographics table with an ``id`` column and the binary columns.
    columns : str or list[str]
        Binary column(s); a value of ``1`` marks membership. Several columns
        are pooled (union).
    run : str or None, optional
        Medication condition to require (e.g. ``"on"``). Only applied if
        ``medication_column`` is given.
    medication_column : str or None, optional
        Column holding the medication condition of each row.
    prefix : str, optional
        Subject ID prefix.

    Returns
    -------
    list[str]
        Subject IDs, in the order of the demographics file, without duplicates.
    """
    columns = [columns] if isinstance(columns, str) else list(columns)
    missing = [c for c in columns if c not in demographics_df.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found in the demographics file "
                       f"(available: {list(demographics_df.columns)}).")

    mask = (demographics_df[columns] == 1).any(axis=1)
    if run is not None and medication_column is not None:
        if medication_column not in demographics_df.columns:
            raise KeyError(f"MEDICATION_COLUMN '{medication_column}' not found in the demographics file.")
        mask &= demographics_df[medication_column].astype(str).str.lower() == str(run).lower()

    ids = demographics_df.loc[mask, "id"].tolist()
    out = []
    for s in ids:
        sid = format_subject_id(s, prefix)
        if sid not in out:
            out.append(sid)
    return out


def age_match_controls(demographics_df, control_ids, treatment_ids, prefix="pp"):
    """Match controls to clinical subjects by minimising age difference.

    Greedy 1:1 nearest-neighbour matching without replacement: for each
    clinical subject (in the order given), the closest available control by
    age is assigned. Ties go to the control listed first in ``control_ids``.

    Parameters
    ----------
    demographics_df : pd.DataFrame
        Demographics table with columns ``id`` and ``age``.
    control_ids : list[str]
        Pool of available control IDs.
    treatment_ids : list[str]
        Clinical group IDs. Sets the target size.
    prefix : str, optional
        Subject ID prefix.

    Returns
    -------
    list[str]
        Age-matched control IDs (same length as ``treatment_ids``, or fewer
        if not enough controls are available).
    """
    demo = demographics_df.copy()
    demo['sub_id'] = demo['id'].apply(lambda x: format_subject_id(x, prefix))

    disease_ages = (demo[demo['sub_id'].isin(treatment_ids)]
                    .drop_duplicates('sub_id').set_index('sub_id')['age'].to_dict())
    control_ages = (demo[demo['sub_id'].isin(control_ids)]
                    .drop_duplicates('sub_id').set_index('sub_id')['age'].to_dict())

    if not disease_ages or not control_ages:
        return []

    # Keep the order of control_ids so that ties are resolved reproducibly
    available = {c: control_ages[c] for c in control_ids if c in control_ages}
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
