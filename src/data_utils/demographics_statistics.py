"""
demographics_statistics.py — Group demographics comparison for a specific task.
================================================================================

Compares age and, if the demographics file has them, height, weight, BMI and
UPDRS III total between groups, and the sex distribution with a chi-square or
Fisher's exact test.

Only subjects who have kinectomes available for the specified task are included
— matching the groups used in the actual analysis.

Run from main.py (``RUN_DEMOGRAPHICS``). Demographic characteristics are
described, not analysed, so no outliers are removed here.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import expected_freq

# Continuous variables (label -> column). Age is required; the others are
# included only if the demographics file has the column (BMI is computed from
# height and weight when there is no bmi column).
CONTINUOUS_VARIABLES = {
    'Age (years)':      'age',
    'Height (cm)':      'height',
    'Weight (kg)':      'weight',
    'BMI (kg/m²)':      'bmi',
    'UPDRS III total':  'updrs_3_total',
}


def _format_p(p):
    """p-value as text: 4 decimals, or ``'<0.0001'`` below that."""
    if p is None or np.isnan(p):
        return ''
    return '<0.0001' if p < 0.0001 else f'{p:.4f}'


def _p_level(p):
    """Significance level of a p-value as text (``'p<0.001'`` ... ``'n.s.'``)."""
    return ('p<0.001' if p < 0.001 else 'p<0.01' if p < 0.01 else
            'p<0.05' if p < 0.05 else 'n.s.')


def compare_group_demographics(diagnosis, task_names, result_base_path):
    """Compare demographics between groups for subjects with kinectomes.

    For each task, loads the matched groups (same subjects used in analysis),
    retrieves their demographics, runs appropriate statistical tests, and saves
    a summary CSV.

    Continuous variables (age; height, weight, BMI and UPDRS III total if the
    demographics file has the column):
        Shapiro-Wilk normality test per group (alpha = 0.05). If both groups
        are normal, Levene's test decides between Student's t-test (Levene
        p > 0.05, equal variances) and Welch's t-test (Levene p <= 0.05);
        effect size = Cohen's d with the pooled SD. Otherwise Mann-Whitney U
        with the rank-biserial correlation. Effects: positive = clinical group
        larger. BMI is computed from height (cm) and weight (kg) if the file
        has no ``bmi`` column.

    Categorical variable (sex):
        Fisher's exact test for a 2x2 table with any EXPECTED count < 5
        (``scipy.stats.contingency.expected_freq``), otherwise the chi-square
        test of independence (with Yates' continuity correction for 2x2
        tables, scipy's default).

    p-values are written with 4 decimals, or as ``<0.0001``.

    Parameters
    ----------
    diagnosis : list[str]
        Diagnosis column name(s) from the demographics file.
    task_names : list[str]
        Tasks to run demographics comparison for.
    result_base_path : str or Path
        Root results directory. CSV saved to
        ``result_base_path/demographics/demographics_<task>.csv``.
    """
    from config import SUBJECT_ID_PREFIX
    from src.data_utils.groups import (CONTROL_GROUP, clinical_group_name,
                                       get_matched_groups_for_task, read_demographics)
    from src.data_utils.select_subjects import format_subject_id

    save_dir = Path(result_base_path) / 'demographics'
    save_dir.mkdir(parents=True, exist_ok=True)

    demo = read_demographics()

    # BMI from height (cm) and weight (kg) if not in the file
    if 'bmi' not in demo.columns and {'height', 'weight'} <= set(demo.columns):
        demo['bmi'] = demo['weight'] / (demo['height'] / 100) ** 2

    # Subject ID column (e.g. "pp008") for matching
    demo['sub_id'] = demo['id'].apply(lambda x: format_subject_id(x, SUBJECT_ID_PREFIX))

    group_name = clinical_group_name(diagnosis)
    ctrl = CONTROL_GROUP

    # Continuous variables present in the demographics file
    continuous = {label: col for label, col in CONTINUOUS_VARIABLES.items()
                  if col in demo.columns}
    missing = [col for col in CONTINUOUS_VARIABLES.values() if col not in demo.columns]
    if missing:
        print(f"  Demographics: column(s) {missing} not in the demographics file — not compared.")

    task_disease_ids, task_control_ids = get_matched_groups_for_task(
        diagnosis, task_names
    )

    for task in task_names:
        disease_ids = task_disease_ids.get(task, [])
        control_ids = task_control_ids.get(task, [])

        if not disease_ids or not control_ids:
            print(f"  No matched subjects for task {task} — skipping demographics.")
            continue

        g1 = demo[demo['sub_id'].isin(disease_ids)].copy()
        g2 = demo[demo['sub_id'].isin(control_ids)].copy()

        print(f"\n  Demographics for task: {task}")
        print(f"  {group_name}: n={len(g1)}, {ctrl}: n={len(g2)}")

        rows = []

        # ── Continuous variables ───────────────────────────────────────────
        for label, col in continuous.items():
            d1 = g1[col].dropna()
            d2 = g2[col].dropna()

            if len(d1) < 3 or len(d2) < 3:
                continue

            _, p_norm1 = stats.shapiro(d1)
            _, p_norm2 = stats.shapiro(d2)
            normal = (p_norm1 > 0.05) and (p_norm2 > 0.05)

            if normal:
                # Levene's test: Student's t-test for equal variances, else Welch's
                _, p_lev = stats.levene(d1, d2)
                equal_var = p_lev > 0.05
                stat, p = stats.ttest_ind(d1, d2, equal_var=equal_var)
                test = "Student's t-test" if equal_var else "Welch's t-test"
                pooled = np.sqrt(
                    ((len(d1)-1)*d1.std(ddof=1)**2 + (len(d2)-1)*d2.std(ddof=1)**2)
                    / (len(d1)+len(d2)-2)
                )
                effect = (d1.mean() - d2.mean()) / pooled if pooled > 0 else np.nan
                effect_label = 'Cohen\'s d'
            else:
                stat, p = stats.mannwhitneyu(d1, d2, alternative='two-sided')
                test = "Mann-Whitney U"
                # scipy's U is the U of d1, so r = 2U/(n1*n2) - 1 (positive = clinical larger)
                effect = (2 * stat) / (len(d1) * len(d2)) - 1
                effect_label = 'rank-biserial r'

            rows.append({
                'variable':         label,
                f'{group_name}_mean': round(d1.mean(), 2),
                f'{group_name}_sd':   round(d1.std(ddof=1), 2),
                f'{group_name}_n':    len(d1),
                f'{ctrl}_mean':       round(d2.mean(), 2),
                f'{ctrl}_sd':         round(d2.std(ddof=1), 2),
                f'{ctrl}_n':          len(d2),
                'test':               test,
                'statistic':          round(stat, 3),
                'p_value':            _format_p(p),
                'significant':        p < 0.05,
                'p_level':            _p_level(p),
                'effect_size':        round(effect, 3),
                'effect_type':        effect_label,
                'normal_g1':          p_norm1 > 0.05,
                'normal_g2':          p_norm2 > 0.05,
            })

            print(f"    {label}: {group_name} {d1.mean():.1f}±{d1.std(ddof=1):.1f} vs "
                  f"{ctrl} {d2.mean():.1f}±{d2.std(ddof=1):.1f} | "
                  f"{test}: {stat:.3f}, p={_format_p(p)} ({_p_level(p)}), effect={effect:.3f}")

        # ── Sex distribution ───────────────────────────────────────────────
        for sex_col in ['sex', 'gender', 'Sex', 'Gender']:
            if sex_col not in demo.columns:
                continue

            s1 = g1[sex_col].dropna()
            s2 = g2[sex_col].dropna()

            if len(s1) == 0 or len(s2) == 0:
                continue

            # Build contingency table
            all_vals = sorted(set(s1) | set(s2))
            ct = pd.DataFrame(
                {group_name: s1.value_counts(), ctrl: s2.value_counts()},
                index=all_vals
            ).fillna(0).astype(int)

            # Fisher's exact for a 2×2 table with any EXPECTED count < 5
            if ct.shape == (2, 2) and (expected_freq(ct.values) < 5).any():
                stat, p = stats.fisher_exact(ct.values)
                test = "Fisher's exact"
            else:
                stat, p, _, _ = stats.chi2_contingency(ct.values)
                test = "Chi-square"

            # Describe as n (%)
            for group_df, gname in [(g1, group_name), (g2, ctrl)]:
                counts = group_df[sex_col].value_counts()
                desc = ', '.join(f"{v}: {counts.get(v,0)} ({100*counts.get(v,0)/len(group_df):.0f}%)"
                                 for v in all_vals)
                print(f"    Sex {gname}: {desc}")

            sig = _p_level(p)
            print(f"    Sex: {test}: stat={stat:.3f}, p={_format_p(p)} ({sig})")

            # Add to rows
            for val in all_vals:
                n1 = int((s1 == val).sum())
                n2 = int((s2 == val).sum())
                rows.append({
                    'variable':           f'Sex: {val} (n)',
                    f'{group_name}_mean': n1,
                    f'{group_name}_sd':   f'{100*n1/len(s1):.0f}%',
                    f'{group_name}_n':    len(s1),
                    f'{ctrl}_mean':       n2,
                    f'{ctrl}_sd':         f'{100*n2/len(s2):.0f}%',
                    f'{ctrl}_n':          len(s2),
                    'test':               test,
                    'statistic':          round(stat, 3),
                    'p_value':            _format_p(p),
                    'significant':        p < 0.05,
                    'p_level':            sig,
                    'effect_size':        '',
                    'effect_type':        '',
                    'normal_g1':          '',
                    'normal_g2':          '',
                })
            break  # only process first found sex column

        # ── Save CSV ───────────────────────────────────────────────────────
        if rows:
            df = pd.DataFrame(rows)
            csv_path = save_dir / f"demographics_{task}.csv"
            df.to_csv(csv_path, index=False)
            print(f"  Saved: {csv_path}")