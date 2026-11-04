"""
statistics.py — Shared statistics helpers and the centrality statistics.
=========================================================================

- ``iqr_keep_mask`` / ``remove_outliers_within_groups``: the outlier rule used
  by every participant-level group comparison of the pipeline
  (``REMOVE_OUTLIERS``, ``OUTLIER_IQR_K``): within each group, values outside
  [Q1 - k*IQR, Q3 + k*IQR] are removed.
- ``analyze_centrality_statistics_by_community``: centrality between groups
  and across conditions (e.g. walking speeds), separately within each
  literature community, with multiple-comparison correction within each
  community.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f_oneway, friedmanchisquare, kruskal, mannwhitneyu, ttest_ind
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests


def check_normality(data, alpha=0.05):
    """
    Check normality using Shapiro-Wilk test.
    Returns True if normal, False if not normal.
    """
    if len(data) < 3:
        return True  # Assume normal for very small samples
    
    try:
        _, p_value = stats.shapiro(data)
        return p_value > alpha
    except:
        return True  # Assume normal if test fails


def check_equal_variances(groups, alpha=0.05):
    """
    Check equal variances using Levene's test.
    Returns True if equal variances, False if not.
    """
    if len(groups) < 2:
        return True
    
    try:
        _, p_value = stats.levene(*groups)
        return p_value > alpha
    except:
        return True  # Assume equal variances if test fails


def iqr_keep_mask(values, k):
    """Boolean mask of the values to keep under the IQR outlier rule.

    A value is kept if it lies within [Q1 - k*IQR, Q3 + k*IQR] (quartiles with
    linear interpolation). NaN values are never kept. If the IQR is 0 (e.g. a
    count that is identical for most participants), no value is removed,
    because the rule is not defined without spread.

    Parameters
    ----------
    values : array-like
        Values of ONE group.
    k : float
        IQR multiplier (``OUTLIER_IQR_K``).

    Returns
    -------
    np.ndarray of bool
    """
    v = np.asarray(values, dtype=float)
    finite = ~np.isnan(v)
    if finite.sum() == 0:
        return finite
    q1, q3 = np.percentile(v[finite], [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return finite
    return finite & (v >= q1 - k * iqr) & (v <= q3 + k * iqr)


def remove_outliers_within_groups(values_by_group, k):
    """Apply :func:`iqr_keep_mask` separately within each group.

    Parameters
    ----------
    values_by_group : dict
        ``{group: array-like of values}``.
    k : float
        IQR multiplier (``OUTLIER_IQR_K``).

    Returns
    -------
    cleaned : dict
        ``{group: np.ndarray}`` without outliers (and without NaN).
    n_removed : dict
        ``{group: number of outliers removed}``.
    """
    cleaned, n_removed = {}, {}
    for group, values in values_by_group.items():
        v = np.asarray(values, dtype=float)
        v = v[~np.isnan(v)]
        keep = iqr_keep_mask(v, k)
        cleaned[group] = v[keep]
        n_removed[group] = int((~keep).sum())
    return cleaned, n_removed


def perform_pairwise_posthoc(data_long, dependent_var='value', subject_var='subject_id', 
                            factor_var='speed', alpha=0.05):
    """
    Perform pairwise post-hoc comparisons after significant repeated measures test.
    Uses Wilcoxon signed-rank tests with Bonferroni correction.
    """
    # Get unique factor levels
    factor_levels = sorted(data_long[factor_var].unique())
    
    if len(factor_levels) < 2:
        return None
    
    # Perform pairwise comparisons
    pairwise_results = []
    
    for i, level1 in enumerate(factor_levels):
        for j, level2 in enumerate(factor_levels):
            if i >= j:  # Only do each comparison once
                continue
            
            # Get data for this pair
            data1 = data_long[data_long[factor_var] == level1]
            data2 = data_long[data_long[factor_var] == level2]
            
            # Merge on subject to get paired data
            merged = data1.merge(data2, on=subject_var, suffixes=('_1', '_2'))
            
            if len(merged) < 3:
                continue
            
            values1 = merged[f'{dependent_var}_1'].dropna()
            values2 = merged[f'{dependent_var}_2'].dropna()
            
            if len(values1) != len(values2) or len(values1) < 3:
                continue
            
            # Perform Wilcoxon signed-rank test
            try:
                stat, p_value = stats.wilcoxon(values1, values2)
                
                pairwise_results.append({
                    'comparison': f"{level1} vs {level2}",
                    'level1': level1,
                    'level2': level2,
                    'test_statistic': stat,
                    'p_value': p_value,
                    'n_pairs': len(values1),
                    'mean1': np.mean(values1),
                    'mean2': np.mean(values2),
                    'median1': np.median(values1),
                    'median2': np.median(values2)
                })
            except:
                continue
    
    if not pairwise_results:
        return None
    
    # Apply Bonferroni correction to pairwise comparisons
    p_values = [result['p_value'] for result in pairwise_results]
    rejected, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method='bonferroni')
    
    for i, result in enumerate(pairwise_results):
        result['p_corrected'] = p_corrected[i]
        result['significant'] = rejected[i]
    
    return pairwise_results


def perform_between_group_comparison(group_data, group_labels, alpha=0.05):
    """
    Perform appropriate statistical test between groups.
    Returns test results dictionary.
    """
    n_groups = len(group_data)
    
    if n_groups < 2:
        return None
    
    # Check normality for each group
    normality_results = []
    for data in group_data:
        if len(data) > 2:
            normality_results.append(check_normality(data, alpha))
        else:
            normality_results.append(True)  # Assume normal for very small samples
    
    all_normal = all(normality_results)
    
    if n_groups == 2:
        # Two groups: t-test vs Mann-Whitney U
        if all_normal and check_equal_variances(group_data, alpha):
            # Independent t-test
            t_stat, p_value = ttest_ind(group_data[0], group_data[1])
            test_name = "Independent t-test"
            test_statistic = t_stat
        else:
            # Mann-Whitney U test
            u_stat, p_value = mannwhitneyu(group_data[0], group_data[1], alternative='two-sided')
            test_name = "Mann-Whitney U test"
            test_statistic = u_stat
    
    else:
        # Multiple groups: ANOVA vs Kruskal-Wallis
        if all_normal and check_equal_variances(group_data, alpha):
            # One-way ANOVA
            f_stat, p_value = f_oneway(*group_data)
            test_name = "One-way ANOVA"
            test_statistic = f_stat
        else:
            # Kruskal-Wallis test
            h_stat, p_value = kruskal(*group_data)
            test_name = "Kruskal-Wallis test"
            test_statistic = h_stat
    
    return {
        'test_name': test_name,
        'test_statistic': test_statistic,
        'p_value': p_value,
        'groups': group_labels,
        'n_per_group': [len(data) for data in group_data],
        'means': [np.mean(data) for data in group_data],
        'medians': [np.median(data) for data in group_data],
        'stds': [np.std(data, ddof=1) for data in group_data],
        'normality_per_group': normality_results,
        'all_normal': all_normal
    }


def analyze_centrality_statistics_by_community(df, consensus_communities, conditions, alpha=0.05,
                                               correction_methods=('fdr_bh',),
                                               remove_outliers=True, outlier_k=1.5):
    """Centrality statistics with multiple-comparison correction within each community.

    1. Between groups, per segment, condition and direction (t-test or
       Mann-Whitney U, see :func:`perform_between_group_comparison`).
    2. Within each group, across conditions, per segment and direction
       (repeated-measures ANOVA if every condition is normally distributed,
       otherwise Friedman test), with Wilcoxon post-hoc tests (Bonferroni)
       for significant results.

    Segments belong to a community by their base marker name, so full
    kinectomes (segments 'head_AP', 'head_ML', ...) and directional ones
    (segment 'head') are handled alike.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``centrality.export_centrality_to_csv`` (columns
        ``group``, ``subject_id`` and ``{segment}_{condition}_{direction}``).
    consensus_communities : list[set[str]]
        Literature communities (``CONSENSUS_COMMUNITIES``).
    conditions : list[str]
        Condition labels (values of ``CENTRALITY_CONDITION_TASKS``).
    alpha : float
        Significance level.
    correction_methods : list[str]
        ``statsmodels`` ``multipletests`` methods (``CENTRALITY_CORRECTION_METHODS``).
    remove_outliers : bool
        Within each group, set values outside ``outlier_k`` x IQR of each
        column to NaN first (``REMOVE_OUTLIERS``).
    outlier_k : float
        IQR multiplier (``OUTLIER_IQR_K``).

    Returns
    -------
    dict
        ``between_groups_by_community``, ``within_groups_by_community`` and
        ``summary_by_community``, keyed by community index.
    """
    
    # Extract segment names and create combinations
    data_columns = [col for col in df.columns if col not in ['group', 'subject_id']]
    segments = set()
    for col in data_columns:
        parts = col.split('_')
        if len(parts) >= 3:
            segment = '_'.join(parts[:-2])
            segments.add(segment)
    
    segments = sorted(segments)
    speeds = list(conditions)
    # Directions present in the columns: 'full' or AP/ML/V
    present_dirs = {col.rsplit('_', 1)[-1] for col in data_columns}
    directions = [d for d in ['AP', 'ML', 'V', 'full'] if d in present_dirs]
    groups = df['group'].unique()

    def _base_of(segment):
        """Base marker name ('head_AP' -> 'head')."""
        for ax in ('_AP', '_ML', '_V'):
            if segment.endswith(ax):
                return segment[:-len(ax)]
        return segment
    
    results = {
        'between_groups_by_community': {},
        'within_groups_by_community': {},
        'summary_by_community': {}
    }
    
    print("=" * 80)
    print("CENTRALITY STATISTICAL ANALYSIS BY COMMUNITY")
    print("=" * 80)
    

    # Outlier removal within each group (values outside outlier_k x IQR -> NaN)
    if remove_outliers:
        print(f"Removing outliers within each group (IQR x {outlier_k})...")
        data_columns = [col for col in df.columns if col not in ['group', 'subject_id']]
        df_clean = df.copy()

        for col in data_columns:
            if df_clean[col].dtype in ['float64', 'int64']:
                original_count = df_clean[col].notna().sum()
                for group in groups:
                    rows = df_clean['group'] == group
                    keep = iqr_keep_mask(df_clean.loc[rows, col].values, outlier_k)
                    df_clean.loc[rows, col] = df_clean.loc[rows, col].where(keep)
                final_count = df_clean[col].notna().sum()
                removed_count = original_count - final_count
                if removed_count > 0:
                    print(f"  {col}: removed {removed_count} outliers ({removed_count/original_count*100:.1f}%)")

        df = df_clean
        print(f"Outlier removal complete. Shape: {df.shape}")

    # Process each community separately
    for community_idx, community in enumerate(consensus_communities):
        print(f"\n{'='*20} COMMUNITY {community_idx + 1} {'='*20}")
        print(f"Segments: {', '.join(sorted(community))}")
        
        results['between_groups_by_community'][community_idx] = {}
        results['within_groups_by_community'][community_idx] = {}
        
        # 1. BETWEEN-GROUP COMPARISONS for this community
        print(f"\n1. BETWEEN-GROUP COMPARISONS - COMMUNITY {community_idx + 1}")
        print("-" * 60)
        
        between_group_tests = []
        
        for segment in segments:
            if _base_of(segment) not in community:
                continue

            results['between_groups_by_community'][community_idx][segment] = {}
            
            for speed in speeds:
                results['between_groups_by_community'][community_idx][segment][speed] = {}
                
                for direction in directions:
                    col_name = f"{segment}_{speed}_{direction}"
                    
                    if col_name not in df.columns:
                        continue
                    
                    # Prepare data for comparison
                    group_data = []
                    group_labels = []
                    
                    for group in groups:
                        group_df = df[df['group'] == group]
                        values = group_df[col_name].dropna()
                        
                        if len(values) > 0:
                            group_data.append(values)
                            group_labels.append(group)
                    
                    if len(group_data) < 2:
                        continue
                    
                    test_result = perform_between_group_comparison(group_data, group_labels, alpha)
                    
                    if test_result:
                        test_result['variable'] = col_name
                        test_result['community'] = community_idx
                        results['between_groups_by_community'][community_idx][segment][speed][direction] = test_result
                        between_group_tests.append(test_result)
        
        # Apply multiple comparison corrections within this community
        if between_group_tests:
            p_values = [test['p_value'] for test in between_group_tests]
            
            for method in correction_methods:
                try:
                    rejected, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method=method)
                    
                    print(f"\nBetween-group results for Community {community_idx + 1} (corrected with {method.upper()}):")
                    print(f"{'Variable':<25} {'Test':<20} {'Statistic':<12} {'p-value':<12} {'p-corrected':<12} {'Significant':<12}")
                    print("-" * 105)
                    
                    for i, test in enumerate(between_group_tests):
                        sig = "Yes" if rejected[i] else "No"
                        print(f"{test['variable']:<25} {test['test_name']:<20} {test['test_statistic']:<12.3f} "
                              f"{test['p_value']:<12.4f} {p_corrected[i]:<12.4f} {sig:<12}")
                        
                        # Add corrected results to the test info
                        test[f'p_corrected_{method}'] = p_corrected[i]
                        test[f'significant_{method}'] = rejected[i]
                
                except Exception as e:
                    print(f"Error applying {method} correction: {e}")
        
        # 2. WITHIN-GROUP COMPARISONS for this community
        print(f"\n2. WITHIN-GROUP COMPARISONS - COMMUNITY {community_idx + 1}")
        print("-" * 60)
        
        within_group_tests = []
        
        for group in groups:
            results['within_groups_by_community'][community_idx][group] = {}
            group_df = df[df['group'] == group].copy()
            
            for segment in segments:
                if _base_of(segment) not in community:
                    continue

                results['within_groups_by_community'][community_idx][group][segment] = {}
                
                for direction in directions:
                    # Prepare data for repeated measures analysis
                    speed_columns = [f"{segment}_{speed}_{direction}" for speed in speeds]
                    available_columns = [col for col in speed_columns if col in df.columns]
                    
                    if len(available_columns) < 2:
                        continue
                    
                    # Create long format for repeated measures analysis
                    rm_data = []
                    
                    for idx, row in group_df.iterrows():
                        subject_id = row['subject_id']
                        
                        for speed_col in available_columns:
                            if not pd.isna(row[speed_col]):
                                speed = speed_col.split('_')[-2]
                                rm_data.append({
                                    'subject_id': subject_id,
                                    'speed': speed,
                                    'value': row[speed_col]
                                })
                    
                    if len(rm_data) == 0:
                        continue
                    
                    rm_df = pd.DataFrame(rm_data)
                    
                    # Filter to complete subjects
                    available_speeds = rm_df['speed'].unique()
                    subject_counts = rm_df.groupby('subject_id')['speed'].count()
                    complete_subjects = subject_counts[subject_counts == len(available_speeds)].index
                    
                    if len(complete_subjects) < 3:
                        continue
                    
                    rm_df = rm_df[rm_df['subject_id'].isin(complete_subjects)]
                    
                    # Perform statistical test (same as before)
                    try:
                        # Check normality and choose appropriate test
                        speed_groups = rm_df.groupby('speed')['value'].apply(list).to_dict()
                        use_parametric = True
                        
                        if len(speed_groups) == 3 and all(len(vals) >= 3 for vals in speed_groups.values()):
                            for speed_vals in speed_groups.values():
                                if not check_normality(speed_vals, alpha):
                                    use_parametric = False
                                    break
                        
                        if use_parametric and len(speed_groups) >= 2:
                            rm_anova = AnovaRM(rm_df, 'value', 'subject_id', within=['speed'])
                            rm_result = rm_anova.fit()
                            f_stat = rm_result.anova_table.loc['speed', 'F Value']
                            p_value = rm_result.anova_table.loc['speed', 'Pr > F']
                            test_name = "Repeated Measures ANOVA"
                            test_statistic = f_stat
                        else:
                            pivot_df = rm_df.pivot(index='subject_id', columns='speed', values='value')
                            complete_data = pivot_df.dropna()
                            if len(complete_data) < 3 or len(complete_data.columns) < 2:
                                continue
                            test_statistic, p_value = friedmanchisquare(*[complete_data[col] for col in complete_data.columns])
                            test_name = "Friedman test"
                        
                        # Calculate descriptive statistics
                        speed_means = rm_df.groupby('speed')['value'].mean()
                        speed_stds = rm_df.groupby('speed')['value'].std()
                        speed_medians = rm_df.groupby('speed')['value'].median()
                        
                        test_info = {
                            'variable': f"{segment}_{direction}",
                            'group': group,
                            'community': community_idx,
                            'test_name': test_name,
                            'test_statistic': test_statistic,
                            'p_value': p_value,
                            'n_subjects': len(complete_subjects),
                            'speeds_tested': list(speed_means.index),
                            'means': speed_means.to_dict(),
                            'medians': speed_medians.to_dict(),
                            'stds': speed_stds.to_dict(),
                            'parametric_test': use_parametric
                        }
                        
                        results['within_groups_by_community'][community_idx][group][segment][direction] = test_info
                        within_group_tests.append(test_info)
                    
                    except Exception as e:
                        print(f"Error in repeated measures analysis for {group} - {segment}_{direction}: {e}")
                        continue
        
        # Apply multiple comparison corrections within this community for within-group tests
        if within_group_tests:
            p_values = [test['p_value'] for test in within_group_tests]
            
            for method in correction_methods:
                try:
                    rejected, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method=method)
                    
                    print(f"\nWithin-group results for Community {community_idx + 1} (corrected with {method.upper()}):")
                    print(f"{'Group':<12} {'Variable':<18} {'Test':<20} {'Statistic':<12} {'p-value':<12} {'p-corrected':<12} {'Significant':<12}")
                    print("-" * 115)
                    
                    for i, test in enumerate(within_group_tests):
                        sig = "Yes" if rejected[i] else "No"
                        print(f"{test['group']:<12} {test['variable']:<18} {test['test_name']:<20} "
                              f"{test['test_statistic']:<12.3f} {test['p_value']:<12.4f} {p_corrected[i]:<12.4f} {sig:<12}")
                        
                        # Add corrected results
                        test[f'p_corrected_{method}'] = p_corrected[i]
                        test[f'significant_{method}'] = rejected[i]
                        
                        # Perform post-hoc tests if significant
                        if rejected[i] and len(test['speeds_tested']) > 2:
                            try:
                                # Better variable name parsing
                                variable_parts = test['variable'].split('_')
                                if len(variable_parts) >= 2:
                                    direction = variable_parts[-1]  # Last part is direction
                                    segment = '_'.join(variable_parts[:-1])  # Everything else is segment
                                else:
                                    continue
                                
                                # Get the original data for post-hoc analysis
                                group_df = df[df['group'] == test['group']].copy()
                                speed_columns = [f"{segment}_{speed}_{direction}" for speed in test['speeds_tested']]
                                available_columns = [col for col in speed_columns if col in df.columns]
                                
                                if not available_columns:
                                    continue
                                
                                # Reconstruct rm_data for post-hoc
                                rm_data_posthoc = []
                                for idx, row in group_df.iterrows():
                                    subject_id = row['subject_id']
                                    for speed_col in available_columns:
                                        if not pd.isna(row[speed_col]):
                                            speed = speed_col.split('_')[-2]
                                            rm_data_posthoc.append({
                                                'subject_id': subject_id,
                                                'speed': speed,
                                                'value': row[speed_col]
                                            })
                                
                                if not rm_data_posthoc:
                                    continue
                                
                                rm_df_posthoc = pd.DataFrame(rm_data_posthoc)
                                
                                # Filter to complete subjects
                                subject_counts = rm_df_posthoc.groupby('subject_id')['speed'].count()
                                complete_subjects = subject_counts[subject_counts >= 2].index
                                rm_df_posthoc = rm_df_posthoc[rm_df_posthoc['subject_id'].isin(complete_subjects)]
                                
                                if rm_df_posthoc.empty:
                                    continue
                                
                                posthoc_results = perform_pairwise_posthoc(rm_df_posthoc)
                                
                                if posthoc_results:
                                    test['posthoc_results'] = posthoc_results
                                    print(f"    Post-hoc comparisons:")
                                    print(f"    {'Comparison':<20} {'p-value':<12} {'p-corrected':<12} {'Significant':<12}")
                                    print(f"    {'-'*60}")
                                    
                                    for ph_result in posthoc_results:
                                        ph_sig = "Yes" if ph_result['significant'] else "No"
                                        print(f"    {ph_result['comparison']:<20} {ph_result['p_value']:<12.4f} "
                                              f"{ph_result['p_corrected']:<12.4f} {ph_sig:<12}")
                                        
                            except Exception as e:
                                print(f"    Error in post-hoc analysis: {e}")
                                continue
                
                except Exception as e:
                    print(f"Error applying {method} correction: {e}")
        
        # Summary for this community
        results['summary_by_community'][community_idx] = {
            'n_between_group_tests': len([test for test in between_group_tests if test['community'] == community_idx]),
            'n_within_group_tests': len([test for test in within_group_tests if test['community'] == community_idx]),
            'segments': list(community),
            'correction_methods': list(correction_methods),
            'alpha': alpha
        }
    
    return results