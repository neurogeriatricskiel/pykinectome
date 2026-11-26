import numpy as np
import seaborn as sns
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt
import networkx as nx
import os
from src.data_utils.data_loader import expand_marker_list, load_kinectomes
from src.data_utils.groups import CONTROL_GROUP
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec


def plot_avg_matrices(avg_group1, avg_group2, group1, group2, marker_list, task, direction, matrix_type, result_base_path, rho, p_value, suptitle, figname):
    
    """Plot the two group kinectomes (average or std) side by side.

    The control group (``group2``) is drawn on the left, the clinical group
    (``group1``) on the right; each panel is titled with its group name.
    """
    ordered_marker_list = marker_list
    reordered_group1 = avg_group1
    reordered_group2 = avg_group2

    # Create triangular masks (keep only lower triangle)
    mask = np.triu(np.ones_like(reordered_group1, dtype=bool), k=1)

    # Find global min/max for consistent color scaling
    global_min = min(np.min(reordered_group1), np.min(reordered_group2))
    global_max = max(np.max(reordered_group1), np.max(reordered_group2))
    
    # Create figure with gridspec for better control
    fig = plt.figure(figsize=(12, 6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.3)
    
    # Create axes for the two heatmaps and colorbar
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cbar_ax = fig.add_subplot(gs[0, 2])
    
    # Control group (left)
    im1 = sns.heatmap(reordered_group2, 
                      mask=mask,
                      cmap='coolwarm', 
                      vmin=global_min, 
                      vmax=global_max,
                      center=0,
                      xticklabels=ordered_marker_list, 
                      yticklabels=ordered_marker_list, 
                      ax=ax1,
                      cbar=False)
    ax1.set_title(str(group2) if group2 else "")
    ax1.set_xticklabels(ordered_marker_list, rotation=90)
    ax1.set_yticklabels(ordered_marker_list, rotation=0)
    
    # Clinical group (right)
    im2 = sns.heatmap(reordered_group1, 
                      mask=mask,
                      cmap='coolwarm', 
                      vmin=global_min, 
                      vmax=global_max,
                      center=0,
                      xticklabels=ordered_marker_list, 
                      yticklabels=False,  # Remove y-labels from right plot
                      ax=ax2,
                      cbar=False)
    ax2.set_title(str(group1) if group1 else "")
    ax2.set_xticklabels(ordered_marker_list, rotation=90)
    
    # Add single colorbar using the actual heatmap data
    cbar = fig.colorbar(im1.get_children()[0], cax=cbar_ax)
    
    # Add suptitle with correlation info and more top space
    plt.suptitle(f"{suptitle}\nSpearman's rho = {rho:.3f}, p_value = {p_value:.3f}", y=1.05)
    
    # Create result folder and save
    result_folder = Path(result_base_path) / "kinectome_characteristics"
    result_folder.mkdir(parents=True, exist_ok=True)
    
    save_path = result_folder / figname
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()  # Close the figure to free memory

def visualise_allegiance_matrix_with_communities(allegiance_matrix, communities, marker_list, group, task_name, kinematic, direction, result_base_path, correlation_method, full):
    """
    Plot allegiance matrix with community-based reordering and visual community separation.
   
    Parameters:
    -----------
    allegiance_matrix : numpy.ndarray
        The allegiance matrix to visualize
    communities : list of sets
        List of communities, each containing node indices
    marker_list : list
        List of marker names corresponding to the rows/columns of the allegiance matrix
    group : str
        Group name (e.g., 'Parkinson', 'Control')
    task_name : str
        Task name (e.g., 'walkPreferred')
    kinematic : str
        Kinematic type (e.g., 'acc', 'vel')
    direction : str
        Direction (e.g., 'AP', 'ML', 'V')
    result_base_path : str or Path
        Base path for saving results
    """
    
    # Expand marker list if needed for full matrix
    current_marker_list = marker_list.copy()
    if allegiance_matrix.shape != (len(marker_list), len(marker_list)):
        current_marker_list = expand_marker_list(marker_list)
    
    # Create community-based ordering
    community_order = []
    community_boundaries = [0]  # Track boundaries for visual separation
    
    for community in communities:
        community_nodes = sorted(list(community))  # Sort within community for consistency
        community_order.extend(community_nodes)
        community_boundaries.append(len(community_order))
    
    # Reorder matrix and labels
    reordered_matrix = allegiance_matrix[np.ix_(community_order, community_order)]
    reordered_labels = [current_marker_list[i] for i in community_order]
    
    # Create the plot
    plt.figure(figsize=(15, 12))
    
    # Create heatmap
    ax = sns.heatmap(reordered_matrix, 
                     cmap="viridis", 
                     xticklabels=reordered_labels, 
                     yticklabels=reordered_labels,
                     cbar_kws={'label': 'Allegiance Probability'})
    
    # Add boxes around each community
    for i in range(len(community_boundaries) - 1):
        # Get the start and end index for the current community
        start_idx = community_boundaries[i]
        end_idx = community_boundaries[i+1]

        # Calculate the size of the square
        size = end_idx - start_idx

        # Create a Rectangle patch
        rect = Rectangle(
            (start_idx, start_idx),  # (x,y) bottom-left corner
            size,                    # width
            size,                    # height
            linewidth=2,
            edgecolor='red',
            facecolor='none'         # Make the rectangle transparent
        )

        # Add the rectangle to the plot
        ax.add_patch(rect)
    
    # Add community labels
    for i, community in enumerate(communities):
        start_idx = community_boundaries[i]
        end_idx = community_boundaries[i + 1]
        mid_point = (start_idx + end_idx) / 2
        
        # Add text annotation for community
        ax.text(mid_point, -1, f'Community{i+1}', ha='center', va='top', fontweight='bold', fontsize=12)
    
    plt.title(f"Allegiance Matrix - {group} group during {task_name} in {direction} direction ({kinematic} data)\n"
              f"Communities: {len(communities)} detected", fontsize=16, y=1.05)
    
    # Rotate x-axis labels for better readability
    plt.xticks(fontsize = 17, rotation=45, ha='right')
    plt.yticks(fontsize = 17, rotation=0)
    
    # Define result path
    result_folder = Path(result_base_path) / "allegiance_matrices_with_communities"
    result_folder.mkdir(parents=True, exist_ok=True)
    
    # Define save path for the figure
    save_path = result_folder / f"community_ordered_allegiance_{group}_{task_name}_{kinematic}_{correlation_method}{'_full' if full else direction}.png"
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()  # Close figure to free memory
    
    print(f"Saved community-ordered allegiance matrix: {save_path}")


#used in centrality analysis
def plot_community_nodal_strength(df, consensus_communities, results, save_dir="./plots",
                                  conditions=None, correction_method="fdr_bh", y_limits=None):
    """
    Create plots showing nodal strength by community, with separate subplots for each segment
    within the community, showing all speeds and groups, including statistical significance.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with centrality data
    consensus_communities : list of sets
        List of sets containing body segments for each community
    results : dict
        Dictionary containing statistical test results
    save_dir : str
        Directory to save plots

    conditions : list[str], optional
        Condition labels in plot order (``CENTRALITY_CONDITION_TASKS`` values);
        default ['pref', 'fast', 'slow'].
    correction_method : str
        Correction whose results mark significance (first of
        ``CENTRALITY_CORRECTION_METHODS``).
    y_limits : tuple(float, float) or None
        Fixed y-axis range of all subplots (``CENTRALITY_PLOT_YLIM``); None
        (default) sets one range from the data (with room for the
        significance marks).
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import pandas as pd
    import os
    
    def get_significance_symbol(p_value):
        """Convert p-value to significance symbol"""
        if p_value < 0.001:
            return '***'
        elif p_value < 0.01:
            return '**'
        elif p_value < 0.05:
            return '*'
        else:
            return ''
    
    def add_significance_line(ax, x1, x2, y, symbol, offset=0.5):
        """Add significance line and symbol between two positions"""
        line_height = y + offset
        ax.plot([x1, x2], [line_height, line_height], 'k-', linewidth=1)
        ax.plot([x1, x1], [y, line_height], 'k-', linewidth=1)
        ax.plot([x2, x2], [y, line_height], 'k-', linewidth=1)
        ax.text((x1 + x2) / 2, line_height + 0.3, symbol, ha='center', va='bottom', fontsize=17, fontweight='bold')
        return line_height + 2.5  # Return next available height
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Candidate speed tokens, narrowed to those ACTUALLY present in the columns
    # so the plot works whether 1, 2 or 3 walking speeds were analysed (e.g. a
    # walkPreferred-only run yields speeds == ['pref']). Columns are
    # '{segment}_{speed}_{direction}'.
    _all_speeds = list(conditions) if conditions else ['pref', 'fast', 'slow']
    _present_speeds = set()
    _present_dirs = set()
    for c in df.columns:
        if c in ('group', 'subject_id'):
            continue
        parts = c.rsplit('_', 2)
        if len(parts) == 3 and parts[1] in _all_speeds:
            _present_speeds.add(parts[1])
            _present_dirs.add(parts[2])
    speeds = [s for s in _all_speeds if s in _present_speeds]
    if not speeds:
        speeds = list(_all_speeds)
    directions = [d for d in ['AP', 'ML', 'V', 'full'] if d in _present_dirs]
    if not directions:
        directions = ['AP', 'ML', 'V']
    groups = df['group'].unique()

    # Communities in the order given (CONSENSUS_COMMUNITIES); the index must
    # match the community index of ``results``
    consensus_communities = list(consensus_communities)

    def _base_of(seg):
        for ax in ('_AP', '_ML', '_V'):
            if seg.endswith(ax):
                return seg[:-len(ax)]
        return seg
    
    # Colours: one tone per condition (in condition order) within each group;
    # clinical group red/yellow tones, controls blue/green tones
    _disease_tones = ['#FF6B6B', '#FF8E53', '#FFE66D', '#C0392B', '#F5B041']
    _control_tones = ['#4ECDC4', '#96CEB4', '#45B7D1', '#1F618D', '#76D7C4']
    speed_colors = {
        group: {cond: (_control_tones if group == CONTROL_GROUP else _disease_tones)[i % len(_disease_tones)]
                for i, cond in enumerate(_all_speeds)}
        for group in df['group'].unique()
    }
    
    # Fixed y-axis limits for all plots
    _cond_cols = [c for c in df.columns
                  if c not in ('group', 'subject_id') and len(c.rsplit('_', 2)) == 3
                  and c.rsplit('_', 2)[1] in speeds]
    _vals = df[_cond_cols].to_numpy(dtype=float) if _cond_cols else np.array([0.0, 1.0])
    _vmin, _vmax = np.nanmin(_vals), np.nanmax(_vals)
    if y_limits is None:
        _span = (_vmax - _vmin) or 1.0
        y_limits = (_vmin - 0.05 * _span, _vmax + 0.6 * _span)
    elif _vmin < y_limits[0] or _vmax > y_limits[1]:
        print(f"  WARNING: CENTRALITY_PLOT_YLIM = {tuple(y_limits)} does not contain the data "
              f"({_vmin:.1f} to {_vmax:.1f}); boxes outside the range will not be visible. "
              f"Set CENTRALITY_PLOT_YLIM = None for an automatic range.")
    fixed_y_min, fixed_y_max = y_limits
    y_range = fixed_y_max - fixed_y_min
    
    for community_idx, community in enumerate(consensus_communities):
        base_members = set(community)

        for direction in directions:
            # Resolve actual segment node labels present for this community x
            # direction: expanded labels (head_AP) for full, base names otherwise.
            community_segments = []
            for c in df.columns:
                if c in ('group', 'subject_id'):
                    continue
                parts = c.rsplit('_', 2)
                if len(parts) != 3 or parts[1] not in speeds or parts[2] != direction:
                    continue
                seg = parts[0]
                if _base_of(seg) in base_members and seg not in community_segments:
                    community_segments.append(seg)
            community_segments = sorted(community_segments)
            if not community_segments:
                continue

            # Create figure with subplots for each segment in the community
            n_segments = len(community_segments)
            n_cols = min(3, n_segments)  # Max 3 columns
            n_rows = (n_segments + n_cols - 1) // n_cols  # Calculate needed rows
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
            if n_segments == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = axes
            else:
                axes = axes.flatten()
            
            for seg_idx, segment in enumerate(community_segments):
                ax = axes[seg_idx] if n_segments > 1 else axes[0]
                
                # Only show y-label on leftmost subplot of each row
                row = seg_idx // n_cols
                col = seg_idx % n_cols
                if col == 0:
                    ax.set_ylabel('Nodal Strength')
                else:
                    ax.set_ylabel('')
                
                # Prepare data for this segment
                plot_data = []
                box_positions = []
                
                for group in groups:
                    group_df = df[df['group'] == group]
                    
                    for speed in speeds:
                        col_name = f"{segment}_{speed}_{direction}"
                        
                        if col_name in df.columns:
                            values = group_df[col_name].dropna()
                            
                            for value in values:
                                plot_data.append({
                                    'Group': group,
                                    'Speed': speed,
                                    'Value': value,
                                    'Group_Speed': f"{group}_{speed}"
                                })
                
                if plot_data:
                    plot_df = pd.DataFrame(plot_data)
                    
                    # Create box plot
                    box_data = []
                    box_colors = []
                    box_speeds = []
                    
                    # Create positions with spacing between groups
                    pos = 0
                    group_start_positions = {}
                    group_box_index_map = {g: [] for g in groups}  # actual box indices per group
                    box_index = {}  # (group, speed) -> box index (only boxes actually drawn)
                    
                    for group in groups:
                        group_start_positions[group] = pos
                        for speed in speeds:
                            group_speed_data = plot_df[
                                (plot_df['Group'] == group) & 
                                (plot_df['Speed'] == speed)
                            ]['Value']
                            
                            if len(group_speed_data) > 0:
                                group_box_index_map[group].append(len(box_positions))
                                box_index[(group, speed)] = len(box_positions)
                                box_speeds.append(speed)
                                box_data.append(group_speed_data)
                                box_positions.append(pos)
                                box_colors.append(speed_colors.get(group, {}).get(speed, 'gray'))
                            pos += 1.2
                        
                        # Add space between groups
                        pos += 0.3  # Increased spacing between groups
                    
                    if box_data:
                        # Create the box plot
                        bp = ax.boxplot(box_data, positions=box_positions, patch_artist=True,
                                       widths=0.9)        

                        # Color the boxes and add speed labels
                        for i, (patch, color) in enumerate(zip(bp['boxes'], box_colors)):
                            patch.set_facecolor(color)
                            patch.set_alpha(0.8)
                            # Add speed label in the center of the box (vertically)
                            speed_for_this_box = box_speeds[i]
                            # Get the box's vertical center by averaging the 25th and 75th percentiles
                            box_path = patch.get_path()
                            box_vertices = box_path.vertices
                            box_center_y = (max(box_vertices[:, 1]) + min(box_vertices[:, 1])) / 2
                            ax.text(box_positions[i], box_center_y, 
                                speed_for_this_box, ha='center', va='center',
                                fontweight='bold', fontsize=15, color='black')
                            
                        # Get y positions for significance bars
                        # Start from a fixed position relative to the max visible data
                        max_data_y = max([max(data) for data in box_data])
                        current_sig_height = max(max_data_y + 2, fixed_y_max * 0.7)  # Start at 70% of y_max or above data
                        
                        # Add between-group significance (above boxes)
                        if (community_idx in results.get('between_groups_by_community', {}) and
                            segment in results['between_groups_by_community'][community_idx]):
                            
                            segment_results = results['between_groups_by_community'][community_idx][segment]
                            
                            for speed in speeds:
                                if (speed in segment_results and 
                                    direction in segment_results[speed] and
                                    segment_results[speed][direction].get(f'significant_{correction_method}', False)):
                                    
                                    p_val = segment_results[speed][direction][f'p_corrected_{correction_method}']
                                    symbol = get_significance_symbol(p_val)
                                    
                                    if symbol:
                                        # Boxes of this speed in the groups (only boxes actually drawn)
                                        speed_boxes = [box_index[(g, speed)] for g in groups
                                                       if (g, speed) in box_index]
                                        speed_positions = [box_positions[b] for b in speed_boxes]

                                        if len(speed_positions) >= 2:
                                            # Get the max value for this speed across groups for positioning
                                            speed_data_max = max(max(box_data[b]) for b in speed_boxes)
                                            sig_y_start = speed_data_max + 1.5
                                            current_sig_height = add_significance_line(
                                                ax, speed_positions[0], speed_positions[1], 
                                                sig_y_start, symbol, offset=2
                                            )
                        
                        # Add within-group significance (below boxes)
                        if (community_idx in results.get('within_groups_by_community', {})):
                            within_community = results['within_groups_by_community'][community_idx]
                            
                            for group in groups:
                                if (group in within_community and
                                    segment in within_community[group] and
                                    direction in within_community[group][segment]):
                                    
                                    within_result = within_community[group][segment][direction]
                                    
                                    # Check if there's an overall significant effect
                                    if within_result.get(f'significant_{correction_method}', False):
                                        # Get positions for this group's speeds
                                        group_positions_for_sig = []
                                        speed_to_position = {}
                                        
                                        for speed in speeds:
                                            if (group, speed) in box_index:
                                                pos = box_positions[box_index[(group, speed)]]
                                                group_positions_for_sig.append(pos)
                                                speed_to_position[speed] = pos

                                        # Get minimum data value for this group
                                        group_box_indices = group_box_index_map.get(group, [])
                                        if group_box_indices:
                                            min_group_data = min([min(box_data[i]) for i in group_box_indices])
                                            # Start below the minimum data
                                            current_within_height = min_group_data - 1.5
                                        else:
                                            current_within_height = fixed_y_min + 2
                                        
                                        # Check if pairwise results are available
                                        if 'posthoc_results' in within_result:
                                            # Draw individual pairwise comparison lines
                                            for posthoc in within_result['posthoc_results']:
                                                if posthoc.get('significant', False):
                                                    pair_p_val = posthoc['p_corrected']
                                                    pair_symbol = get_significance_symbol(pair_p_val)
                                                    
                                                    if pair_symbol:
                                                        speed1 = posthoc['level1']
                                                        speed2 = posthoc['level2']
                                                        
                                                        if speed1 in speed_to_position and speed2 in speed_to_position:
                                                            pos1 = speed_to_position[speed1]
                                                            pos2 = speed_to_position[speed2]
                                                            
                                                            # Draw bracket going upward
                                                            line_y = current_within_height
                                                            ax.plot([pos1, pos2], [line_y, line_y], 'k-', linewidth=1)
                                                            ax.plot([pos1, pos1], [line_y, line_y + 0.5], 'k-', linewidth=1)
                                                            ax.plot([pos2, pos2], [line_y, line_y + 0.5], 'k-', linewidth=1)
                                                            ax.text((pos1 + pos2) / 2, line_y - 0.6, 
                                                                   pair_symbol, ha='center', va='top', fontsize=15, fontweight='bold')
                                                            
                                                            current_within_height = line_y - 2.5  # Stack multiple comparisons with more space
                                        
                                        else:
                                            # Fallback: if no pairwise results, draw overall significance line
                                            if len(group_positions_for_sig) >= 2:
                                                p_val = within_result[f'p_corrected_{correction_method}']
                                                symbol = get_significance_symbol(p_val)
                                                
                                                line_start = min(group_positions_for_sig)
                                                line_end = max(group_positions_for_sig)
                                                
                                                ax.plot([line_start, line_end], 
                                                       [current_within_height, current_within_height], 
                                                       'k-', linewidth=1)
                                                ax.plot([line_start, line_start], 
                                                       [current_within_height, current_within_height + 0.5], 
                                                       'k-', linewidth=1)
                                                ax.plot([line_end, line_end], 
                                                       [current_within_height, current_within_height + 0.5], 
                                                       'k-', linewidth=1)
                                                ax.text((line_start + line_end) / 2, current_within_height - 0.5, 
                                                       symbol, ha='center', va='top', fontsize=15, fontweight='bold')
                        
                        # Set fixed y-axis limits for all subplots
                        ax.set_ylim(fixed_y_min, fixed_y_max)
                        
                        # Center each group's label on the boxes actually drawn for
                        # that group (robust when some speeds are missing, e.g. a
                        # walkPreferred-only run). Labels use the real group names.
                        for gname in list(groups):
                            g_positions = [box_positions[i]
                                           for i in group_box_index_map.get(gname, [])]
                            if g_positions:
                                # x in data units, y just below the axis (axes fraction)
                                ax.text(np.mean(g_positions), -0.04, str(gname),
                                        ha='center', va='top', transform=ax.get_xaxis_transform(),
                                        fontweight='bold', fontsize=12)
                                       
                ax.set_title(f'{segment}', fontsize = 15, fontweight='bold')
                ax.grid(True, alpha=0.2, axis='y')  # Only horizontal grid lines
                ax.tick_params(axis='x', which='both', length=4, width=1, direction='out')
                if box_positions:
                    ax.set_xticks(box_positions, labels=[])  # Show ticks at box positions but no labels
            
            # Hide empty subplots
            for seg_idx in range(len(community_segments), len(axes)):
                axes[seg_idx].set_visible(False)
            
            plt.tight_layout()
            
            # Save the plot
            filename = f"community_{community_idx + 1}_{direction}_nodal_strength.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            print(f"Saved plot: {filepath}")

def plot_permutation_histogram(rhos, true_rho, perm_p, results_path, task, kinematic, direction, matrix_type, correlation_method):
    """Histogram of the permutation null distribution of Spearman's rho
    between two group matrices, with the observed rho as a dashed line."""
    fig, ax = plt.subplots()
    ax.hist(rhos, bins=20)
    ax.axvline(true_rho, color='r', linestyle='--', label=f"observed rho = {true_rho:.3f}")
    ax.set(title=f"Permutation null distribution of Spearman's rho (p = {perm_p:.3f})",
           ylabel="count", xlabel="Spearman's rho (permuted marker labels)")
    ax.legend(fontsize=8)

    if matrix_type.startswith('allegiance'):
        save_dir = Path(results_path) / "modularity" / "allegiance_matrices"
    else:
        save_dir = Path(results_path) / "kinectome_characteristics"
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / f'permutation_{task}_{kinematic}_{direction}_{matrix_type}_{correlation_method}.png', dpi=600)
    plt.close(fig)

def create_sample_size_plots(sample_size_results, observed_rhos, task_names, kinematics_list,
                             matrix_type, subset_fractions, group1, group2,
                             result_base_path="results"):
    """Plot how the group-kinectome correlation behaves across sample sizes.

    Saves three figures per kinematic signal to
    ``result_base_path/kinectome_characteristics/sample_size_analysis/``:

    1. mean ± SD of the subsample rhos vs. sample size, with the full-sample rho;
    2. coefficient of variation of the subsample rhos vs. sample size;
    3. distributions of the subsample rhos at the smallest, middle and
       largest fraction of ``subset_fractions``.

    Parameters
    ----------
    sample_size_results, observed_rhos : dict
        Output of ``kinectome_characteristics.sample_size_adequacy_analysis``.
    task_names : list[str]
        Tasks (one row of subplots each).
    kinematics_list : list[str]
        Kinematic signals (one set of figures each).
    matrix_type : str
        ``'avg'`` or ``'std'``.
    subset_fractions : list[float]
        Subset fractions analysed.
    group1, group2 : str
        Names of the two groups whose kinectomes are correlated (shown in
        the figure titles).
    result_base_path : str or Path
        Results folder.
    """
    output_dir = Path(result_base_path) / "kinectome_characteristics" / "sample_size_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Derive directions from the data: 'full' for full kinectomes, AP/ML/V otherwise.
    directions = None
    for _task in task_names:
        if _task in observed_rhos:
            for _kin in kinematics_list:
                if _kin in observed_rhos[_task] and observed_rhos[_task][_kin]:
                    directions = list(observed_rhos[_task][_kin].keys())
                    break
        if directions:
            break
    if not directions:
        directions = ['AP', 'ML', 'V']
    n_dir = len(directions)

    for kinematic in kinematics_list:
        # Plot 1: Mean and variability vs sample size (n_task x n_dir subplots)
        fig1, axes1 = plt.subplots(len(task_names), n_dir,
                                   figsize=(6 * n_dir, 4 * len(task_names)), squeeze=False)
        fig1.suptitle(f'Correlation Stability vs Sample Size ({group1} vs {group2}) - {kinematic} ({matrix_type})', fontsize=16)

        for i, task in enumerate(task_names):
            for j, direction in enumerate(directions):
                ax = axes1[i, j]

                means = []
                stds = []
                sample_percentages = [int(f * 100) for f in subset_fractions]
                observed_rho = observed_rhos[task][kinematic][direction]

                for frac in subset_fractions:
                    subsample_rhos = sample_size_results[frac][task][kinematic][direction]
                    if len(subsample_rhos) > 0:
                        means.append(np.mean(subsample_rhos))
                        stds.append(np.std(subsample_rhos))
                    else:
                        means.append(np.nan)
                        stds.append(np.nan)

                means = np.array(means)
                stds = np.array(stds)

                # Remove NaN values for plotting
                valid_idx = ~np.isnan(means)
                if np.any(valid_idx):
                    ax.errorbar(np.array(sample_percentages)[valid_idx], means[valid_idx],
                                yerr=stds[valid_idx], marker='o', linestyle='-', linewidth=2,
                                markersize=6, capsize=5, label='Subsample mean ± SD')

                    # Full-sample value as horizontal line
                    if observed_rho is not None:
                        ax.axhline(observed_rho, color='red', linestyle='--', linewidth=2,
                                   label=f'Observed ρ = {observed_rho:.3f}')

                    ax.legend(fontsize=9)
                    ax.set_xlabel('Sample Size (%)', fontsize=10)
                    ax.set_ylabel('Correlation (ρ)', fontsize=10)
                    ax.grid(True, alpha=0.3)
                    # rho can be negative: extend the range below 0 when needed
                    lo = np.nanmin(np.r_[means[valid_idx] - stds[valid_idx],
                                         [observed_rho if observed_rho is not None else 0.0]])
                    ax.set_ylim(min(0.0, lo - 0.05), 1.0)
                else:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

                ax.set_title(f"{task.replace('walk', '')} - {direction}", fontsize=12)

        plt.tight_layout()
        filepath1 = output_dir / f'sample_size_stability_{kinematic}_{matrix_type}.png'
        plt.savefig(filepath1, dpi=600, bbox_inches='tight')
        plt.close(fig1)

        # Plot 2: Coefficient of variation (CV) vs sample size
        fig2, axes2 = plt.subplots(len(task_names), n_dir, figsize=(6 * n_dir, 4 * len(task_names)), squeeze=False)
        fig2.suptitle(f'Coefficient of Variation vs Sample Size ({group1} vs {group2}) - {kinematic} ({matrix_type})', fontsize=16)

        for i, task in enumerate(task_names):
            for j, direction in enumerate(directions):
                ax = axes2[i, j]

                cvs = []
                sample_percentages = [int(f * 100) for f in subset_fractions]

                for frac in subset_fractions:
                    subsample_rhos = sample_size_results[frac][task][kinematic][direction]
                    if len(subsample_rhos) > 0:
                        mean_rho = np.mean(subsample_rhos)
                        std_rho = np.std(subsample_rhos)
                        cv = (std_rho / mean_rho) * 100 if mean_rho != 0 else np.nan
                        cvs.append(cv)
                    else:
                        cvs.append(np.nan)

                cvs = np.array(cvs)
                valid_idx = ~np.isnan(cvs)

                if np.any(valid_idx):
                    ax.plot(np.array(sample_percentages)[valid_idx], cvs[valid_idx],
                            marker='o', linestyle='-', linewidth=2, markersize=6, color='purple')
                    ax.set_xlabel('Sample Size (%)', fontsize=10)
                    ax.set_ylabel('Coefficient of Variation (%)', fontsize=10)
                    ax.grid(True, alpha=0.3)

                    # Reference line at 5% CV
                    ax.axhline(5, color='green', linestyle=':', linewidth=2, alpha=0.7,
                               label='5% CV threshold')
                    ax.legend(fontsize=9)
                else:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)

                ax.set_title(f"{task.replace('walk', '')} - {direction}", fontsize=12)

        plt.tight_layout()
        filepath2 = output_dir / f'coefficient_variation_{kinematic}_{matrix_type}.png'
        plt.savefig(filepath2, dpi=600, bbox_inches='tight')
        plt.close(fig2)

        # Plot 3: Distributions at key sample sizes (smallest, middle, largest fraction)
        _fracs = sorted(subset_fractions)
        key_fractions = list(dict.fromkeys([_fracs[0], _fracs[len(_fracs) // 2], _fracs[-1]]))
        fig3, axes3 = plt.subplots(len(task_names), n_dir, figsize=(6 * n_dir, 4 * len(task_names)), squeeze=False)
        fig3.suptitle(f'Subsample Distributions at Key Sample Sizes ({group1} vs {group2}) - {kinematic} ({matrix_type})', fontsize=16)

        colors = ['lightcoral', 'skyblue', 'lightgreen']
        alphas = [0.6, 0.7, 0.8]

        for i, task in enumerate(task_names):
            for j, direction in enumerate(directions):
                ax = axes3[i, j]

                observed_rho = observed_rhos[task][kinematic][direction]

                for k, frac in enumerate(key_fractions):
                    subsample_rhos = sample_size_results.get(frac, {}).get(task, {}).get(kinematic, {}).get(direction, [])
                    if len(subsample_rhos) > 0:
                        ax.hist(subsample_rhos, bins=20, alpha=alphas[k], color=colors[k],
                                edgecolor='black', linewidth=0.5,
                                label=f'{int(frac*100)}% sample (μ={np.mean(subsample_rhos):.3f})')

                if observed_rho is not None:
                    ax.axvline(observed_rho, color='red', linestyle='--', linewidth=2,
                               label=f'Observed ρ = {observed_rho:.3f}')

                ax.legend(fontsize=8)
                ax.set_xlabel('Correlation (ρ)', fontsize=10)
                ax.set_ylabel('Frequency', fontsize=10)
                ax.grid(True, alpha=0.3)

                ax.set_title(f"{task.replace('walk', '')} - {direction}", fontsize=12)

        plt.tight_layout()
        filepath3 = output_dir / f'distribution_comparison_{kinematic}_{matrix_type}.png'
        plt.savefig(filepath3, dpi=600, bbox_inches='tight')
        plt.close(fig3)

        print(f"Saved sample size analysis plots for {kinematic}:")
        print(f"  - Stability plot: {filepath1}")
        print(f"  - CV plot: {filepath2}")
        print(f"  - Distribution comparison: {filepath3}")


def plot_community_nodal_strength_single_task(df, consensus_communities, task_prefix,
                                              save_dir="./plots", group_order=None,
                                              correction_method="fdr_bh", remove_outliers=True,
                                              outlier_k=1.5):
    """
    Nodal-strength plots for a task WITHOUT speed conditions (e.g. walkStroop).

    Unlike plot_community_nodal_strength (which draws one box per speed and
    tests within-group across speeds), this draws a single box per group for
    each segment and tests only the between-group difference (Mann-Whitney U,
    corrected with ``correction_method`` across segments within each
    community x direction).

    Parameters
    ----------
    df : pandas.DataFrame
        Centrality DataFrame with columns '{segment}_{task_prefix}_{direction}'.
    consensus_communities : list of (set or list)
        Communities of body segments; subplot order follows list order.
    task_prefix : str
        Column task token to plot (e.g. 'stroop'), matching export_centrality_to_csv.
    save_dir : str
        Output directory.
    group_order : list or None
        Explicit group order; defaults to the order found in df['group'].
    correction_method : str
        ``statsmodels`` ``multipletests`` method (first of
        ``CENTRALITY_CORRECTION_METHODS``).
    remove_outliers : bool
        Remove outliers within each group before the test (``REMOVE_OUTLIERS``);
        the boxes show all values.
    outlier_k : float
        IQR multiplier (``OUTLIER_IQR_K``).

    The test results are also saved as ``centrality_statistics_<task_prefix>.csv``
    in ``save_dir``.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    from src.data_utils.statistics import remove_outliers_within_groups

    stats_rows = []

    os.makedirs(save_dir, exist_ok=True)

    # Derive the direction token(s) actually present in the DataFrame for this
    # task, instead of assuming AP/ML/V. Columns are '{segment}_{task}_{dir}'.
    # For full kinectomes the only token is 'full'; for directional it is AP/ML/V.
    present_dirs = set()
    for c in df.columns:
        if c in ('group', 'subject_id'):
            continue
        parts = c.rsplit('_', 2)
        if len(parts) == 3 and parts[1] == task_prefix:
            present_dirs.add(parts[2])
    directions = [d for d in ['AP', 'ML', 'V', 'full'] if d in present_dirs]
    if not directions:
        directions = ['AP', 'ML', 'V']

    groups = list(group_order) if group_order is not None else list(df['group'].unique())

    def sig_symbol(p):
        if p is None or np.isnan(p):
            return ''
        if p < 0.001:
            return '***'
        if p < 0.01:
            return '**'
        if p < 0.05:
            return '*'
        return ''

    # Per-group colours: control group blue-green, clinical group red
    group_colors = {g: ('#4ECDC4' if g == CONTROL_GROUP else '#FF6B6B') for g in groups}

    def _base_of(seg):
        """Strip a trailing direction axis suffix (_AP/_ML/_V) from a segment
        node label, so expanded full labels (head_AP) map to base names (head)."""
        for ax in ('_AP', '_ML', '_V'):
            if seg.endswith(ax):
                return seg[:-len(ax)]
        return seg

    for community_idx, community in enumerate(consensus_communities):
        base_members = set(community) if isinstance(community, (set, frozenset)) else set(community)

        for direction in directions:
            # Resolve the actual segment columns for this community x direction.
            # Column format is '{segment}_{task}_{direction}'. For full kinectomes
            # the segment is an expanded node label (head_AP); we keep those whose
            # base name is in this community. For directional the segment is a base
            # name and maps directly.
            community_segments = []
            suffix = f"_{task_prefix}_{direction}"
            for c in df.columns:
                if not c.endswith(suffix):
                    continue
                segment = c[: -len(suffix)]
                if _base_of(segment) in base_members:
                    community_segments.append(segment)
            community_segments = sorted(community_segments)
            if not community_segments:
                continue

            # --- Between-group stats for this community x direction ---
            # Collect p-values per segment, then FDR-correct across segments.
            seg_pvals = {}
            seg_group_values = {}
            for segment in community_segments:
                col = f"{segment}_{task_prefix}_{direction}"
                if col not in df.columns:
                    continue
                vals_by_group = {}
                for group in groups:
                    v = df.loc[df['group'] == group, col].dropna().to_numpy()
                    vals_by_group[group] = v
                seg_group_values[segment] = vals_by_group

                if len(groups) == 2:
                    g1, g2 = groups
                    # Test on the values without outliers (within each group)
                    if remove_outliers:
                        test_vals, n_out = remove_outliers_within_groups(vals_by_group, outlier_k)
                    else:
                        test_vals, n_out = vals_by_group, {g: 0 for g in groups}
                    if len(test_vals[g1]) >= 2 and len(test_vals[g2]) >= 2:
                        try:
                            u, p = stats.mannwhitneyu(test_vals[g1], test_vals[g2],
                                                      alternative='two-sided')
                        except ValueError:
                            u, p = np.nan, np.nan
                        seg_pvals[segment] = p
                        stats_rows.append({
                            'community': community_idx + 1, 'segment': segment,
                            'task': task_prefix, 'direction': direction,
                            'test': 'Mann-Whitney U', 'statistic': u, 'p_value': p,
                            **{f'{g}_n': len(test_vals[g]) for g in groups},
                            **{f'{g}_n_outliers': n_out[g] for g in groups},
                            **{f'{g}_mean': float(np.mean(test_vals[g])) for g in groups},
                        })

            # FDR correction across segments that yielded a p-value
            corrected = {}
            if seg_pvals:
                seg_keys = list(seg_pvals.keys())
                raw = [seg_pvals[k] for k in seg_keys]
                mask = [not (r is None or np.isnan(r)) for r in raw]
                if any(mask):
                    raw_valid = [raw[i] for i in range(len(raw)) if mask[i]]
                    _, p_corr, _, _ = multipletests(raw_valid, alpha=0.05, method=correction_method)
                    j = 0
                    for i, k in enumerate(seg_keys):
                        if mask[i]:
                            corrected[k] = p_corr[j]
                            j += 1
            for row in stats_rows:
                if row['community'] == community_idx + 1 and row['direction'] == direction:
                    row[f'p_corrected_{correction_method}'] = corrected.get(row['segment'], np.nan)

            # --- Figure ---
            n_segments = len(community_segments)
            n_cols = min(3, n_segments)
            n_rows = (n_segments + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
            if n_segments == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = np.atleast_1d(axes)
            else:
                axes = axes.flatten()

            for seg_idx, segment in enumerate(community_segments):
                ax = axes[seg_idx]
                col = f"{segment}_{task_prefix}_{direction}"

                if col not in df.columns or segment not in seg_group_values:
                    ax.set_visible(False)
                    continue

                vals_by_group = seg_group_values[segment]
                box_data, box_positions, box_colors = [], [], []
                pos = 0
                group_centers = {}
                for group in groups:
                    v = vals_by_group[group]
                    if len(v) > 0:
                        box_data.append(v)
                        box_positions.append(pos)
                        box_colors.append(group_colors.get(group, 'gray'))
                        group_centers[group] = pos
                    pos += 1.2

                if box_data:
                    bp = ax.boxplot(box_data, positions=box_positions, patch_artist=True,
                                    widths=0.8)
                    for patch, color in zip(bp['boxes'], box_colors):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.8)

                    # Between-group significance bracket
                    if segment in corrected and len(box_positions) >= 2:
                        symbol = sig_symbol(corrected[segment])
                        if symbol:
                            y = max(np.max(d) for d in box_data)
                            h = y + 0.05 * (abs(y) + 1)
                            x1, x2 = box_positions[0], box_positions[1]
                            ax.plot([x1, x1, x2, x2],
                                    [y, h, h, y], 'k-', linewidth=1)
                            ax.text((x1 + x2) / 2, h, symbol,
                                    ha='center', va='bottom', fontsize=16, fontweight='bold')

                    ax.set_xticks(list(group_centers.values()))
                    ax.set_xticklabels(list(group_centers.keys()), fontsize=11)

                ax.set_title(f'{segment}', fontsize=14, fontweight='bold')
                if seg_idx % n_cols == 0:
                    ax.set_ylabel('Nodal Strength')
                ax.grid(True, alpha=0.2, axis='y')

            for seg_idx in range(len(community_segments), len(axes)):
                axes[seg_idx].set_visible(False)

            fig.suptitle(f'Community {community_idx + 1} — {task_prefix} — {direction}',
                         fontsize=15, fontweight='bold')
            plt.tight_layout()
            filename = f"community_{community_idx + 1}_{task_prefix}_{direction}_nodal_strength.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved plot: {filepath}")

    if stats_rows:
        pd.DataFrame(stats_rows).to_csv(os.path.join(save_dir, f"centrality_statistics_{task_prefix}.csv"), index=False)


# ===========================================================================
# Full-kinectome visualisations (single subject, single gait cycle).
# Valid ONLY for full kinectomes (full=True): a square matrix whose axes are
# the markers expanded across AP/ML/V via expand_marker_list.
# ===========================================================================

def _full_labels_and_bases(marker_list, n_nodes, exclude_markers=None):
    """Return (labels, bases, keep_idx) for a full kinectome.

    labels : expanded node labels ('head_AP', 'head_ML', ...) from
             expand_marker_list, so ordering matches every other full routine.
    bases  : base marker per node ('head'), stripping a trailing _AP/_ML/_V,
             used to group axis labels.
    keep_idx : indices (into the ORIGINAL n_nodes) of the nodes to keep after
             dropping every direction of each marker in ``exclude_markers``.
             Callers must slice the kinectome with np.ix_(keep_idx, keep_idx).

    ``exclude_markers`` holds BASE marker names (e.g. 'elbow_las'), matching the
    values in config.EXCLUDE_MARKERS_BY_TASK; all 3 directions of each are
    dropped. None/empty keeps everything.

    Raises if the (pre-exclusion) label count does not match the matrix size -
    the guard that keeps these functions full-only.
    """
    full_labels = expand_marker_list(list(marker_list))
    if len(full_labels) != n_nodes:
        raise ValueError(
            f"visualise_* (full only): expanded label count ({len(full_labels)}) "
            f"does not match matrix size ({n_nodes}). These functions require a "
            f"full kinectome built from marker_list via expand_marker_list.")

    def _base(lbl):
        for ax in ("_AP", "_ML", "_V"):
            if lbl.endswith(ax):
                return lbl[:-len(ax)]
        return lbl

    excl = set(exclude_markers or [])
    keep_idx = [i for i, l in enumerate(full_labels) if _base(l) not in excl]
    labels = [full_labels[i] for i in keep_idx]
    bases = [_base(full_labels[i]) for i in keep_idx]
    return labels, bases, np.asarray(keep_idx, dtype=int)


def visualise_full_kinectome_graph(kinectome, marker_list, sub_id, task_name,
                                   kinematics, cycle_index, result_base_path,
                                   correlation_method="pearson",
                                   edge_threshold=0.0, weight_edges=True,
                                   figname=None, exclude_markers=None):
    """Draw a FULL kinectome as a graph: one node per marker-direction
    (head_AP, head_ML, head_V, ...), all nodes mutually connected.

    Nodes are coloured by direction (AP/ML/V) and placed on a circular layout
    so the 3 directions form contiguous arcs; edges are the kinectome
    correlations, coloured by sign (red +, blue -) with width/alpha scaled by
    |r|. edge_threshold hides weak edges to keep the complete graph readable.

    Full kinectomes only; plots one gait cycle, never a group mean.
    """
    kinectome = np.asarray(kinectome, dtype=float)
    if kinectome.ndim != 2 or kinectome.shape[0] != kinectome.shape[1]:
        raise ValueError("visualise_full_kinectome_graph expects a single 2D "
                         "square full kinectome.")

    labels, bases, keep_idx = _full_labels_and_bases(
        marker_list, kinectome.shape[0], exclude_markers)
    kinectome = kinectome[np.ix_(keep_idx, keep_idx)]
    n = len(labels)

    def _dir(lbl):
        for ax in ("AP", "ML", "V"):
            if lbl.endswith("_" + ax):
                return ax
        return "full"
    node_dirs = [_dir(l) for l in labels]
    dir_color = {"AP": "tab:blue", "ML": "tab:orange", "V": "tab:green",
                 "full": "tab:gray"}

    G = nx.Graph()
    for i, lbl in enumerate(labels):
        G.add_node(i, label=lbl, base=bases[i], direction=node_dirs[i])
    for i in range(n):
        for j in range(i + 1, n):
            w = kinectome[i, j]
            if np.isnan(w) or abs(w) < edge_threshold:
                continue
            G.add_edge(i, j, weight=float(w))

    order = sorted(range(n),
                   key=lambda i: (["AP", "ML", "V", "full"].index(node_dirs[i]), i))
    pos = {}
    for rank, node in enumerate(order):
        theta = 2.0 * np.pi * rank / n
        pos[node] = (np.cos(theta), np.sin(theta))

    fig, ax = plt.subplots(figsize=(13, 13))
    weights = np.array([abs(d["weight"]) for _, _, d in G.edges(data=True)])
    wmax = weights.max() if weights.size else 1.0
    for u, v, d in G.edges(data=True):
        w = d["weight"]
        a = min(1.0, 0.08 + 0.92 * (abs(w) / wmax)) if wmax > 0 else 0.2
        lw = (0.3 + 2.7 * (abs(w) / wmax)) if weight_edges else 0.6
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=("tab:red" if w >= 0 else "tab:blue"),
                alpha=a, linewidth=lw, zorder=1)

    for i in range(n):
        ax.scatter(*pos[i], s=260, color=dir_color[node_dirs[i]],
                   edgecolors="black", linewidths=0.6, zorder=3)

    for i in range(n):
        x, y = pos[i]
        theta = np.degrees(np.arctan2(y, x))
        ha = "left" if x >= 0 else "right"
        rot = theta if x >= 0 else theta + 180
        ax.text(1.08 * x, 1.08 * y, labels[i], rotation=rot,
                rotation_mode="anchor", ha=ha, va="center", fontsize=14, zorder=4)

    from matplotlib.lines import Line2D
    dir_handles = [Line2D([0], [0], marker="o", linestyle="", markersize=10,
                          markerfacecolor=dir_color[d], markeredgecolor="black",
                          label=d) for d in ["AP", "ML", "V"] if d in node_dirs]
    sign_handles = [Line2D([0], [0], color="tab:red", lw=3, label="positive"),
                    Line2D([0], [0], color="tab:blue", lw=3, label="negative")]
    leg1 = ax.legend(handles=dir_handles, title="node direction",
                     loc="upper left", bbox_to_anchor=(1.14, 1.18), fontsize=15,
                     title_fontsize=16)
    ax.add_artist(leg1)
    ax.legend(handles=sign_handles, title="edge sign",
              loc="upper left", bbox_to_anchor=(1.14, 1.02), fontsize=15,
              title_fontsize=16)

    thr_txt = f", |r| >= {edge_threshold:g}" if edge_threshold > 0 else ""
    fig.suptitle(f"Full kinectome graph - {sub_id}, {task_name}, "
                 f"{kinematics.upper()}, cycle {cycle_index}{thr_txt}",
                 fontsize=20, y=1.02)
    ax.set_aspect("equal")
    ax.axis("off")

    result_folder = Path(result_base_path) / "kinectome_graphs"
    result_folder.mkdir(parents=True, exist_ok=True)
    if figname is None:
        figname = (f"graph_{sub_id}_{task_name}_{kinematics}_"
                   f"{correlation_method}_full_cycle{cycle_index:03d}.png")
    plt.savefig(result_folder / figname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved kinectome graph: {result_folder / figname}")


def visualise_full_kinectome_matrix(kinectome, marker_list, sub_id, task_name,
                                    kinematics, cycle_index, result_base_path,
                                    correlation_method="pearson", figname=None,
                                    exclude_markers=None):
    """Plot a FULL kinectome heatmap with grouped marker-direction labels: each
    base marker (head, ster, ...) spans its 3 direction rows (AP/ML/V) and is
    annotated once with a curly-brace bracket + base name, instead of repeating
    the marker on every tick.

    Full kinectomes only; plots one gait cycle, never a group mean.
    """
    kinectome = np.asarray(kinectome, dtype=float)
    if kinectome.ndim != 2 or kinectome.shape[0] != kinectome.shape[1]:
        raise ValueError("visualise_full_kinectome_matrix expects a single 2D "
                         "square full kinectome.")

    labels, bases, keep_idx = _full_labels_and_bases(
        marker_list, kinectome.shape[0], exclude_markers)
    kinectome = kinectome[np.ix_(keep_idx, keep_idx)]
    n = len(labels)

    def _dir(lbl):
        for ax in ("AP", "ML", "V"):
            if lbl.endswith("_" + ax):
                return ax
        return lbl
    tick_txt = [_dir(l) for l in labels]

    groups, start = [], 0
    for i in range(1, n + 1):
        if i == n or bases[i] != bases[start]:
            groups.append((bases[start], start, i))
            start = i

    vmin, vmax = (-1, 1) if np.nanmin(kinectome) < 0 else (0, 1)

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(kinectome, dtype=bool), k=1)
    sns.heatmap(kinectome, mask=mask, cmap="coolwarm", vmin=vmin, vmax=vmax,
                center=0, square=True, ax=ax,
                xticklabels=tick_txt, yticklabels=tick_txt,
                cbar_kws={"label": "correlation"})
    ax.set_xticklabels(tick_txt, rotation=90, fontsize=12)
    ax.set_yticklabels(tick_txt, rotation=0, fontsize=12)
    # bigger colorbar label + ticks
    cbar = ax.collections[0].colorbar
    cbar.set_label("correlation", fontsize=15)
    cbar.ax.tick_params(labelsize=12)

    def _brace_y(y0, y1, base):
        xb = -1.8
        ax.plot([xb, xb - 0.6, xb - 0.6, xb],
                [y0 + 0.1, y0 + 0.1, y1 - 0.1, y1 - 0.1],
                color="black", linewidth=1.0, clip_on=False)
        ax.text(xb - 1.0, (y0 + y1) / 2, base, ha="right", va="center",
                fontsize=14, fontweight="bold", clip_on=False)

    def _brace_x(x0, x1, base):
        yb = n + 1.8
        ax.plot([x0 + 0.1, x0 + 0.1, x1 - 0.1, x1 - 0.1],
                [yb, yb + 0.6, yb + 0.6, yb],
                color="black", linewidth=1.0, clip_on=False)
        ax.text((x0 + x1) / 2, yb + 1.0, base, ha="center", va="top",
                fontsize=14, fontweight="bold", rotation=90, clip_on=False)

    for base, s, e in groups:
        _brace_y(s, e, base)
        _brace_x(s, e, base)
        if s != 0:
            ax.axhline(s, color="gray", linewidth=0.5, alpha=0.5)
            ax.axvline(s, color="gray", linewidth=0.5, alpha=0.5)

    ax.set_title(f"Full kinectome - {sub_id}, {task_name}, "
                 f"{kinematics.upper()}, cycle {cycle_index}", fontsize=20, y=1.04)

    result_folder = Path(result_base_path) / "kinectomes"
    result_folder.mkdir(parents=True, exist_ok=True)
    if figname is None:
        figname = (f"kinectome_{sub_id}_{task_name}_{kinematics}_"
                   f"{correlation_method}_full_cycle{cycle_index:03d}.png")
    plt.savefig(result_folder / figname, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved full kinectome heatmap: {result_folder / figname}")


def plot_example_kinectome(sub_id, task_name, cycle, kinectome_path, tracksys, runs, pd_on,
                           kinematics, marker_list, full, correlation_method, result_base_path,
                           exclude_markers=None, edge_threshold=0.3):
    """Plot one participant's single-gait-cycle kinectome as a graph and a heatmap.

    Shows what a kinectome looks like: one saved kinectome (no averaging) is
    drawn as a complete graph (:func:`visualise_full_kinectome_graph`) and as a
    heatmap with grouped marker labels (:func:`visualise_full_kinectome_matrix`).
    Full kinectomes only.

    Parameters
    ----------
    sub_id : str
        Participant ID (e.g. ``'pp110'``).
    task_name : str
        Task (one of ``TASK_NAMES``).
    cycle : int or None
        Gait-cycle index (0 = first cycle); ``None`` plots every cycle.
    kinectome_path : str or Path
        Kinectome folder (``KINECTOME_SAVE_PATH``).
    tracksys : str
        Tracking system (e.g. ``'omc'``).
    runs : list[str]
        Medication conditions (``RUN``); the first is used unless the
        participant is in ``pd_on``. Controls are found without a run token.
    pd_on : list[str]
        Participants measured in the medication-ON condition.
    kinematics : str
        Kinematic signal (e.g. ``'acc'``).
    marker_list : list[str]
        Marker names in the saved kinectome order (``MARKER_LIST_AFFECT``).
    full : bool
        Must be True (full kinectomes).
    correlation_method : str
        Correlation method of the kinectomes (e.g. ``'pears'``).
    result_base_path : str or Path
        Results folder. The graph goes to ``kinectome_graphs/``, the heatmap
        to ``kinectomes/``.
    exclude_markers : list[str], optional
        Markers to leave out (e.g. ``EXCLUDE_MARKERS_BY_TASK[task_name]``).
    edge_threshold : float, optional
        Graph only: edges with |r| below this are hidden (0 shows all).
    """
    if not full:
        print("Example kinectome plot: requires full kinectomes (FULL = True). Skipped.")
        return

    run = 'on' if sub_id in pd_on else (runs[0] if isinstance(runs, (list, tuple)) else runs)
    kinectomes = load_kinectomes(kinectome_path, sub_id, task_name, tracksys, run,
                                 kinematics, full, correlation_method)
    if not kinectomes:
        print(f"Example kinectome plot: no kinectome found for {sub_id}, {task_name} "
              f"({tracksys}, {kinematics}, {correlation_method}) in {kinectome_path}. Skipped.")
        return

    if cycle is None:
        cycle_indices = range(len(kinectomes))
    elif 0 <= cycle < len(kinectomes):
        cycle_indices = [cycle]
    else:
        print(f"Example kinectome plot: cycle {cycle} is out of range — {sub_id} has "
              f"{len(kinectomes)} cycles in {task_name} (0..{len(kinectomes) - 1}). Skipped.")
        return

    if exclude_markers:
        print(f"Example kinectome plot: leaving out {len(exclude_markers)} marker(s) "
              f"for {task_name}: {exclude_markers}")

    for ci in cycle_indices:
        visualise_full_kinectome_graph(
            kinectomes[ci], marker_list, sub_id, task_name, kinematics, ci, result_base_path,
            correlation_method=correlation_method, edge_threshold=edge_threshold,
            exclude_markers=exclude_markers,
        )
        visualise_full_kinectome_matrix(
            kinectomes[ci], marker_list, sub_id, task_name, kinematics, ci, result_base_path,
            correlation_method=correlation_method, exclude_markers=exclude_markers,
        )