"""
Visualization functions for meta-analysis plots.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

logger = logging.getLogger(__name__)

# Set matplotlib defaults
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10


def create_forest_plot(
    study_results: List[Dict[str, Any]],
    pooled_effect: float,
    pooled_ci_lower: float,
    pooled_ci_upper: float,
    effect_measure: str = "Effect",
    title: str = "Forest Plot",
    output_path: Optional[str] = None,
    show_weights: bool = True,
    null_effect: float = 0,
    effects_are_log_ratios: bool = False,
) -> str:
    """
    Create a forest plot for meta-analysis results.

    Args:
        study_results: List of dicts with study-level results
        pooled_effect: Pooled effect estimate
        pooled_ci_lower: Lower bound of pooled CI
        pooled_ci_upper: Upper bound of pooled CI
        effect_measure: Label for effect measure (e.g., "SMD", "OR", "RR")
        title: Plot title
        output_path: Path to save plot (optional)
        show_weights: Whether to show study weights
        null_effect: Value for null effect line (0 for SMD/MD, 1 for OR/RR/HR)

    Returns:
        Path to saved plot
    """
    n_studies = len(study_results)

    # Create figure
    fig_height = max(6, 1 + n_studies * 0.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    # Y positions for studies (bottom to top)
    y_positions = list(range(n_studies + 1))  # +1 for pooled effect

    # Plot each study
    for i, study in enumerate(study_results):
        y = n_studies - i  # Plot from top to bottom

        effect = study.get('effect', 0)
        ci_lower = study.get('ci_lower', effect - 0.5)
        ci_upper = study.get('ci_upper', effect + 0.5)
        if effects_are_log_ratios:
            effect, ci_lower, ci_upper = np.exp([effect, ci_lower, ci_upper])
        weight = study.get('weight', 5)

        # Scale marker size by weight
        marker_size = max(50, min(300, weight * 10))

        # Plot confidence interval line
        ax.plot([ci_lower, ci_upper], [y, y], color='black', linewidth=1)

        # Plot effect estimate (square)
        ax.scatter([effect], [y], s=marker_size, marker='s', color='darkblue', zorder=5)

        # Add study label
        label = study.get('label', f'Study {i+1}')
        ax.text(-0.1, y, label, ha='right', va='center', fontsize=9,
                transform=ax.get_yaxis_transform())

        # Add effect estimate text
        effect_text = f"{effect:.2f} [{ci_lower:.2f}, {ci_upper:.2f}]"
        ax.text(1.02, y, effect_text, ha='left', va='center', fontsize=9,
                transform=ax.get_yaxis_transform())

        # Add weight text if requested
        if show_weights:
            ax.text(1.25, y, f"{weight:.1f}%", ha='left', va='center', fontsize=9,
                    transform=ax.get_yaxis_transform())

    # Plot pooled effect (diamond)
    y_pooled = 0
    diamond_height = 0.3
    if effects_are_log_ratios:
        pooled_ci_lower, pooled_effect, pooled_ci_upper = np.exp(
            [pooled_ci_lower, pooled_effect, pooled_ci_upper]
        )
    diamond_x = [pooled_ci_lower, pooled_effect, pooled_ci_upper, pooled_effect]
    diamond_y = [y_pooled, y_pooled + diamond_height, y_pooled, y_pooled - diamond_height]
    ax.fill(diamond_x, diamond_y, color='darkred', zorder=5)

    # Add pooled effect label
    ax.text(-0.1, y_pooled, 'Pooled', ha='right', va='center', fontsize=9, fontweight='bold',
            transform=ax.get_yaxis_transform())

    # Add pooled effect text
    pooled_text = f"{pooled_effect:.2f} [{pooled_ci_lower:.2f}, {pooled_ci_upper:.2f}]"
    ax.text(1.02, y_pooled, pooled_text, ha='left', va='center', fontsize=9, fontweight='bold',
            transform=ax.get_yaxis_transform())

    # Add null effect line
    ax.axvline(x=null_effect, color='gray', linestyle='--', linewidth=1, zorder=1)

    # Set axis limits and labels
    if effects_are_log_ratios:
        all_values = [np.exp(s.get('ci_lower', 0)) for s in study_results] + \
                     [np.exp(s.get('ci_upper', 0)) for s in study_results] + \
                     [pooled_ci_lower, pooled_ci_upper]
    else:
        all_values = [s.get('ci_lower', 0) for s in study_results] + \
                     [s.get('ci_upper', 0) for s in study_results] + \
                     [pooled_ci_lower, pooled_ci_upper]
    x_margin = (max(all_values) - min(all_values)) * 0.1
    ax.set_xlim(min(all_values) - x_margin, max(all_values) + x_margin)
    ax.set_ylim(-1, n_studies + 1)

    ax.set_xlabel(effect_measure)
    ax.set_yticks([])
    ax.set_title(title, fontsize=12, fontweight='bold')

    # Add column headers
    ax.text(-0.1, n_studies + 0.7, 'Study', ha='right', va='center', fontsize=10, fontweight='bold',
            transform=ax.get_yaxis_transform())
    ax.text(1.02, n_studies + 0.7, f'{effect_measure} [95% CI]', ha='left', va='center',
            fontsize=10, fontweight='bold', transform=ax.get_yaxis_transform())
    if show_weights:
        ax.text(1.25, n_studies + 0.7, 'Weight', ha='left', va='center',
                fontsize=10, fontweight='bold', transform=ax.get_yaxis_transform())

    # Add horizontal line separating pooled effect
    ax.axhline(y=0.5, color='gray', linestyle='-', linewidth=0.5, xmin=0, xmax=1)

    plt.tight_layout()

    # Save plot
    if output_path is None:
        output_path = "forest_plot.png"

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Forest plot saved to {output_path}")
    return output_path


def create_funnel_plot(
    effects: List[float],
    ses: List[float],
    pooled_effect: float,
    study_labels: Optional[List[str]] = None,
    effect_measure: str = "Effect",
    title: str = "Funnel Plot",
    output_path: Optional[str] = None,
) -> str:
    """
    Create a funnel plot for publication bias assessment.

    Args:
        effects: List of effect sizes
        ses: List of standard errors
        pooled_effect: Pooled effect estimate
        study_labels: Optional labels for hover/annotation
        effect_measure: Label for effect measure
        title: Plot title
        output_path: Path to save plot

    Returns:
        Path to saved plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    effects = np.array(effects)
    ses = np.array(ses)

    # Plot individual studies
    ax.scatter(effects, ses, s=50, color='darkblue', alpha=0.7, zorder=5)

    # Add study labels if provided
    if study_labels:
        for i, label in enumerate(study_labels):
            ax.annotate(label, (effects[i], ses[i]), fontsize=8, alpha=0.7,
                       xytext=(5, 5), textcoords='offset points')

    # Plot pooled effect line
    ax.axvline(x=pooled_effect, color='red', linestyle='-', linewidth=1, label='Pooled effect')

    # Add pseudo 95% CI funnel lines
    se_max = max(ses) * 1.1
    se_range = np.linspace(0, se_max, 100)

    # 95% CI bounds
    ci_lower = pooled_effect - 1.96 * se_range
    ci_upper = pooled_effect + 1.96 * se_range

    ax.plot(ci_lower, se_range, color='gray', linestyle='--', linewidth=1)
    ax.plot(ci_upper, se_range, color='gray', linestyle='--', linewidth=1)

    # Fill funnel area
    ax.fill_betweenx(se_range, ci_lower, ci_upper, alpha=0.1, color='gray')

    # Invert y-axis (smaller SE at top)
    ax.invert_yaxis()

    # Set labels
    ax.set_xlabel(effect_measure)
    ax.set_ylabel('Standard Error')
    ax.set_title(title, fontsize=12, fontweight='bold')

    # Add legend
    ax.legend(loc='upper right')

    plt.tight_layout()

    # Save plot
    if output_path is None:
        output_path = "funnel_plot.png"

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Funnel plot saved to {output_path}")
    return output_path


def create_prisma_diagram(
    prisma_data: Dict[str, Any],
    output_path: Optional[str] = None,
) -> str:
    """
    Create a PRISMA flow diagram.

    Args:
        prisma_data: Dict with PRISMA flow numbers
        output_path: Path to save diagram

    Returns:
        Path to saved diagram
    """
    fig, ax = plt.subplots(figsize=(12, 14))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Colors
    box_color = '#e3f2fd'
    border_color = '#1976d2'

    def draw_box(x, y, width, height, text, fontsize=9):
        """Draw a box with centered text."""
        rect = patches.FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.01",
            facecolor=box_color,
            edgecolor=border_color,
            linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x + width/2, y + height/2, text,
                ha='center', va='center', fontsize=fontsize,
                wrap=True)

    def draw_arrow(x1, y1, x2, y2):
        """Draw an arrow between points."""
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=border_color, lw=1.5))

    # Extract data
    identification = prisma_data.get('identification', {})
    total_identified = sum(identification.values()) if isinstance(identification, dict) else prisma_data.get('total_identified', 0)
    pubmed_n = identification.get('pubmed', 0) if isinstance(identification, dict) else total_identified
    cochrane_n = identification.get('cochrane', 0) if isinstance(identification, dict) else 0
    other_n = (
        sum(value for key, value in identification.items() if key not in {'pubmed', 'cochrane'})
        if isinstance(identification, dict) else 0
    )

    duplicates = prisma_data.get('duplicates_removed', 0)
    records_imported = prisma_data.get('records_imported', total_identified)
    screened = prisma_data.get('screened', 0)
    excluded_screening = prisma_data.get('excluded_screening', 0)
    full_text = prisma_data.get('full_text_assessed', 0)
    excluded_full_text = prisma_data.get('excluded_full_text', 0)
    included = prisma_data.get('included', 0)
    included_meta = prisma_data.get('included_in_meta_analysis', included)

    # Box dimensions
    box_w = 28
    box_h = 8
    small_box_w = 22
    small_box_h = 6

    # IDENTIFICATION
    ax.text(50, 96, 'IDENTIFICATION', ha='center', fontsize=12, fontweight='bold')

    # Database boxes
    draw_box(10, 85, box_w, box_h,
             f"Records from PubMed\n(n = {pubmed_n})")
    draw_box(62, 85, box_w, box_h,
             f"Records from Cochrane/other\n(n = {cochrane_n + other_n})")

    # Arrows down to duplicates
    draw_arrow(24, 85, 40, 78)
    draw_arrow(76, 85, 60, 78)

    # Duplicates removed
    draw_box(35, 70, 30, box_h,
             f"Imported records after duplicates removed\n(n = {records_imported - duplicates})")

    # SCREENING
    ax.text(50, 66, 'SCREENING', ha='center', fontsize=12, fontweight='bold')

    draw_arrow(50, 70, 50, 62)

    # Screened box
    draw_box(35, 54, 30, box_h,
             f"Records screened\n(n = {screened})")

    # Excluded at screening
    draw_box(70, 54, small_box_w, small_box_h,
             f"Excluded\n(n = {excluded_screening})")
    draw_arrow(65, 57, 70, 57)

    # ELIGIBILITY
    ax.text(50, 50, 'ELIGIBILITY', ha='center', fontsize=12, fontweight='bold')

    draw_arrow(50, 54, 50, 46)

    # Full text assessed
    draw_box(35, 38, 30, box_h,
             f"Full-text articles assessed\n(n = {full_text})")

    # Excluded at full text
    excluded_reasons = prisma_data.get('excluded_reasons', {})
    reasons_text = f"Excluded (n = {excluded_full_text})"
    if excluded_reasons:
        for reason, count in list(excluded_reasons.items())[:3]:
            reasons_text += f"\n- {reason}: {count}"

    draw_box(70, 35, small_box_w + 4, small_box_h + 4,
             reasons_text, fontsize=8)
    draw_arrow(65, 42, 70, 42)

    # INCLUDED
    ax.text(50, 32, 'INCLUDED', ha='center', fontsize=12, fontweight='bold')

    draw_arrow(50, 38, 50, 28)

    # Included studies
    draw_box(35, 18, 30, 10,
             f"Reports included in review (n = {included})\n"
             f"Studies included in meta-analysis (n = {included_meta})")

    # Title
    ax.text(50, 2, 'PRISMA Flow Diagram', ha='center', fontsize=14, fontweight='bold')

    plt.tight_layout()

    # Save
    if output_path is None:
        output_path = "prisma_diagram.png"

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"PRISMA diagram saved to {output_path}")
    return output_path


def create_risk_of_bias_plot(
    studies: List[Dict[str, Any]],
    output_path: Optional[str] = None,
) -> str:
    """
    Create a risk of bias summary plot (traffic light plot).

    Args:
        studies: List of study dicts with RoB data
        output_path: Path to save plot

    Returns:
        Path to saved plot
    """
    domains = [
        ('Randomization', 'rob_randomization'),
        ('Deviations', 'rob_deviations'),
        ('Missing Data', 'rob_missing_data'),
        ('Measurement', 'rob_measurement'),
        ('Selection', 'rob_selection'),
    ]

    n_studies = len(studies)
    n_domains = len(domains)

    # Color mapping
    colors = {
        'low': '#4caf50',
        'some_concerns': '#ffeb3b',
        'high': '#f44336',
        'unclear': '#9e9e9e',
    }

    fig, ax = plt.subplots(figsize=(10, max(4, n_studies * 0.4)))

    for i, study in enumerate(studies):
        for j, (domain_name, domain_key) in enumerate(domains):
            value = study.get(domain_key, 'unclear')
            color = colors.get(value, colors['unclear'])

            circle = plt.Circle((j + 0.5, n_studies - i - 0.5), 0.35,
                               color=color, ec='black', linewidth=0.5)
            ax.add_patch(circle)

    # Set axis
    ax.set_xlim(0, n_domains)
    ax.set_ylim(0, n_studies)
    ax.set_aspect('equal')

    # Labels
    ax.set_xticks([i + 0.5 for i in range(n_domains)])
    ax.set_xticklabels([d[0] for d in domains], rotation=45, ha='right')

    ax.set_yticks([i + 0.5 for i in range(n_studies)])
    study_labels = [f"{s.get('first_author', 'Unknown')} {s.get('year', '')}"
                   for s in studies]
    ax.set_yticklabels(reversed(study_labels))

    ax.set_title('Risk of Bias Summary', fontsize=12, fontweight='bold')

    # Legend
    legend_elements = [
        patches.Patch(facecolor=colors['low'], edgecolor='black', label='Low'),
        patches.Patch(facecolor=colors['some_concerns'], edgecolor='black', label='Some concerns'),
        patches.Patch(facecolor=colors['high'], edgecolor='black', label='High'),
        patches.Patch(facecolor=colors['unclear'], edgecolor='black', label='Unclear'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))

    plt.tight_layout()

    if output_path is None:
        output_path = "rob_summary.png"

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Risk of bias plot saved to {output_path}")
    return output_path
