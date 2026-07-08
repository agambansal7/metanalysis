"""
Interactive Visualization Module using Plotly.
Includes forest plots, funnel plots, L'Abbé plots, and cumulative meta-analysis plots.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


def create_interactive_forest_plot(
    studies: List[Dict[str, Any]],
    pooled_effect: float,
    pooled_ci_lower: float,
    pooled_ci_upper: float,
    subgroups: Optional[Dict[str, List[int]]] = None,
    effect_measure: str = "Risk Ratio",
    title: str = "Forest Plot",
    null_effect: float = 1.0,
    log_scale: bool = True,
) -> go.Figure:
    """
    Create an interactive forest plot with Plotly.

    Args:
        studies: List of study dicts with effect, ci_lower, ci_upper, weight, label
        pooled_effect: Pooled effect estimate
        pooled_ci_lower: Lower CI for pooled effect
        pooled_ci_upper: Upper CI for pooled effect
        subgroups: Dict mapping subgroup names to list of study indices
        effect_measure: Label for effect measure
        title: Plot title
        null_effect: Line of no effect (0 for MD, 1 for ratios)
        log_scale: Whether to use log scale for x-axis

    Returns:
        Plotly Figure object
    """
    n_studies = len(studies)

    # Handle subgroups
    if subgroups:
        # Reorganize studies by subgroup
        y_positions = []
        y_labels = []
        current_pos = 0

        for subgroup_name, indices in subgroups.items():
            # Add subgroup header
            y_positions.append(None)  # Placeholder
            y_labels.append(f"<b>{subgroup_name}</b>")
            current_pos += 1

            for idx in indices:
                y_positions.append(current_pos)
                y_labels.append(f"  {studies[idx]['label']}")
                current_pos += 1

            # Add subtotal
            y_positions.append(current_pos)
            y_labels.append(f"  <i>Subtotal</i>")
            current_pos += 1
            current_pos += 0.5  # Gap between subgroups

        y_positions.append(current_pos + 1)
        y_labels.append("<b>Overall</b>")
    else:
        y_positions = list(range(n_studies + 1))
        y_labels = [s['label'] for s in studies] + ["<b>Overall</b>"]

    fig = go.Figure()

    # Plot individual studies
    for i, study in enumerate(studies):
        effect = study['effect']
        ci_lower = study['ci_lower']
        ci_upper = study['ci_upper']
        weight = study.get('weight', 5)

        # Transform if log scale
        if log_scale and null_effect == 1:
            effect_display = np.exp(effect)
            ci_lower_display = np.exp(ci_lower)
            ci_upper_display = np.exp(ci_upper)
        else:
            effect_display = effect
            ci_lower_display = ci_lower
            ci_upper_display = ci_upper

        y_pos = n_studies - i

        # Confidence interval line
        fig.add_trace(go.Scatter(
            x=[ci_lower_display, ci_upper_display],
            y=[y_pos, y_pos],
            mode='lines',
            line=dict(color='black', width=1),
            showlegend=False,
            hoverinfo='skip'
        ))

        # Effect estimate point (size proportional to weight)
        marker_size = max(8, min(25, weight * 0.8))

        fig.add_trace(go.Scatter(
            x=[effect_display],
            y=[y_pos],
            mode='markers',
            marker=dict(
                size=marker_size,
                color='darkblue',
                symbol='square'
            ),
            showlegend=False,
            hovertemplate=(
                f"<b>{study['label']}</b><br>" +
                f"{effect_measure}: {effect_display:.2f}<br>" +
                f"95% CI: [{ci_lower_display:.2f}, {ci_upper_display:.2f}]<br>" +
                f"Weight: {weight:.1f}%<br>" +
                "<extra></extra>"
            )
        ))

    # Plot pooled effect (diamond)
    if log_scale and null_effect == 1:
        pooled_display = np.exp(pooled_effect)
        pooled_ci_lower_display = np.exp(pooled_ci_lower)
        pooled_ci_upper_display = np.exp(pooled_ci_upper)
    else:
        pooled_display = pooled_effect
        pooled_ci_lower_display = pooled_ci_lower
        pooled_ci_upper_display = pooled_ci_upper

    y_pooled = 0
    diamond_height = 0.3

    fig.add_trace(go.Scatter(
        x=[pooled_ci_lower_display, pooled_display, pooled_ci_upper_display, pooled_display, pooled_ci_lower_display],
        y=[y_pooled, y_pooled + diamond_height, y_pooled, y_pooled - diamond_height, y_pooled],
        fill='toself',
        fillcolor='darkred',
        line=dict(color='darkred'),
        showlegend=False,
        hovertemplate=(
            f"<b>Pooled Effect</b><br>" +
            f"{effect_measure}: {pooled_display:.2f}<br>" +
            f"95% CI: [{pooled_ci_lower_display:.2f}, {pooled_ci_upper_display:.2f}]<br>" +
            "<extra></extra>"
        )
    ))

    # Null effect line
    fig.add_vline(
        x=null_effect,
        line_dash="dash",
        line_color="gray",
        annotation_text="No effect",
        annotation_position="top"
    )

    # Layout
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis=dict(
            title=effect_measure,
            type='log' if log_scale else 'linear',
            showgrid=True,
            gridcolor='lightgray'
        ),
        yaxis=dict(
            tickmode='array',
            tickvals=list(range(n_studies + 1)),
            ticktext=[s['label'] for s in studies] + ['<b>Overall</b>'],
            showgrid=False
        ),
        height=max(400, 50 + n_studies * 35),
        plot_bgcolor='white',
        hovermode='closest'
    )

    return fig


def create_contour_enhanced_funnel_plot(
    effects: List[float],
    ses: List[float],
    pooled_effect: float,
    study_labels: Optional[List[str]] = None,
    effect_measure: str = "Effect Size",
    title: str = "Contour-Enhanced Funnel Plot",
    show_contours: bool = True,
) -> go.Figure:
    """
    Create contour-enhanced funnel plot for publication bias assessment.

    Args:
        effects: List of effect sizes
        ses: List of standard errors
        pooled_effect: Pooled effect estimate
        study_labels: Optional labels for studies
        effect_measure: Label for effect measure
        title: Plot title
        show_contours: Whether to show significance contours

    Returns:
        Plotly Figure object
    """
    effects = np.array(effects)
    ses = np.array(ses)

    fig = go.Figure()

    # Create contour regions for significance levels
    if show_contours:
        se_range = np.linspace(0.001, max(ses) * 1.2, 100)

        # 95% CI contours (p < 0.05)
        ci_95_lower = pooled_effect - 1.96 * se_range
        ci_95_upper = pooled_effect + 1.96 * se_range

        # 99% CI contours (p < 0.01)
        ci_99_lower = pooled_effect - 2.576 * se_range
        ci_99_upper = pooled_effect + 2.576 * se_range

        # 99.9% CI contours (p < 0.001)
        ci_999_lower = pooled_effect - 3.291 * se_range
        ci_999_upper = pooled_effect + 3.291 * se_range

        # Fill regions with different colors
        # p > 0.10 (white)
        ci_90_lower = pooled_effect - 1.645 * se_range
        ci_90_upper = pooled_effect + 1.645 * se_range

        # Add shaded regions
        fig.add_trace(go.Scatter(
            x=np.concatenate([ci_90_lower, ci_90_upper[::-1]]),
            y=np.concatenate([se_range, se_range[::-1]]),
            fill='toself',
            fillcolor='rgba(255, 255, 255, 0.8)',
            line=dict(width=0),
            name='p > 0.10',
            showlegend=True
        ))

        fig.add_trace(go.Scatter(
            x=np.concatenate([ci_95_lower, ci_90_lower[::-1]]),
            y=np.concatenate([se_range, se_range[::-1]]),
            fill='toself',
            fillcolor='rgba(200, 200, 200, 0.5)',
            line=dict(width=0),
            name='0.05 < p < 0.10',
            showlegend=True
        ))

        fig.add_trace(go.Scatter(
            x=np.concatenate([ci_90_upper, ci_95_upper[::-1]]),
            y=np.concatenate([se_range, se_range[::-1]]),
            fill='toself',
            fillcolor='rgba(200, 200, 200, 0.5)',
            line=dict(width=0),
            showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=np.concatenate([ci_99_lower, ci_95_lower[::-1]]),
            y=np.concatenate([se_range, se_range[::-1]]),
            fill='toself',
            fillcolor='rgba(150, 150, 150, 0.5)',
            line=dict(width=0),
            name='0.01 < p < 0.05',
            showlegend=True
        ))

        fig.add_trace(go.Scatter(
            x=np.concatenate([ci_95_upper, ci_99_upper[::-1]]),
            y=np.concatenate([se_range, se_range[::-1]]),
            fill='toself',
            fillcolor='rgba(150, 150, 150, 0.5)',
            line=dict(width=0),
            showlegend=False
        ))

    # Plot individual studies
    hover_texts = study_labels if study_labels else [f"Study {i+1}" for i in range(len(effects))]

    fig.add_trace(go.Scatter(
        x=effects,
        y=ses,
        mode='markers',
        marker=dict(size=10, color='darkblue', symbol='circle'),
        text=hover_texts,
        hovertemplate=(
            "<b>%{text}</b><br>" +
            f"{effect_measure}: %{{x:.3f}}<br>" +
            "SE: %{y:.3f}<br>" +
            "<extra></extra>"
        ),
        name='Studies',
        showlegend=True
    ))

    # Pooled effect line
    fig.add_vline(
        x=pooled_effect,
        line_dash="solid",
        line_color="red",
        line_width=2,
        annotation_text="Pooled",
        annotation_position="top"
    )

    # Layout
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(title=effect_measure, showgrid=True, gridcolor='lightgray'),
        yaxis=dict(
            title="Standard Error",
            autorange="reversed",  # Larger SE at bottom
            showgrid=True,
            gridcolor='lightgray'
        ),
        height=600,
        plot_bgcolor='white',
        legend=dict(x=0.02, y=0.98)
    )

    return fig


def create_cumulative_forest_plot(
    studies: List[Dict[str, Any]],
    effect_measure: str = "Effect Size",
    title: str = "Cumulative Meta-Analysis",
    order_by: str = "year",
    log_scale: bool = False,
    null_effect: float = 0,
) -> go.Figure:
    """
    Create cumulative meta-analysis plot showing how pooled effect changes with each study.

    Args:
        studies: List of study dicts with effect, se, year, label
        effect_measure: Label for effect measure
        title: Plot title
        order_by: How to order studies ("year", "precision", "effect")
        log_scale: Use log scale for x-axis
        null_effect: Line of no effect

    Returns:
        Plotly Figure object
    """
    from app.utils.statistics import calculate_pooled_effect

    # Sort studies
    if order_by == "year":
        sorted_studies = sorted(studies, key=lambda x: x.get('year', 0))
    elif order_by == "precision":
        sorted_studies = sorted(studies, key=lambda x: x.get('se', 1))  # Most precise first
    elif order_by == "effect":
        sorted_studies = sorted(studies, key=lambda x: x.get('effect', 0))
    else:
        sorted_studies = studies

    # Calculate cumulative effects
    cumulative_results = []
    effects_so_far = []
    ses_so_far = []

    for i, study in enumerate(sorted_studies):
        effects_so_far.append(study['effect'])
        ses_so_far.append(study['se'])

        if len(effects_so_far) >= 2:
            result = calculate_pooled_effect(
                np.array(effects_so_far),
                np.array(ses_so_far),
                model="random"
            )
            cumulative_results.append({
                "label": study['label'],
                "n_studies": i + 1,
                "pooled": result['effect'],
                "ci_lower": result['ci_lower'],
                "ci_upper": result['ci_upper']
            })
        else:
            cumulative_results.append({
                "label": study['label'],
                "n_studies": 1,
                "pooled": study['effect'],
                "ci_lower": study['effect'] - 1.96 * study['se'],
                "ci_upper": study['effect'] + 1.96 * study['se']
            })

    fig = go.Figure()

    # Plot cumulative estimates
    y_positions = list(range(len(cumulative_results), 0, -1))

    for i, (result, y_pos) in enumerate(zip(cumulative_results, y_positions)):
        # CI line
        fig.add_trace(go.Scatter(
            x=[result['ci_lower'], result['ci_upper']],
            y=[y_pos, y_pos],
            mode='lines',
            line=dict(color='steelblue', width=2),
            showlegend=False,
            hoverinfo='skip'
        ))

        # Point estimate
        fig.add_trace(go.Scatter(
            x=[result['pooled']],
            y=[y_pos],
            mode='markers',
            marker=dict(size=10, color='steelblue', symbol='circle'),
            showlegend=False,
            hovertemplate=(
                f"<b>After: {result['label']}</b><br>" +
                f"Studies: {result['n_studies']}<br>" +
                f"Pooled: {result['pooled']:.3f}<br>" +
                f"95% CI: [{result['ci_lower']:.3f}, {result['ci_upper']:.3f}]<br>" +
                "<extra></extra>"
            )
        ))

    # Null effect line
    fig.add_vline(x=null_effect, line_dash="dash", line_color="gray")

    # Final estimate highlighted
    final = cumulative_results[-1]
    fig.add_vrect(
        x0=final['ci_lower'],
        x1=final['ci_upper'],
        fillcolor="rgba(0, 100, 80, 0.1)",
        line_width=0,
    )

    # Layout
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(
            title=effect_measure,
            type='log' if log_scale else 'linear',
            showgrid=True
        ),
        yaxis=dict(
            tickmode='array',
            tickvals=y_positions,
            ticktext=[r['label'] for r in cumulative_results],
            title=f"Cumulative (ordered by {order_by})"
        ),
        height=max(400, 40 * len(cumulative_results)),
        plot_bgcolor='white'
    )

    return fig


def create_labbe_plot(
    studies: List[Dict[str, Any]],
    title: str = "L'Abbé Plot",
) -> go.Figure:
    """
    Create L'Abbé plot for binary outcomes.
    Shows treatment event rate vs control event rate for each study.

    Args:
        studies: List of study dicts with:
            - intervention_events, intervention_total
            - control_events, control_total
            - label, weight (optional)

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    intervention_rates = []
    control_rates = []
    labels = []
    weights = []

    for study in studies:
        int_rate = study['intervention_events'] / study['intervention_total']
        ctrl_rate = study['control_events'] / study['control_total']

        intervention_rates.append(int_rate)
        control_rates.append(ctrl_rate)
        labels.append(study.get('label', 'Study'))
        weights.append(study.get('weight', 10))

    # Plot studies
    fig.add_trace(go.Scatter(
        x=control_rates,
        y=intervention_rates,
        mode='markers',
        marker=dict(
            size=[max(8, min(30, w * 0.5)) for w in weights],
            color='darkblue',
            opacity=0.7
        ),
        text=labels,
        hovertemplate=(
            "<b>%{text}</b><br>" +
            "Control rate: %{x:.1%}<br>" +
            "Intervention rate: %{y:.1%}<br>" +
            f"RR: %{{customdata:.2f}}<br>" +
            "<extra></extra>"
        ),
        customdata=[i/c if c > 0 else 0 for i, c in zip(intervention_rates, control_rates)],
        name='Studies'
    ))

    # Line of equality (RR = 1)
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        line=dict(color='gray', dash='dash'),
        name='RR = 1 (No effect)'
    ))

    # Lines of constant RR
    for rr in [0.5, 0.75, 1.5, 2.0]:
        x_vals = np.linspace(0, min(1, 1/rr) if rr > 1 else 1, 50)
        y_vals = x_vals * rr
        y_vals = np.minimum(y_vals, 1)  # Cap at 100%

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode='lines',
            line=dict(color='lightgray', width=1),
            name=f'RR = {rr}',
            showlegend=False
        ))

    # Layout
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(
            title="Control Event Rate",
            range=[0, 1],
            tickformat='.0%',
            showgrid=True
        ),
        yaxis=dict(
            title="Intervention Event Rate",
            range=[0, 1],
            tickformat='.0%',
            showgrid=True
        ),
        height=600,
        width=700,
        plot_bgcolor='white',
        legend=dict(x=0.02, y=0.98)
    )

    # Add annotation
    fig.add_annotation(
        text="Below line = intervention better",
        x=0.8, y=0.3,
        showarrow=False,
        font=dict(size=10, color='green')
    )
    fig.add_annotation(
        text="Above line = control better",
        x=0.3, y=0.8,
        showarrow=False,
        font=dict(size=10, color='red')
    )

    return fig


def create_subgroup_forest_plot(
    subgroup_data: Dict[str, List[Dict[str, Any]]],
    overall_pooled: Dict[str, float],
    effect_measure: str = "Risk Ratio",
    title: str = "Subgroup Analysis",
    null_effect: float = 1.0,
    log_scale: bool = True,
    test_for_interaction: bool = True,
) -> go.Figure:
    """
    Create forest plot with subgroup analysis.

    Args:
        subgroup_data: Dict mapping subgroup names to list of study results
        overall_pooled: Dict with overall pooled effect, ci_lower, ci_upper
        effect_measure: Label for effect measure
        title: Plot title
        null_effect: Line of no effect
        log_scale: Use log scale
        test_for_interaction: Whether to show test for subgroup differences

    Returns:
        Plotly Figure object
    """
    from app.utils.statistics import calculate_pooled_effect

    fig = go.Figure()

    y_position = 0
    y_labels = []
    subgroup_results = []

    for subgroup_name, studies in subgroup_data.items():
        # Subgroup header
        y_position += 1
        y_labels.append((y_position, f"<b>{subgroup_name}</b>", None))

        # Individual studies
        for study in studies:
            y_position += 1

            effect = study['effect']
            ci_lower = study.get('ci_lower', effect - 1.96 * study.get('se', 0.1))
            ci_upper = study.get('ci_upper', effect + 1.96 * study.get('se', 0.1))

            if log_scale:
                effect_d = np.exp(effect)
                ci_lower_d = np.exp(ci_lower)
                ci_upper_d = np.exp(ci_upper)
            else:
                effect_d, ci_lower_d, ci_upper_d = effect, ci_lower, ci_upper

            # CI line
            fig.add_trace(go.Scatter(
                x=[ci_lower_d, ci_upper_d],
                y=[y_position, y_position],
                mode='lines',
                line=dict(color='black', width=1),
                showlegend=False,
                hoverinfo='skip'
            ))

            # Point
            fig.add_trace(go.Scatter(
                x=[effect_d],
                y=[y_position],
                mode='markers',
                marker=dict(size=10, color='darkblue', symbol='square'),
                showlegend=False,
                hovertemplate=f"<b>{study['label']}</b><br>{effect_measure}: {effect_d:.2f}<extra></extra>"
            ))

            y_labels.append((y_position, f"  {study['label']}", effect_d))

        # Subgroup subtotal
        if len(studies) >= 2:
            effects = np.array([s['effect'] for s in studies])
            ses = np.array([s.get('se', 0.1) for s in studies])
            sub_pooled = calculate_pooled_effect(effects, ses, model="random")

            y_position += 1

            if log_scale:
                sub_effect = np.exp(sub_pooled['effect'])
                sub_ci_lower = np.exp(sub_pooled['ci_lower'])
                sub_ci_upper = np.exp(sub_pooled['ci_upper'])
            else:
                sub_effect = sub_pooled['effect']
                sub_ci_lower = sub_pooled['ci_lower']
                sub_ci_upper = sub_pooled['ci_upper']

            # Diamond for subtotal
            diamond_h = 0.25
            fig.add_trace(go.Scatter(
                x=[sub_ci_lower, sub_effect, sub_ci_upper, sub_effect, sub_ci_lower],
                y=[y_position, y_position + diamond_h, y_position, y_position - diamond_h, y_position],
                fill='toself',
                fillcolor='steelblue',
                line=dict(color='steelblue'),
                showlegend=False,
                hovertemplate=f"<b>Subtotal: {subgroup_name}</b><br>{effect_measure}: {sub_effect:.2f}<extra></extra>"
            ))

            y_labels.append((y_position, f"  <i>Subtotal ({len(studies)} studies)</i>", sub_effect))
            subgroup_results.append({
                'name': subgroup_name,
                'effect': sub_pooled['effect'],
                'se': sub_pooled['se'],
                'n': len(studies)
            })

        y_position += 0.5  # Gap between subgroups

    # Overall pooled
    y_position += 1

    if log_scale:
        overall_effect = np.exp(overall_pooled['effect'])
        overall_ci_lower = np.exp(overall_pooled['ci_lower'])
        overall_ci_upper = np.exp(overall_pooled['ci_upper'])
    else:
        overall_effect = overall_pooled['effect']
        overall_ci_lower = overall_pooled['ci_lower']
        overall_ci_upper = overall_pooled['ci_upper']

    diamond_h = 0.3
    fig.add_trace(go.Scatter(
        x=[overall_ci_lower, overall_effect, overall_ci_upper, overall_effect, overall_ci_lower],
        y=[y_position, y_position + diamond_h, y_position, y_position - diamond_h, y_position],
        fill='toself',
        fillcolor='darkred',
        line=dict(color='darkred'),
        showlegend=False,
        hovertemplate=f"<b>Overall</b><br>{effect_measure}: {overall_effect:.2f}<extra></extra>"
    ))

    y_labels.append((y_position, "<b>Overall</b>", overall_effect))

    # Null effect line
    fig.add_vline(x=null_effect, line_dash="dash", line_color="gray")

    # Layout
    fig.update_layout(
        title=dict(text=title, x=0.5),
        xaxis=dict(
            title=effect_measure,
            type='log' if log_scale else 'linear',
            showgrid=True
        ),
        yaxis=dict(
            tickmode='array',
            tickvals=[y[0] for y in y_labels],
            ticktext=[y[1] for y in y_labels],
            showgrid=False
        ),
        height=max(500, 40 * len(y_labels)),
        plot_bgcolor='white'
    )

    return fig


def save_interactive_plot(fig: go.Figure, filepath: str, format: str = "html"):
    """
    Save interactive plot to file.

    Args:
        fig: Plotly figure
        filepath: Output path
        format: Output format ("html", "png", "pdf", "svg")
    """
    if format == "html":
        fig.write_html(filepath, include_plotlyjs='cdn')
    else:
        fig.write_image(filepath, format=format, scale=2)

    logger.info(f"Saved interactive plot to {filepath}")
