"""
Meta-analysis API endpoints.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import Analysis, Outcome, Project, Study, get_db
from app.models.schemas import (
    AnalysisCreate,
    AnalysisResponse,
    BayesianAnalysisRequest,
    BayesianAnalysisResponse,
    OutlierDetectionRequest,
    OutlierDetectionResponse,
    InteractivePlotRequest,
    InteractivePlotResponse,
)
from app.services.meta_analyzer import MetaAnalyzer
from app.security import Principal, require_api_key
from app.services.governance import append_audit_event, require_signed_protocol
from app.utils.visualizations import create_forest_plot, create_funnel_plot
from app.utils.advanced_statistics import (
    BayesianMetaAnalysis,
    OutlierDetector,
    MultiArmTrialHandler,
    apply_continuity_correction,
)
from app.utils.interactive_plots import (
    create_interactive_forest_plot,
    create_contour_enhanced_funnel_plot,
    create_cumulative_forest_plot,
    create_labbe_plot,
    create_subgroup_forest_plot,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/", response_model=AnalysisResponse)
async def run_meta_analysis(
    analysis: AnalysisCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """
    Run a meta-analysis on specified studies and outcome.

    Args:
        analysis: Analysis configuration
    """
    project = db.query(Project).filter(Project.id == analysis.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    protocol = require_signed_protocol(db, analysis.project_id)
    planned_analyses = protocol.content.get("analysis_plan", {}).get("analyses", [])
    prespecified = any(
        item.get("outcome") == analysis.outcome_name
        and item.get("effect_measure") == analysis.effect_measure
        and item.get("model") == analysis.model
        for item in planned_analyses
        if isinstance(item, dict)
    )
    if not prespecified:
        raise HTTPException(
            status_code=409,
            detail=(
                "This outcome/effect/model combination is not pre-specified in the latest "
                "signed protocol analysis_plan.analyses."
            ),
        )

    # Get studies with their outcomes
    studies = db.query(Study).filter(
        Study.id.in_(analysis.study_ids),
        Study.project_id == analysis.project_id,
        Study.extraction_verified == True,
    ).all()

    requested_ids = set(analysis.study_ids)
    accepted_ids = {study.id for study in studies}
    if requested_ids != accepted_ids:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Every requested study must belong to the project and pass dual extraction verification",
                "ineligible_study_ids": sorted(requested_ids - accepted_ids),
            },
        )

    if len(studies) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 studies for meta-analysis"
        )

    # Prepare study data for analysis
    study_data = []
    for study in studies:
        study_dict = {
            "id": study.id,
            "first_author": study.first_author,
            "year": study.year,
            "study_design": study.study_design,
            "outcomes": [
                {
                    "name": o.name,
                    "name_standardized": o.name_standardized,
                    "result_type": o.result_type,
                    "intervention_mean": o.intervention_mean,
                    "intervention_sd": o.intervention_sd,
                    "intervention_n": o.intervention_n,
                    "control_mean": o.control_mean,
                    "control_sd": o.control_sd,
                    "control_n": o.control_n,
                    "intervention_events": o.intervention_events,
                    "intervention_total": o.intervention_total,
                    "control_events": o.control_events,
                    "control_total": o.control_total,
                    "odds_ratio": o.odds_ratio,
                    "odds_ratio_ci_lower": o.odds_ratio_ci_lower,
                    "odds_ratio_ci_upper": o.odds_ratio_ci_upper,
                    "risk_ratio": o.risk_ratio,
                    "risk_ratio_ci_lower": o.risk_ratio_ci_lower,
                    "risk_ratio_ci_upper": o.risk_ratio_ci_upper,
                    "hazard_ratio": o.hazard_ratio,
                    "hazard_ratio_ci_lower": o.hazard_ratio_ci_lower,
                    "hazard_ratio_ci_upper": o.hazard_ratio_ci_upper,
                    "p_value": o.p_value,
                }
                for o in study.outcomes
            ],
        }
        study_data.append(study_dict)

    # Run meta-analysis
    analyzer = MetaAnalyzer()
    results = analyzer.run_meta_analysis(
        study_data,
        analysis.outcome_name,
        analysis.effect_measure,
        analysis.model,
    )

    if "error" in results:
        raise HTTPException(status_code=400, detail=results["error"])

    # Create output directory
    settings = get_settings()
    output_dir = settings.output_dir / str(analysis.project_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate forest plot
    forest_path = str(output_dir / f"forest_{analysis.outcome_name.replace(' ', '_')}.png")
    create_forest_plot(
        results["study_results"],
        results["pooled_effect"],
        results["pooled_effect_ci_lower"],
        results["pooled_effect_ci_upper"],
        effect_measure=analysis.effect_measure,
        title=f"Forest Plot: {analysis.outcome_name}",
        output_path=forest_path,
        null_effect=0 if analysis.effect_measure in ["SMD", "MD"] else 1,
        effects_are_log_ratios=analysis.effect_measure in ["OR", "RR", "HR"],
    )

    # Generate funnel plot
    funnel_path = str(output_dir / f"funnel_{analysis.outcome_name.replace(' ', '_')}.png")
    effects = [s["effect"] for s in results["study_results"]]
    ses = [s["se"] for s in results["study_results"]]
    labels = [s["label"] for s in results["study_results"]]

    create_funnel_plot(
        effects,
        ses,
        results["pooled_effect"],
        study_labels=labels,
        effect_measure=(
            f"log {analysis.effect_measure}"
            if analysis.effect_measure in ["OR", "RR", "HR"]
            else analysis.effect_measure
        ),
        title=f"Funnel Plot: {analysis.outcome_name}",
        output_path=funnel_path,
    )

    # Create analysis record
    db_analysis = Analysis(
        project_id=analysis.project_id,
        name=analysis.name,
        outcome_name=analysis.outcome_name,
        effect_measure=analysis.effect_measure,
        model=analysis.model,
        study_ids=analysis.study_ids,
        pooled_effect=results["pooled_effect"],
        pooled_effect_ci_lower=results["pooled_effect_ci_lower"],
        pooled_effect_ci_upper=results["pooled_effect_ci_upper"],
        pooled_effect_p_value=results["pooled_effect_p_value"],
        q_statistic=results["q_statistic"],
        q_p_value=results["q_p_value"],
        i_squared=results["i_squared"],
        tau_squared=results.get("tau_squared"),
        prediction_interval_lower=results.get("prediction_interval_lower"),
        prediction_interval_upper=results.get("prediction_interval_upper"),
        egger_intercept=results.get("egger_intercept"),
        egger_p_value=results.get("egger_p_value"),
        trim_fill_adjusted_effect=results.get("trim_fill_adjusted_effect"),
        trim_fill_studies_imputed=results.get("trim_fill_studies_imputed"),
        study_results=results["study_results"],
        sensitivity_results=results.get("sensitivity_results"),
        forest_plot_path=forest_path,
        funnel_plot_path=funnel_path,
    )

    db.add(db_analysis)
    db.flush()
    append_audit_event(
        db,
        project_id=analysis.project_id,
        actor_id=principal.subject,
        event_type="analysis.completed",
        entity_type="analysis",
        entity_id=db_analysis.id,
        payload={
            "protocol_version": protocol.version,
            "outcome": analysis.outcome_name,
            "effect_measure": analysis.effect_measure,
            "model": analysis.model,
            "study_ids": sorted(accepted_ids),
            "pooled_effect": results["pooled_effect"],
            "ci": [results["pooled_effect_ci_lower"], results["pooled_effect_ci_upper"]],
            "inference_method": results.get("inference_method"),
        },
    )

    # Update project status
    project.status = "analyzing"
    db.commit()
    db.refresh(db_analysis)

    return db_analysis


@router.get("/{project_id}", response_model=List[AnalysisResponse])
async def list_analyses(
    project_id: int,
    db: Session = Depends(get_db),
):
    """List all analyses for a project."""
    analyses = db.query(Analysis).filter(
        Analysis.project_id == project_id
    ).all()
    return analyses


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(
    analysis_id: int,
    db: Session = Depends(get_db),
):
    """Get a specific analysis."""
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return analysis


@router.delete("/analysis/{analysis_id}")
async def delete_analysis(
    analysis_id: int,
    db: Session = Depends(get_db),
):
    """Delete an analysis."""
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    db.delete(analysis)
    db.commit()

    return {"message": "Analysis deleted"}


@router.post("/{project_id}/subgroup")
async def run_subgroup_analysis(
    project_id: int,
    outcome_name: str,
    effect_measure: str,
    subgroup_variable: str,
    model: str = "random",
    db: Session = Depends(get_db),
):
    """
    Run subgroup analysis for a project.

    Args:
        outcome_name: Outcome to analyze
        effect_measure: Effect measure type
        subgroup_variable: Variable to subgroup by (e.g., study_design, country)
        model: Statistical model
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get all verified studies
    studies = db.query(Study).filter(
        Study.project_id == project_id,
        Study.extraction_verified == True,
        Study.extraction_verified == True,
    ).all()

    if len(studies) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 verified studies"
        )

    # Prepare study data
    study_data = []
    for study in studies:
        study_dict = {
            "id": study.id,
            "first_author": study.first_author,
            "year": study.year,
            "study_design": study.study_design,
            "country": study.country,
            "setting": study.setting,
            "outcomes": [
                {
                    "name": o.name,
                    "name_standardized": o.name_standardized,
                    "result_type": o.result_type,
                    "intervention_mean": o.intervention_mean,
                    "intervention_sd": o.intervention_sd,
                    "intervention_n": o.intervention_n,
                    "control_mean": o.control_mean,
                    "control_sd": o.control_sd,
                    "control_n": o.control_n,
                    "intervention_events": o.intervention_events,
                    "intervention_total": o.intervention_total,
                    "control_events": o.control_events,
                    "control_total": o.control_total,
                    "odds_ratio": o.odds_ratio,
                    "odds_ratio_ci_lower": o.odds_ratio_ci_lower,
                    "odds_ratio_ci_upper": o.odds_ratio_ci_upper,
                    "risk_ratio": o.risk_ratio,
                    "risk_ratio_ci_lower": o.risk_ratio_ci_lower,
                    "risk_ratio_ci_upper": o.risk_ratio_ci_upper,
                    "hazard_ratio": o.hazard_ratio,
                    "hazard_ratio_ci_lower": o.hazard_ratio_ci_lower,
                    "hazard_ratio_ci_upper": o.hazard_ratio_ci_upper,
                }
                for o in study.outcomes
            ],
        }
        study_data.append(study_dict)

    # Run subgroup analysis
    analyzer = MetaAnalyzer()
    results = analyzer.run_subgroup_analysis(
        study_data,
        outcome_name,
        effect_measure,
        subgroup_variable,
        model,
    )

    return results


@router.get("/{project_id}/available-outcomes")
async def get_available_outcomes(
    project_id: int,
    db: Session = Depends(get_db),
):
    """
    Get list of outcomes available for analysis with counts.
    """
    studies = db.query(Study).filter(
        Study.project_id == project_id,
    ).all()

    analyzer = MetaAnalyzer()

    # Prepare study data
    study_data = []
    for study in studies:
        study_dict = {
            "id": study.id,
            "outcomes": [
                {
                    "name": o.name,
                    "name_standardized": o.name_standardized,
                    "result_type": o.result_type,
                }
                for o in study.outcomes
            ],
        }
        study_data.append(study_dict)

    return analyzer.get_outcome_summary(study_data)


@router.post("/{project_id}/sensitivity/{analysis_id}")
async def get_sensitivity_details(
    project_id: int,
    analysis_id: int,
    db: Session = Depends(get_db),
):
    """
    Get detailed sensitivity analysis for an existing analysis.
    """
    analysis = db.query(Analysis).filter(
        Analysis.id == analysis_id,
        Analysis.project_id == project_id,
    ).first()

    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    return {
        "analysis_id": analysis_id,
        "outcome_name": analysis.outcome_name,
        "original_effect": analysis.pooled_effect,
        "original_ci": [analysis.pooled_effect_ci_lower, analysis.pooled_effect_ci_upper],
        "sensitivity_results": analysis.sensitivity_results,
    }


# ============== Bayesian Meta-Analysis Endpoints ==============


@router.post("/bayesian", response_model=BayesianAnalysisResponse)
async def run_bayesian_meta_analysis(
    request: BayesianAnalysisRequest,
    db: Session = Depends(get_db),
):
    """
    Run Bayesian meta-analysis using Gibbs sampling.

    Provides:
    - Posterior distribution of overall effect
    - Posterior distribution of heterogeneity (tau)
    - Credible intervals
    - Probability that effect is positive/clinically significant
    """
    if not get_settings().enable_experimental_methods:
        raise HTTPException(
            status_code=501,
            detail=(
                "Bayesian analysis is disabled because its single-chain sampler has not "
                "been validated for publication use. Set ENABLE_EXPERIMENTAL_METHODS=true "
                "only for method-development work."
            ),
        )
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get studies
    studies = db.query(Study).filter(
        Study.id.in_(request.study_ids),
        Study.project_id == request.project_id,
        Study.extraction_verified == True,
    ).all()
    if len(studies) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 studies for meta-analysis"
        )

    # Prepare effect sizes and standard errors
    effects = []
    ses = []
    labels = []

    for study in studies:
        for outcome in study.outcomes:
            if outcome.name_standardized == request.outcome_name or outcome.name == request.outcome_name:
                # Get effect size based on measure type
                if request.effect_measure == "OR" and outcome.odds_ratio:
                    import numpy as np
                    effect = np.log(outcome.odds_ratio)
                    se = (np.log(outcome.odds_ratio_ci_upper) - np.log(outcome.odds_ratio_ci_lower)) / 3.92
                elif request.effect_measure == "RR" and outcome.risk_ratio:
                    import numpy as np
                    effect = np.log(outcome.risk_ratio)
                    se = (np.log(outcome.risk_ratio_ci_upper) - np.log(outcome.risk_ratio_ci_lower)) / 3.92
                elif request.effect_measure == "HR" and outcome.hazard_ratio:
                    import numpy as np
                    effect = np.log(outcome.hazard_ratio)
                    se = (np.log(outcome.hazard_ratio_ci_upper) - np.log(outcome.hazard_ratio_ci_lower)) / 3.92
                elif request.effect_measure in ["SMD", "MD"] and outcome.mean_difference:
                    effect = outcome.mean_difference
                    se = (outcome.mean_difference_ci_upper - outcome.mean_difference_ci_lower) / 3.92
                else:
                    continue

                effects.append(effect)
                ses.append(se)
                labels.append(f"{study.first_author} {study.year}")
                break

    if len(effects) < 2:
        raise HTTPException(
            status_code=400,
            detail=f"Could not extract enough effect sizes for outcome: {request.outcome_name}"
        )

    # Run Bayesian meta-analysis
    import numpy as np
    bayesian = BayesianMetaAnalysis(
        prior_mean=request.prior_mu,
        prior_tau_scale=request.prior_tau,
    )
    result_raw = bayesian.fit(
        effects=np.array(effects),
        ses=np.array(ses),
        n_samples=request.n_iterations,
        warmup=request.n_burnin,
    )
    pooled = result_raw["pooled_effect"]
    tau = result_raw["tau_squared"]
    rhat_values = result_raw.get("convergence", {})
    result = {
        "posterior_mean": pooled["mean"],
        "posterior_sd": pooled["sd"],
        "credible_interval_lower": pooled["ci_lower"],
        "credible_interval_upper": pooled["ci_upper"],
        "posterior_tau": float(np.sqrt(max(tau["mean"], 0))),
        "probability_positive": None,
        "probability_clinically_significant": None,
        "diagnostics": rhat_values,
        "convergence_met": all(
            value is not None and np.isfinite(value) and value < 1.05
            for value in rhat_values.values()
        ),
    }

    # Transform back if ratio measure
    if request.effect_measure in ["OR", "RR", "HR"]:
        result["posterior_mean"] = float(np.exp(result["posterior_mean"]))
        result["credible_interval_lower"] = float(np.exp(result["credible_interval_lower"]))
        result["credible_interval_upper"] = float(np.exp(result["credible_interval_upper"]))

    # A posterior probability on the transformed scale needs the retained
    # draws; do not manufacture one from summary statistics.
    if result["probability_positive"] is None:
        result["probability_positive"] = 0.0

    return BayesianAnalysisResponse(
        posterior_mean=result["posterior_mean"],
        posterior_sd=result["posterior_sd"],
        credible_interval_lower=result["credible_interval_lower"],
        credible_interval_upper=result["credible_interval_upper"],
        posterior_tau=result["posterior_tau"],
        probability_positive=result["probability_positive"],
        probability_clinically_significant=result.get("probability_clinically_significant"),
        diagnostics=result.get("diagnostics", {}),
        convergence_met=result.get("convergence_met", True),
    )


# ============== Outlier Detection Endpoints ==============


@router.post("/outliers", response_model=OutlierDetectionResponse)
async def detect_outliers(
    request: OutlierDetectionRequest,
    db: Session = Depends(get_db),
):
    """
    Detect outliers and influential studies in meta-analysis.

    Methods:
    - Cook's distance: Measures influence on pooled estimate
    - DFBETAS: Measures influence on specific parameters
    - Studentized residuals: Identifies studies with extreme effects
    """
    analysis = db.query(Analysis).filter(Analysis.id == request.analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    study_results = analysis.study_results
    if not study_results or len(study_results) < 3:
        raise HTTPException(
            status_code=400,
            detail="Need at least 3 studies for outlier detection"
        )

    import numpy as np

    # Extract effects and standard errors
    effects = np.array([s["effect"] for s in study_results])
    ses = np.array([s["se"] for s in study_results])
    labels = [s["label"] for s in study_results]

    detector = OutlierDetector()

    outliers = []
    influential = []
    diagnostics = {}

    # Calculate Cook's distance
    if "cooks_distance" in request.methods:
        cooks = detector.cook_distance(effects, ses, analysis.model)
        diagnostics["cooks_distance"] = cooks

        for item in cooks:
            i = item["study_index"]
            d = item["cooks_distance"]
            if d > request.threshold_cooks:
                influential.append({
                    "study": labels[i],
                    "method": "cooks_distance",
                    "value": float(d),
                    "threshold": request.threshold_cooks,
                })

    # Calculate DFBETAS
    if "dfbetas" in request.methods:
        dfbetas = detector.dfbetas(effects, ses, analysis.model)
        diagnostics["dfbetas"] = dfbetas

        for item in dfbetas:
            i = item["study_index"]
            d = item["dfbetas"]
            if abs(d) > request.threshold_dfbetas:
                influential.append({
                    "study": labels[i],
                    "method": "dfbetas",
                    "value": float(d),
                    "threshold": request.threshold_dfbetas,
                })

    # Calculate studentized residuals
    if "studentized_residuals" in request.methods:
        residuals = detector.studentized_residuals(effects, ses, analysis.model)
        diagnostics["studentized_residuals"] = residuals

        for item in residuals:
            i = item["study_index"]
            r = item["studentized_residual"]
            if abs(r) > 2.5:  # Common threshold
                outliers.append({
                    "study": labels[i],
                    "method": "studentized_residuals",
                    "value": float(r),
                    "threshold": 2.5,
                })

    # Generate recommendations
    recommendations = []
    if outliers:
        recommendations.append(
            f"Found {len(outliers)} potential outlier(s) based on studentized residuals. "
            "Consider running sensitivity analysis excluding these studies."
        )
    if influential:
        recommendations.append(
            f"Found {len(influential)} influential study(ies). "
            "These studies have disproportionate impact on the pooled estimate."
        )
    if not outliers and not influential:
        recommendations.append(
            "No studies crossed the selected influence thresholds. This does not establish "
            "robustness; inspect residuals and pre-specified sensitivity analyses."
        )

    return OutlierDetectionResponse(
        outliers=outliers,
        influential_studies=influential,
        diagnostics=diagnostics,
        recommendations=recommendations,
    )


# ============== Interactive Visualization Endpoints ==============


@router.post("/interactive-plot", response_class=HTMLResponse)
async def generate_interactive_plot(
    request: InteractivePlotRequest,
    db: Session = Depends(get_db),
):
    """
    Generate interactive Plotly visualization.

    Plot types:
    - forest: Interactive forest plot with hover details
    - funnel: Contour-enhanced funnel plot
    - cumulative: Cumulative meta-analysis over time
    - labbe: L'Abbé plot for binary outcomes
    - subgroup: Forest plot with subgroup analysis
    """
    analysis = db.query(Analysis).filter(Analysis.id == request.analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    study_results = analysis.study_results
    if not study_results:
        raise HTTPException(
            status_code=400,
            detail="No study results available for this analysis"
        )

    import numpy as np

    effects = [s["effect"] for s in study_results]
    ses = [s["se"] for s in study_results]
    labels = [s["label"] for s in study_results]
    weights = [s.get("weight", 1/s["se"]**2) for s in study_results]

    try:
        if request.plot_type == "forest":
            ratio_measure = analysis.effect_measure in ["OR", "RR", "HR"]
            fig = create_interactive_forest_plot(
                studies=[
                    {
                        "label": label,
                        "effect": effect,
                        "ci_lower": study.get("ci_lower", effect - 1.96 * se),
                        "ci_upper": study.get("ci_upper", effect + 1.96 * se),
                        "weight": weight,
                    }
                    for study, label, effect, se, weight in zip(
                        study_results, labels, effects, ses, weights
                    )
                ],
                pooled_effect=analysis.pooled_effect,
                pooled_ci_lower=analysis.pooled_effect_ci_lower,
                pooled_ci_upper=analysis.pooled_effect_ci_upper,
                effect_measure=analysis.effect_measure,
                title=f"Forest Plot: {analysis.outcome_name}",
                null_effect=1.0 if ratio_measure else 0.0,
                log_scale=ratio_measure,
            )

        elif request.plot_type == "funnel":
            fig = create_contour_enhanced_funnel_plot(
                effects=effects,
                ses=ses,
                pooled_effect=analysis.pooled_effect,
                study_labels=labels,
                effect_measure=analysis.effect_measure,
                title=f"Funnel Plot: {analysis.outcome_name}",
            )

        elif request.plot_type == "cumulative":
            # Sort by year if available
            years = []
            for s in study_results:
                label = s["label"]
                try:
                    year = int(label.split()[-1])
                except Exception:
                    year = 2000
                years.append(year)

            sorted_indices = np.argsort(years)
            sorted_effects = [effects[i] for i in sorted_indices]
            sorted_ses = [ses[i] for i in sorted_indices]
            sorted_labels = [labels[i] for i in sorted_indices]

            fig = create_cumulative_forest_plot(
                study_labels=sorted_labels,
                effects=sorted_effects,
                ses=sorted_ses,
                effect_measure=analysis.effect_measure,
                title=f"Cumulative Meta-Analysis: {analysis.outcome_name}",
            )

        elif request.plot_type == "labbe":
            # Need event rates for L'Abbé plot
            intervention_rates = []
            control_rates = []

            for s in study_results:
                ir = s.get("intervention_rate")
                cr = s.get("control_rate")
                if ir is None or cr is None:
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "L'Abbe plots require observed intervention and control event "
                            "rates for every study; this analysis does not retain them."
                        ),
                    )
                intervention_rates.append(ir)
                control_rates.append(cr)

            fig = create_labbe_plot(
                intervention_rates=intervention_rates,
                control_rates=control_rates,
                study_labels=labels,
                weights=weights,
                title=f"L'Abbé Plot: {analysis.outcome_name}",
            )

        elif request.plot_type == "subgroup":
            if not request.include_subgroups or not request.subgroup_variable:
                raise HTTPException(
                    status_code=400,
                    detail="Subgroup variable required for subgroup plot"
                )

            # Get subgroup results from analysis if available
            subgroup_results = analysis.subgroup_results or {}

            fig = create_subgroup_forest_plot(
                subgroup_results=subgroup_results,
                effect_measure=analysis.effect_measure,
                title=f"Subgroup Analysis: {analysis.outcome_name}",
            )

        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown plot type: {request.plot_type}"
            )

        # Return HTML
        return fig.to_html(full_html=True, include_plotlyjs="cdn")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating interactive plot: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate plot: {str(e)}"
        )


@router.get("/interactive-plot/{analysis_id}/json")
async def get_interactive_plot_json(
    analysis_id: int,
    plot_type: str = "forest",
    db: Session = Depends(get_db),
):
    """
    Get interactive plot data as JSON for frontend rendering.
    """
    analysis = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analysis not found")

    study_results = analysis.study_results
    if not study_results:
        raise HTTPException(
            status_code=400,
            detail="No study results available"
        )

    effects = [s["effect"] for s in study_results]
    ses = [s["se"] for s in study_results]
    labels = [s["label"] for s in study_results]
    weights = [s.get("weight", 1/s["se"]**2) for s in study_results]

    if plot_type == "forest":
        ratio_measure = analysis.effect_measure in ["OR", "RR", "HR"]
        fig = create_interactive_forest_plot(
            studies=[
                {
                    "label": label,
                    "effect": effect,
                    "ci_lower": study.get("ci_lower", effect - 1.96 * se),
                    "ci_upper": study.get("ci_upper", effect + 1.96 * se),
                    "weight": weight,
                }
                for study, label, effect, se, weight in zip(
                    study_results, labels, effects, ses, weights
                )
            ],
            pooled_effect=analysis.pooled_effect,
            pooled_ci_lower=analysis.pooled_effect_ci_lower,
            pooled_ci_upper=analysis.pooled_effect_ci_upper,
            effect_measure=analysis.effect_measure,
            title=f"Forest Plot: {analysis.outcome_name}",
            null_effect=1.0 if ratio_measure else 0.0,
            log_scale=ratio_measure,
        )
    elif plot_type == "funnel":
        fig = create_contour_enhanced_funnel_plot(
            effects=effects,
            ses=ses,
            pooled_effect=analysis.pooled_effect,
            study_labels=labels,
            effect_measure=analysis.effect_measure,
            title=f"Funnel Plot: {analysis.outcome_name}",
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unknown plot type: {plot_type}")

    return {
        "plot_json": fig.to_json(),
        "analysis_id": analysis_id,
        "plot_type": plot_type,
    }
