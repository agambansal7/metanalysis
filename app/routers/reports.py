"""
Report generation API endpoints.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import Analysis, Project, Study, get_db
from app.models.schemas import (
    PRISMAData,
    ReportRequest,
    ReportResponse,
    GRADEAssessmentRequest,
    GRADEAssessmentResponse,
    GRADEOutcomeAssessment,
    GRADEDomainAssessment,
    EnhancedReportRequest,
    EnhancedReportResponse,
)
from app.services.report_generator import ReportGenerator
from app.services.grade_assessment import GRADEAssessment
from app.services.enhanced_report_generator import EnhancedReportGenerator
from app.utils.visualizations import create_prisma_diagram, create_risk_of_bias_plot
from app.security import Principal, require_api_key
from app.services.governance import append_audit_event, latest_signed_protocol
from app.services.reporting import build_prisma_data, publication_readiness

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/generate", response_model=ReportResponse)
async def generate_report(
    request: ReportRequest,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """
    Generate a comprehensive systematic review report.
    """
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    readiness = publication_readiness(db, project)
    if not readiness["ready"]:
        raise HTTPException(
            status_code=409,
            detail={"message": "Project is not publication-ready", **readiness},
        )
    protocol = latest_signed_protocol(db, project.id)

    # Gather project data
    studies = db.query(Study).filter(
        Study.project_id == request.project_id,
        Study.extraction_verified == True,
    ).all()
    analyses = db.query(Analysis).filter(Analysis.project_id == request.project_id).all()

    prisma_data = readiness["prisma"]
    eligibility = protocol.content.get("eligibility_criteria", {})

    # Prepare project data
    project_data = {
        "id": project.id,
        "name": project.name,
        "research_question": project.research_question,
        "inclusion_criteria": eligibility.get("inclusion", []),
        "exclusion_criteria": eligibility.get("exclusion", []),
        "pico": project.pico,
        "protocol_version": protocol.version,
        "searches": [
            {
                "database": s.database,
                "query": s.query,
                "search_date": s.search_date.isoformat() if s.search_date else None,
            }
            for s in project.searches
        ],
        "prisma": prisma_data,
        "studies": [
            {
                "id": s.id,
                "first_author": s.first_author,
                "year": s.year,
                "journal": s.journal,
                "study_design": s.study_design,
                "country": s.country,
                "setting": s.setting,
                "total_n": s.total_n,
                "intervention_name": s.intervention_name,
                "comparator_type": s.comparator_type,
                "follow_up_duration": s.follow_up_duration,
                "rob_randomization": s.rob_randomization,
                "rob_deviations": s.rob_deviations,
                "rob_missing_data": s.rob_missing_data,
                "rob_measurement": s.rob_measurement,
                "rob_selection": s.rob_selection,
                "rob_overall": s.rob_overall,
                "outcomes": [
                    {
                        "name": o.name,
                        "result_type": o.result_type,
                    }
                    for o in s.outcomes
                ],
            }
            for s in studies
        ],
    }

    # Prepare analysis results
    analysis_results = [
        {
            "name": a.name,
            "outcome_name": a.outcome_name,
            "effect_measure": a.effect_measure,
            "model": a.model,
            "n_studies": len(a.study_ids) if a.study_ids else 0,
            "pooled_effect": a.pooled_effect,
            "pooled_effect_ci_lower": a.pooled_effect_ci_lower,
            "pooled_effect_ci_upper": a.pooled_effect_ci_upper,
            "pooled_effect_p_value": a.pooled_effect_p_value,
            "q_statistic": a.q_statistic,
            "q_p_value": a.q_p_value,
            "i_squared": a.i_squared,
            "tau_squared": a.tau_squared,
            "egger_intercept": a.egger_intercept,
            "egger_p_value": a.egger_p_value,
            "trim_fill_adjusted_effect": a.trim_fill_adjusted_effect,
            "trim_fill_studies_imputed": a.trim_fill_studies_imputed,
            "sensitivity_results": a.sensitivity_results,
            "subgroup_results": a.subgroup_results,
        }
        for a in analyses
    ]

    # Generate report
    generator = ReportGenerator()
    report_path = await generator.generate_full_report(
        project_data,
        analysis_results,
        request.format,
    )
    report_sha256 = hashlib.sha256(Path(report_path).read_bytes()).hexdigest()

    # Generate PRISMA diagram
    settings = get_settings()
    output_dir = settings.output_dir / str(request.project_id)
    prisma_path = str(output_dir / "prisma_diagram.png")

    if request.include_prisma:
        create_prisma_diagram(prisma_data, prisma_path)

    # Collect figure paths
    figures = []
    for a in analyses:
        if a.forest_plot_path:
            figures.append(a.forest_plot_path)
        if a.funnel_plot_path:
            figures.append(a.funnel_plot_path)

    if request.include_prisma:
        figures.append(prisma_path)

    # Generate tables
    tables = []
    if request.include_tables:
        study_table = generator.generate_study_table(project_data['studies'])
        rob_table = generator.generate_rob_table(project_data['studies'])
        tables = ["study_characteristics", "risk_of_bias"]

    # Update project status
    project.status = "completed"
    append_audit_event(
        db,
        project_id=project.id,
        actor_id=principal.subject,
        event_type="report.generated",
        entity_type="report",
        entity_id=Path(report_path).name,
        payload={
            "sha256": report_sha256,
            "protocol_version": protocol.version,
            "format": request.format,
            "analysis_ids": [analysis.id for analysis in analyses],
        },
    )
    db.commit()

    return ReportResponse(
        project_id=request.project_id,
        report_path=report_path,
        prisma_path=prisma_path if request.include_prisma else None,
        tables=tables,
        figures=figures,
        created_at=project.updated_at,
    )


@router.get("/{project_id}/prisma")
async def get_prisma_data(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get PRISMA flow data for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return build_prisma_data(db, project)


@router.get("/{project_id}/publication-readiness")
async def get_publication_readiness(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Return the current publication-readiness gates before report generation."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return publication_readiness(db, project)


@router.post("/{project_id}/prisma-diagram")
async def generate_prisma_diagram_endpoint(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Generate PRISMA flow diagram."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get PRISMA data
    prisma_data = await get_prisma_data(project_id, db)

    # Generate diagram
    settings = get_settings()
    output_dir = settings.output_dir / str(project_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = str(output_dir / "prisma_diagram.png")
    create_prisma_diagram(prisma_data, output_path)

    return {
        "path": output_path,
        "message": "PRISMA diagram generated",
    }


@router.post("/{project_id}/rob-plot")
async def generate_rob_plot(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Generate risk of bias summary plot."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    studies = db.query(Study).filter(
        Study.project_id == project_id,
        Study.extraction_verified == True,
    ).all()

    if not studies:
        raise HTTPException(status_code=400, detail="No studies found")

    # Prepare study data
    study_data = [
        {
            "first_author": s.first_author,
            "year": s.year,
            "rob_randomization": s.rob_randomization,
            "rob_deviations": s.rob_deviations,
            "rob_missing_data": s.rob_missing_data,
            "rob_measurement": s.rob_measurement,
            "rob_selection": s.rob_selection,
        }
        for s in studies
    ]

    # Generate plot
    settings = get_settings()
    output_dir = settings.output_dir / str(project_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = str(output_dir / "rob_summary.png")
    create_risk_of_bias_plot(study_data, output_path)

    return {
        "path": output_path,
        "message": "Risk of bias plot generated",
    }


@router.get("/{project_id}/study-table")
async def get_study_characteristics_table(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get study characteristics table data."""
    studies = db.query(Study).filter(
        Study.project_id == project_id,
        Study.extraction_verified == True,
    ).all()

    generator = ReportGenerator()
    study_data = [
        {
            "first_author": s.first_author,
            "year": s.year,
            "journal": s.journal,
            "study_design": s.study_design,
            "country": s.country,
            "total_n": s.total_n,
            "intervention_name": s.intervention_name,
            "comparator_type": s.comparator_type,
            "follow_up_duration": s.follow_up_duration,
            "outcomes": [o.name for o in s.outcomes],
        }
        for s in studies
    ]

    return generator.generate_study_table(study_data)


@router.get("/{project_id}/rob-table")
async def get_rob_table(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get risk of bias table data."""
    studies = db.query(Study).filter(
        Study.project_id == project_id,
        Study.extraction_verified == True,
    ).all()

    generator = ReportGenerator()
    study_data = [
        {
            "first_author": s.first_author,
            "year": s.year,
            "rob_randomization": s.rob_randomization,
            "rob_deviations": s.rob_deviations,
            "rob_missing_data": s.rob_missing_data,
            "rob_measurement": s.rob_measurement,
            "rob_selection": s.rob_selection,
            "rob_overall": s.rob_overall,
        }
        for s in studies
    ]

    return generator.generate_rob_table(study_data)


@router.get("/download/{project_id}/{filename}")
async def download_file(
    project_id: int,
    filename: str,
    db: Session = Depends(get_db),
):
    """Download a generated file."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    settings = get_settings()
    project_dir = (settings.output_dir / str(project_id)).resolve()
    file_path = (project_dir / filename).resolve()
    if file_path.parent != project_dir:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="application/octet-stream",
    )


# ============== GRADE Assessment Endpoints ==============


@router.post("/{project_id}/grade", response_model=GRADEAssessmentResponse)
async def assess_grade(
    project_id: int,
    request: GRADEAssessmentRequest,
    db: Session = Depends(get_db),
):
    """
    Perform GRADE assessment for specified outcomes.

    GRADE domains assessed:
    - Risk of bias
    - Inconsistency (heterogeneity)
    - Indirectness
    - Imprecision
    - Publication bias

    Returns:
    - Quality rating for each outcome (High/Moderate/Low/Very Low)
    - Detailed domain assessments
    - Summary of findings table
    """
    if not get_settings().enable_experimental_methods:
        raise HTTPException(
            status_code=501,
            detail=(
                "Automatic GRADE ratings are disabled: certainty judgments require explicit "
                "human domain decisions and rationale."
            ),
        )
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get analyses
    analyses = db.query(Analysis).filter(
        Analysis.id.in_(request.analysis_ids),
        Analysis.project_id == project_id,
    ).all()

    if not analyses:
        raise HTTPException(status_code=404, detail="No analyses found")

    # Get studies for risk of bias data
    studies = db.query(Study).filter(
        Study.project_id == project_id,
        Study.extraction_verified == True,
    ).all()

    study_data = [
        {
            "id": s.id,
            "first_author": s.first_author,
            "year": s.year,
            "risk_of_bias": {
                "randomization": s.rob_randomization,
                "deviations": s.rob_deviations,
                "missing_data": s.rob_missing_data,
                "measurement": s.rob_measurement,
                "selection": s.rob_selection,
                "overall": s.rob_overall,
            },
        }
        for s in studies
    ]

    # Perform GRADE assessment
    grade_service = GRADEAssessment()
    assessments = []

    for outcome_name in request.outcome_names:
        # Find matching analysis
        analysis = next(
            (a for a in analyses if a.outcome_name == outcome_name),
            None
        )

        if not analysis:
            continue

        # Prepare meta-analysis result
        meta_result = {
            "effect": analysis.pooled_effect,
            "ci_lower": analysis.pooled_effect_ci_lower,
            "ci_upper": analysis.pooled_effect_ci_upper,
            "heterogeneity": {
                "i_squared": analysis.i_squared or 0,
                "q_p_value": analysis.q_p_value or 1,
            },
            "egger_test": {
                "p_value": analysis.egger_p_value or 1,
            },
            # All ratio effects are stored on the natural-log scale.
            "null_effect": 0,
            "effect_measure": analysis.effect_measure,
        }

        # Run GRADE assessment
        result = grade_service.assess_outcome(
            outcome_name=outcome_name,
            studies=study_data,
            meta_analysis_result=meta_result,
            is_rct=request.is_rct,
        )

        # Convert to response schema
        domain_assessments = {
            domain: GRADEDomainAssessment(
                rating=data["rating"],
                downgrade=data["downgrade"],
                explanation=data["explanation"],
            )
            for domain, data in result["domains"].items()
        }

        assessments.append(GRADEOutcomeAssessment(
            outcome=result["outcome"],
            starting_quality=result["starting_quality"],
            domains=domain_assessments,
            total_downgrades=result["total_downgrades"],
            final_quality=result["final_quality"],
            final_level=result["final_level"],
            summary=result["summary"],
        ))

    # Generate evidence profile
    profile = grade_service.generate_evidence_profile(
        [a.model_dump() for a in assessments]
    )

    # Generate Summary of Findings table
    sof_table = None
    try:
        sof_table = await grade_service.generate_grade_table(
            request.outcome_names,
            [a.model_dump() for a in assessments]
        )
    except Exception as e:
        logger.warning(f"Could not generate SoF table: {e}")

    return GRADEAssessmentResponse(
        project_id=project_id,
        assessments=assessments,
        evidence_profile=profile,
        summary_of_findings_table=sof_table,
    )


@router.get("/{project_id}/grade-summary")
async def get_grade_summary(
    project_id: int,
    db: Session = Depends(get_db),
):
    """
    Get a simplified GRADE quality summary for all analyzed outcomes.
    """
    if not get_settings().enable_experimental_methods:
        raise HTTPException(
            status_code=501,
            detail="Heuristic GRADE summaries are disabled pending human-governed assessments.",
        )
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    analyses = db.query(Analysis).filter(
        Analysis.project_id == project_id
    ).all()

    # Quick GRADE assessment
    summary = []
    for analysis in analyses:
        # Simplified assessment based on available data
        quality = "moderate"  # Default

        # Downgrade for high heterogeneity
        if analysis.i_squared and analysis.i_squared > 50:
            quality = "low"

        # Downgrade for imprecision (CI crosses null)
        # Ratio effects are persisted on the natural-log scale.
        null = 0

        if (
            analysis.pooled_effect_ci_lower is not None
            and analysis.pooled_effect_ci_upper is not None
        ):
            if analysis.pooled_effect_ci_lower <= null <= analysis.pooled_effect_ci_upper:
                if quality == "moderate":
                    quality = "low"
                elif quality == "low":
                    quality = "very_low"

        # Check publication bias
        if analysis.egger_p_value and analysis.egger_p_value < 0.05:
            if quality != "very_low":
                quality = "low"

        summary.append({
            "outcome": analysis.outcome_name,
            "n_studies": len(analysis.study_ids) if analysis.study_ids else 0,
            "effect": analysis.pooled_effect,
            "ci": [analysis.pooled_effect_ci_lower, analysis.pooled_effect_ci_upper],
            "i_squared": analysis.i_squared,
            "estimated_quality": quality,
        })

    return {
        "project_id": project_id,
        "outcomes": summary,
    }


# ============== Enhanced Report Generation ==============


@router.post("/enhanced-report", response_model=EnhancedReportResponse)
async def generate_enhanced_report(
    request: EnhancedReportRequest,
    db: Session = Depends(get_db),
):
    """
    Generate comprehensive systematic review report with all enhancements.

    Includes:
    - Structured abstract
    - Complete methods section
    - Results with all analyses
    - GRADE assessments
    - PRISMA checklist
    - Bibliography in specified format
    - All figures and tables
    """
    if not get_settings().enable_ai_narrative_drafts:
        raise HTTPException(
            status_code=501,
            detail=(
                "AI-authored narrative reports are disabled. Use /api/reports/generate for the "
                "deterministic, audited publication report."
            ),
        )
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Gather data
    studies = db.query(Study).filter(Study.project_id == request.project_id).all()
    analyses = db.query(Analysis).filter(Analysis.project_id == request.project_id).all()

    # Calculate PRISMA numbers
    total_articles = len(project.articles)
    duplicates = sum(1 for a in project.articles if a.is_duplicate)
    screened = sum(1 for a in project.articles if a.screening)
    excluded_screening = sum(
        1 for a in project.articles
        if a.screening and a.screening.final_decision == "exclude"
    )
    included = sum(
        1 for a in project.articles
        if a.screening and a.screening.final_decision == "include"
    )

    prisma_data = {
        "identification": {
            "pubmed": sum(1 for a in project.articles if a.source_database == "pubmed"),
            "cochrane": sum(1 for a in project.articles if a.source_database == "cochrane"),
        },
        "total_identified": total_articles,
        "duplicates_removed": duplicates,
        "screened": screened,
        "excluded_screening": excluded_screening,
        "full_text_assessed": included,
        "excluded_full_text": included - len(studies),
        "included": len(studies),
    }

    # Prepare data for report generator
    project_data = {
        "id": project.id,
        "name": project.name,
        "research_question": project.research_question,
        "inclusion_criteria": project.inclusion_criteria or [],
        "exclusion_criteria": project.exclusion_criteria or [],
        "pico": project.pico,
        "searches": [
            {
                "database": s.database,
                "query": s.query,
                "search_date": s.search_date.isoformat() if s.search_date else None,
            }
            for s in project.searches
        ],
        "prisma": prisma_data,
        "studies": [
            {
                "id": s.id,
                "first_author": s.first_author,
                "year": s.year,
                "journal": s.journal,
                "study_design": s.study_design,
                "country": s.country,
                "setting": s.setting,
                "total_n": s.total_n,
                "intervention_name": s.intervention_name,
                "comparator_type": s.comparator_type,
                "follow_up_duration": s.follow_up_duration,
                "rob_randomization": s.rob_randomization,
                "rob_deviations": s.rob_deviations,
                "rob_missing_data": s.rob_missing_data,
                "rob_measurement": s.rob_measurement,
                "rob_selection": s.rob_selection,
                "rob_overall": s.rob_overall,
                "pmid": s.article.pmid if s.article else None,
                "doi": s.article.doi if s.article else None,
            }
            for s in studies
        ],
    }

    analysis_results = [
        {
            "name": a.name,
            "outcome_name": a.outcome_name,
            "effect_measure": a.effect_measure,
            "model": a.model,
            "n_studies": len(a.study_ids) if a.study_ids else 0,
            "pooled_effect": a.pooled_effect,
            "pooled_effect_ci_lower": a.pooled_effect_ci_lower,
            "pooled_effect_ci_upper": a.pooled_effect_ci_upper,
            "pooled_effect_p_value": a.pooled_effect_p_value,
            "q_statistic": a.q_statistic,
            "q_p_value": a.q_p_value,
            "i_squared": a.i_squared,
            "tau_squared": a.tau_squared,
            "egger_p_value": a.egger_p_value,
            "study_results": a.study_results,
        }
        for a in analyses
    ]

    # Generate enhanced report
    try:
        generator = EnhancedReportGenerator()

        settings = get_settings()
        output_dir = settings.output_dir / str(request.project_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate main report
        report_path = await generator.generate_full_report(
            project_data,
            analysis_results,
            request.format,
        )

        # Generate structured abstract
        abstract = None
        if request.include_structured_abstract:
            abstract = await generator.generate_structured_abstract(
                project_data,
                analysis_results,
            )

        # Generate bibliography
        bibliography_path = None
        if request.include_bibliography:
            bibliography_path = str(output_dir / f"bibliography_{request.bibliography_format}.txt")
            await generator.generate_bibliography(
                project_data["studies"],
                bibliography_path,
                request.bibliography_format,
            )

        # Generate PRISMA diagram
        prisma_path = None
        if request.include_prisma:
            prisma_path = str(output_dir / "prisma_diagram.png")
            create_prisma_diagram(prisma_data, prisma_path)

        # Generate GRADE table
        grade_table_path = None
        if request.include_grade and analyses:
            grade_service = GRADEAssessment()
            grade_table_path = str(output_dir / "grade_summary.md")
            # Generate simplified GRADE table (full assessment requires separate endpoint)

        # Collect all figures
        figures = []
        for a in analyses:
            if a.forest_plot_path:
                figures.append(a.forest_plot_path)
            if a.funnel_plot_path:
                figures.append(a.funnel_plot_path)

        if prisma_path:
            figures.append(prisma_path)

        # Update project status
        project.status = "completed"
        db.commit()

        return EnhancedReportResponse(
            project_id=request.project_id,
            report_path=report_path,
            prisma_path=prisma_path,
            grade_table_path=grade_table_path,
            bibliography_path=bibliography_path,
            abstract=abstract,
            tables=["study_characteristics", "risk_of_bias"] if request.include_tables else [],
            figures=figures,
            created_at=project.updated_at,
        )

    except Exception as e:
        logger.error(f"Error generating enhanced report: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed: {str(e)}"
        )


@router.get("/{project_id}/prisma-checklist")
async def get_prisma_checklist(
    project_id: int,
    db: Session = Depends(get_db),
):
    """
    Get PRISMA 2020 checklist status for the project.

    Returns which PRISMA items are fulfilled based on current project data.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    studies = db.query(Study).filter(Study.project_id == project_id).all()
    analyses = db.query(Analysis).filter(Analysis.project_id == project_id).all()
    readiness = publication_readiness(db, project)

    # PRISMA 2020 checklist items
    checklist = {
        "title": {
            "item_1": {
                "description": "Identify the report as a systematic review",
                "fulfilled": bool(project.name),
                "details": project.name,
            },
        },
        "abstract": {
            "item_2": {
                "description": "Structured abstract",
                "fulfilled": False,
                "details": "Generate with /reports/enhanced-report",
            },
        },
        "introduction": {
            "item_3": {
                "description": "Rationale - describe rationale in context of existing knowledge",
                "fulfilled": bool(project.description),
            },
            "item_4": {
                "description": "Objectives - provide explicit statement of PICO",
                "fulfilled": bool(project.pico),
                "details": project.pico,
            },
        },
        "methods": {
            "item_5": {
                "description": "Eligibility criteria",
                "fulfilled": bool(project.inclusion_criteria) and bool(project.exclusion_criteria),
            },
            "item_6": {
                "description": "Information sources - list databases searched",
                "fulfilled": len(project.searches) > 0,
                "details": list(set(s.database for s in project.searches)),
            },
            "item_7": {
                "description": "Search strategy - full search strategy",
                "fulfilled": any(s.query for s in project.searches),
            },
            "item_8": {
                "description": "Selection process",
                "fulfilled": (
                    readiness["prisma"]["pending_title_abstract"] == 0
                    and readiness["prisma"]["pending_full_text"] == 0
                ),
            },
            "item_9": {
                "description": "Data collection process",
                "fulfilled": readiness["prisma"]["included_without_verified_extraction"] == 0,
            },
            "item_10a": {
                "description": "Data items - outcomes",
                "fulfilled": len(studies) > 0 and any(s.outcomes for s in studies),
            },
            "item_11": {
                "description": "Risk of bias assessment",
                "fulfilled": any(s.rob_overall for s in studies),
            },
            "item_12": {
                "description": "Effect measures",
                "fulfilled": len(analyses) > 0,
            },
            "item_13": {
                "description": "Synthesis methods",
                "fulfilled": len(analyses) > 0,
                "details": [a.model for a in analyses],
            },
        },
        "results": {
            "item_16": {
                "description": "Study selection - PRISMA flow",
                "fulfilled": len(project.articles) > 0,
            },
            "item_17": {
                "description": "Study characteristics",
                "fulfilled": len(studies) > 0,
            },
            "item_18": {
                "description": "Risk of bias in studies",
                "fulfilled": any(s.rob_overall for s in studies),
            },
            "item_20": {
                "description": "Results of syntheses",
                "fulfilled": len(analyses) > 0 and all(
                    a.pooled_effect is not None for a in analyses
                ),
            },
            "item_21": {
                "description": "Heterogeneity",
                "fulfilled": all(a.i_squared is not None for a in analyses) if analyses else False,
            },
            "item_22": {
                "description": "Publication bias",
                "fulfilled": any(a.egger_p_value for a in analyses),
            },
            "item_23": {
                "description": "Certainty of evidence",
                "fulfilled": False,
                "details": "Generate with /reports/{project_id}/grade",
            },
        },
    }

    # Calculate completion percentage
    total_items = sum(
        len(section) for section in checklist.values()
    )
    fulfilled_items = sum(
        1 for section in checklist.values()
        for item in section.values()
        if item.get("fulfilled", False)
    )

    return {
        "project_id": project_id,
        "checklist": checklist,
        "completion_percentage": round(fulfilled_items / total_items * 100, 1) if total_items > 0 else 0,
        "items_fulfilled": fulfilled_items,
        "total_items": total_items,
    }
