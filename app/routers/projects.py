"""
Project management API endpoints.
"""

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import Project, ProtocolVersion, get_db
from app.models.schemas import (
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    QuestionValidationRequest,
    QuestionValidationResponse,
    QuestionImprovementRequest,
)
from app.services.search_strategy import SearchStrategyGenerator
from app.services.question_validator import QuestionValidatorService
from app.security import Principal, require_api_key
from app.services.governance import append_audit_event, content_digest, latest_signed_protocol

router = APIRouter()


@router.post("/", response_model=ProjectResponse)
async def create_project(
    project: ProjectCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """
    Create a new systematic review project.

    Args:
        project.review_type:
            - "meta_analysis" (default): Excludes meta-analyses/reviews to avoid double-counting
            - "systematic_review": May include reviews as evidence sources
    """
    db_project = Project(
        name=project.name,
        research_question=project.research_question,
        description=project.description,
        review_type=project.review_type,  # meta_analysis or systematic_review
        inclusion_criteria=project.inclusion_criteria,
        exclusion_criteria=project.exclusion_criteria,
        status="created",
    )

    db.add(db_project)
    db.flush()

    protocol_content = {
        "review_question": project.research_question,
        "eligibility_criteria": {
            "inclusion": project.inclusion_criteria or [],
            "exclusion": project.exclusion_criteria or [],
        },
        "information_sources": [],
        "search_strategy": {},
        "outcomes": [],
        "analysis_plan": {},
        "risk_of_bias_plan": {},
        "certainty_plan": {},
    }
    protocol = ProtocolVersion(
        project_id=db_project.id,
        version=1,
        status="draft",
        content=protocol_content,
        content_sha256=content_digest(protocol_content),
        created_by=principal.subject,
    )
    db.add(protocol)
    db.flush()
    append_audit_event(
        db,
        project_id=db_project.id,
        actor_id=principal.subject,
        event_type="project.created",
        entity_type="project",
        entity_id=db_project.id,
        payload={"name": db_project.name, "protocol_version": 1},
    )
    db.commit()
    db.refresh(db_project)

    return db_project


@router.get("/", response_model=List[ProjectResponse])
async def list_projects(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
):
    """List all projects."""
    projects = db.query(Project).offset(skip).limit(limit).all()
    return projects


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get a specific project by ID."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@router.put("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: int,
    project_update: ProjectUpdate,
    db: Session = Depends(get_db),
):
    """Update a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    update_data = project_update.model_dump(exclude_unset=True)
    protocol_controlled = {
        "research_question",
        "review_type",
        "inclusion_criteria",
        "exclusion_criteria",
    }
    if latest_signed_protocol(db, project_id) and protocol_controlled.intersection(update_data):
        raise HTTPException(
            status_code=409,
            detail=(
                "Protocol-controlled fields cannot be edited after signing; create and sign "
                "an amended protocol version with a reason."
            ),
        )
    for key, value in update_data.items():
        setattr(project, key, value)

    db.commit()
    db.refresh(project)

    return project


@router.delete("/{project_id}")
async def delete_project(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Delete a project and all associated data."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    db.delete(project)
    db.commit()

    return {"message": "Project deleted successfully"}


@router.post("/{project_id}/generate-criteria")
async def generate_criteria(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Generate suggested inclusion/exclusion criteria for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    generator = SearchStrategyGenerator()

    # If PICO exists, use it; otherwise generate it
    if not project.pico:
        strategy = await generator.generate_strategy(project.research_question)
        project.pico = strategy.get('pico')
        db.commit()

    # Generate criteria
    criteria = await generator.generate_inclusion_exclusion_criteria(
        project.research_question,
        project.pico or {},
    )

    # Update project with suggested criteria (only if not already set)
    if not project.inclusion_criteria:
        project.inclusion_criteria = criteria['inclusion']
    if not project.exclusion_criteria:
        project.exclusion_criteria = criteria['exclusion']

    db.commit()
    db.refresh(project)

    return {
        "suggested_inclusion": criteria['inclusion'],
        "suggested_exclusion": criteria['exclusion'],
        "pico": project.pico,
    }


@router.get("/{project_id}/summary")
async def get_project_summary(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get summary statistics for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Count articles, studies, etc.
    total_articles = len(project.articles)
    screened_articles = sum(1 for a in project.articles if a.screening)
    included_articles = sum(
        1 for a in project.articles
        if a.screening and a.screening.final_decision == "include"
    )
    excluded_articles = sum(
        1 for a in project.articles
        if a.screening and a.screening.final_decision == "exclude"
    )
    pending_review = sum(
        1 for a in project.articles
        if a.screening and a.screening.final_decision is None
    )

    total_studies = len(project.studies)
    verified_studies = sum(1 for s in project.studies if s.extraction_verified)

    total_analyses = len(project.analyses)

    # PRISMA numbers
    duplicates = sum(1 for a in project.articles if a.is_duplicate)

    return {
        "project_id": project_id,
        "status": project.status,
        "articles": {
            "total": total_articles,
            "screened": screened_articles,
            "included": included_articles,
            "excluded": excluded_articles,
            "pending_review": pending_review,
            "duplicates": duplicates,
        },
        "studies": {
            "total": total_studies,
            "verified": verified_studies,
        },
        "analyses": {
            "total": total_analyses,
        },
        "searches": {
            "total": len(project.searches),
            "databases": list(set(s.database for s in project.searches)),
        },
        "prisma": {
            "total_identified": total_articles,
            "duplicates_removed": duplicates,
            "screened": screened_articles,
            "excluded_screening": excluded_articles,
            "full_text_assessed": included_articles,
            "included": total_studies,
        },
    }


@router.post("/validate-question", response_model=QuestionValidationResponse)
async def validate_research_question(
    request: QuestionValidationRequest,
    db: Session = Depends(get_db),
):
    """
    Validate a research question before creating a project.

    Uses Claude AI to assess:
    - PICO completeness and clarity
    - Question quality and answerability
    - Identifies potential issues
    - Suggests improvements
    - Checks for similar existing projects
    """
    validator = QuestionValidatorService()

    # Validate the question
    validation_result = await validator.validate_question(request.research_question)

    # Check similarity with existing projects if requested
    similar_projects = None
    if request.check_similarity:
        existing_questions = [
            p.research_question
            for p in db.query(Project).all()
        ]
        if existing_questions:
            similarity_result = await validator.check_similarity_with_existing(
                request.research_question,
                existing_questions
            )
            similar_projects = similarity_result.get("similar_projects", [])

    # Combine results
    return QuestionValidationResponse(
        pico_scores=validation_result.get("pico_scores", {}),
        quality_scores=validation_result.get("quality_scores", {}),
        overall_score=validation_result.get("overall_score", 5),
        is_valid=validation_result.get("is_valid", True),
        issues=validation_result.get("issues", []),
        suggestions=validation_result.get("suggestions", []),
        recommended_review_type=validation_result.get("recommended_review_type"),
        pico_extracted=validation_result.get("pico_extracted"),
        feedback_message=validation_result.get("feedback_message", ""),
        similar_projects=similar_projects,
    )


@router.post("/suggest-improvements")
async def suggest_question_improvements(
    request: QuestionImprovementRequest,
):
    """
    Get detailed improvement suggestions for a research question.

    Returns three levels of improvements:
    - Minimal: Fix clarity issues only
    - Moderate: Enhance PICO specificity
    - Optimal: Publication-ready question
    """
    validator = QuestionValidatorService()

    improvements = await validator.suggest_improvements(
        request.research_question,
        request.specific_issue
    )

    return improvements


@router.post("/{project_id}/validate")
async def validate_project_question(
    project_id: int,
    db: Session = Depends(get_db),
):
    """
    Validate the research question of an existing project.

    Returns validation results and improvement suggestions.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    validator = QuestionValidatorService()

    # Validate the question
    validation_result = await validator.validate_question(project.research_question)

    # Check similarity with other projects (excluding current)
    existing_questions = [
        p.research_question
        for p in db.query(Project).filter(Project.id != project_id).all()
    ]

    similarity_result = None
    if existing_questions:
        similarity_result = await validator.check_similarity_with_existing(
            project.research_question,
            existing_questions
        )

    return {
        "project_id": project_id,
        "validation": validation_result,
        "similar_projects": similarity_result,
    }
