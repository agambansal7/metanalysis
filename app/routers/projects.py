"""
Project management API endpoints.
"""

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.dependencies import get_current_user
from app.models.database import Job, Project, UsageEvent, User, get_db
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

router = APIRouter()


def _owned(query, project, user):
    """Enforce ownership when a user is authenticated (and the project has an owner)."""
    if user and project.owner_id and project.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")


@router.post("/", response_model=ProjectResponse)
async def create_project(
    project: ProjectCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Create a new systematic review project.

    Args:
        project.review_type:
            - "meta_analysis" (default): Excludes meta-analyses/reviews to avoid double-counting
            - "systematic_review": May include reviews as evidence sources
    """
    db_project = Project(
        owner_id=user.id if user else None,
        name=project.name,
        research_question=project.research_question,
        description=project.description,
        review_type=project.review_type,  # meta_analysis or systematic_review
        inclusion_criteria=project.inclusion_criteria,
        exclusion_criteria=project.exclusion_criteria,
        status="created",
    )

    db.add(db_project)
    db.commit()
    db.refresh(db_project)

    return db_project


@router.get("/", response_model=List[ProjectResponse])
async def list_projects(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """List projects. When authenticated, returns only the user's projects."""
    q = db.query(Project)
    if user:
        q = q.filter((Project.owner_id == user.id) | (Project.owner_id.is_(None)))
    projects = q.offset(skip).limit(limit).all()
    return projects


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Get a specific project by ID."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    _owned(db, project, user)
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
    for key, value in update_data.items():
        setattr(project, key, value)

    db.commit()
    db.refresh(project)

    return project


@router.delete("/{project_id}")
async def delete_project(
    project_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Delete a project and all associated data."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    _owned(db, project, user)

    db.delete(project)
    db.commit()

    return {"message": "Project deleted successfully"}


@router.get("/{project_id}/usage")
async def get_project_usage(project_id: int, db: Session = Depends(get_db)):
    """Token usage and estimated cost for the project, broken down by stage."""
    from app.utils.usage import summarize
    events = db.query(UsageEvent).filter(UsageEvent.project_id == project_id).all()
    summary = summarize(events)
    summary["project_id"] = project_id
    summary["events"] = len(events)
    return summary


@router.get("/{project_id}/jobs")
async def get_project_jobs(project_id: int, db: Session = Depends(get_db)):
    """Durable background jobs for the project (screening, analysis, benchmarks)."""
    jobs = db.query(Job).filter(Job.project_id == project_id).order_by(Job.id.desc()).limit(20).all()
    return [{
        "id": j.id, "kind": j.kind, "status": j.status,
        "progress": j.progress, "total": j.total,
        "error": j.error, "result": j.result,
        "created_at": j.created_at, "updated_at": j.updated_at,
    } for j in jobs]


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
