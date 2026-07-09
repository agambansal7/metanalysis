"""
Article screening API endpoints.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from app.models.database import Article, Project, Screening, get_db, utcnow
from app.models.schemas import (
    ArticleWithScreening,
    BatchScreenRequest,
    ScreeningCreate,
    ScreeningResponse,
    ScreeningUpdate,
    ReviewDecisionCreate,
)
from app.security import Principal, require_api_key
from app.routers.governance import submit_review_decision
from app.services.screening_service import ScreeningService

router = APIRouter()


@router.post("/{project_id}/batch")
async def batch_screen_articles(
    project_id: int,
    request: BatchScreenRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """
    Screen multiple articles using AI.

    This runs screening in the background. Poll the status endpoint to check progress.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get articles to screen
    if request.article_ids:
        articles = db.query(Article).filter(
            Article.project_id == project_id,
            Article.id.in_(request.article_ids),
        ).all()
    else:
        # Get all unscreened articles
        articles = db.query(Article).filter(
            Article.project_id == project_id,
            Article.is_duplicate == False,
        ).outerjoin(Screening).filter(
            Screening.id.is_(None)
        ).all()

    if not articles:
        return {"message": "No articles to screen", "count": 0}

    # Run screening in background
    background_tasks.add_task(
        _run_batch_screening,
        project_id,
        [a.id for a in articles],
        request.batch_size,
    )

    # Update project status
    project.status = "screening"
    db.commit()

    return {
        "message": "Screening started",
        "articles_queued": len(articles),
    }


async def _run_batch_screening(
    project_id: int,
    article_ids: List[int],
    batch_size: int,
):
    """Background task to run batch screening."""
    from app.models.database import get_session_local

    SessionLocal = get_session_local()
    db = SessionLocal()

    try:
        project = db.query(Project).filter(Project.id == project_id).first()
        if not project:
            return

        screening_service = ScreeningService()

        # Process in batches
        for i in range(0, len(article_ids), batch_size):
            batch_ids = article_ids[i:i + batch_size]

            # Get articles
            articles = db.query(Article).filter(
                Article.id.in_(batch_ids)
            ).all()

            # Convert to dicts
            article_dicts = [
                {
                    "id": a.id,
                    "title": a.title,
                    "abstract": a.abstract,
                    "authors": a.authors,
                    "year": a.year,
                    "journal": a.journal,
                }
                for a in articles
            ]

            # Screen batch (pass review_type to exclude reviews for meta-analysis)
            results = await screening_service.screen_batch(
                article_dicts,
                project.research_question,
                project.inclusion_criteria or [],
                project.exclusion_criteria or [],
                pre_rank=False,  # Already ranked
                review_type=getattr(project, 'review_type', 'meta_analysis'),
            )

            # Save results
            for result in results:
                article_id = result.get("id")

                # Check if screening already exists
                existing = db.query(Screening).filter(
                    Screening.article_id == article_id
                ).first()

                if existing:
                    # Update existing
                    existing.ai_decision = result.get("ai_decision")
                    existing.ai_confidence = result.get("ai_confidence")
                    existing.ai_reasoning = result.get("ai_reasoning")
                    existing.ai_study_type = result.get("ai_study_type")
                    existing.ai_relevant_criteria = result.get("ai_relevant_criteria")
                    existing.ai_red_flags = result.get("ai_red_flags")
                    # Preserve human decisions; AI output is advisory only.
                else:
                    # Create new
                    screening = Screening(
                        article_id=article_id,
                        ai_decision=result.get("ai_decision"),
                        ai_confidence=result.get("ai_confidence"),
                        ai_reasoning=result.get("ai_reasoning"),
                        ai_study_type=result.get("ai_study_type"),
                        ai_relevant_criteria=result.get("ai_relevant_criteria"),
                        ai_red_flags=result.get("ai_red_flags"),
                        final_decision=None,
                    )
                    db.add(screening)

            db.commit()

    except Exception as e:
        import logging
        logging.error(f"Error in batch screening: {e}")
    finally:
        db.close()


@router.get("/{project_id}/status")
async def get_screening_status(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get screening progress for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    total_articles = db.query(Article).filter(
        Article.project_id == project_id,
        Article.is_duplicate == False,
    ).count()

    screened = db.query(Screening).join(Article).filter(
        Article.project_id == project_id,
    ).count()

    # Get screening summary
    screenings = db.query(Screening).join(Article).filter(
        Article.project_id == project_id,
    ).all()

    ai_include = sum(1 for s in screenings if s.ai_decision == "include")
    ai_exclude = sum(1 for s in screenings if s.ai_decision == "exclude")
    ai_maybe = sum(1 for s in screenings if s.ai_decision == "maybe")

    user_reviewed = sum(1 for s in screenings if s.user_decision is not None)

    final_include = sum(1 for s in screenings if s.final_decision == "include")
    final_exclude = sum(1 for s in screenings if s.final_decision == "exclude")
    needs_review = sum(1 for s in screenings if s.final_decision is None)

    return {
        "project_id": project_id,
        "total_articles": total_articles,
        "screened": screened,
        "remaining": total_articles - screened,
        "progress_percent": round(screened / total_articles * 100, 1) if total_articles > 0 else 0,
        "ai_decisions": {
            "include": ai_include,
            "exclude": ai_exclude,
            "maybe": ai_maybe,
        },
        "user_reviewed": user_reviewed,
        "final_decisions": {
            "include": final_include,
            "exclude": final_exclude,
            "needs_review": needs_review,
        },
    }


@router.get("/{project_id}/articles", response_model=List[ArticleWithScreening])
async def get_screened_articles(
    project_id: int,
    filter_by: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """
    Get articles with screening results.

    Args:
        filter_by: Filter by screening status (include, exclude, maybe, needs_review, unscreened)
    """
    query = db.query(Article).filter(
        Article.project_id == project_id,
        Article.is_duplicate == False,
    ).outerjoin(Screening)

    if filter_by == "include":
        query = query.filter(Screening.final_decision == "include")
    elif filter_by == "exclude":
        query = query.filter(Screening.final_decision == "exclude")
    elif filter_by == "maybe":
        query = query.filter(Screening.ai_decision == "maybe")
    elif filter_by == "needs_review":
        query = query.filter(Screening.final_decision.is_(None), Screening.id.isnot(None))
    elif filter_by == "unscreened":
        query = query.filter(Screening.id.is_(None))

    # Order by similarity score
    query = query.order_by(Article.similarity_score.desc().nullslast())

    articles = query.offset(skip).limit(limit).all()

    # Build response with screening info
    response = []
    for article in articles:
        article_dict = {
            "id": article.id,
            "project_id": article.project_id,
            "pmid": article.pmid,
            "doi": article.doi,
            "cochrane_id": article.cochrane_id,
            "title": article.title,
            "abstract": article.abstract,
            "authors": article.authors,
            "journal": article.journal,
            "year": article.year,
            "publication_date": article.publication_date,
            "source_database": article.source_database,
            "similarity_score": article.similarity_score,
            "is_duplicate": article.is_duplicate,
            "created_at": article.created_at,
            "screening": None,
        }

        if article.screening:
            article_dict["screening"] = {
                "id": article.screening.id,
                "article_id": article.screening.article_id,
                "ai_decision": article.screening.ai_decision,
                "ai_confidence": article.screening.ai_confidence,
                "ai_reasoning": article.screening.ai_reasoning,
                "ai_study_type": article.screening.ai_study_type,
                "ai_relevant_criteria": article.screening.ai_relevant_criteria,
                "ai_red_flags": article.screening.ai_red_flags,
                "user_decision": article.screening.user_decision,
                "user_notes": article.screening.user_notes,
                "final_decision": article.screening.final_decision,
                "screened_at": article.screening.screened_at,
                "reviewed_at": article.screening.reviewed_at,
            }

        response.append(article_dict)

    return response


@router.post("/article/{article_id}")
async def screen_single_article(
    article_id: int,
    request: ScreeningCreate,
    db: Session = Depends(get_db),
):
    """Screen a single article using AI."""
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")

    # Get project
    project = db.query(Project).filter(Project.id == article.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Use provided criteria or project defaults
    inclusion_criteria = request.inclusion_criteria or project.inclusion_criteria or []
    exclusion_criteria = request.exclusion_criteria or project.exclusion_criteria or []
    research_question = request.research_question or project.research_question

    # Prepare article dict
    article_dict = {
        "title": article.title,
        "abstract": article.abstract,
        "authors": article.authors,
        "year": article.year,
        "journal": article.journal,
    }

    # Run screening (pass review_type to exclude reviews for meta-analysis)
    screening_service = ScreeningService()
    result = await screening_service.screen_article(
        article_dict,
        research_question,
        inclusion_criteria,
        exclusion_criteria,
        review_type=getattr(project, 'review_type', 'meta_analysis'),
    )

    # Save or update screening
    existing = db.query(Screening).filter(Screening.article_id == article_id).first()
    if existing:
        existing.ai_decision = result.get("ai_decision")
        existing.ai_confidence = result.get("ai_confidence")
        existing.ai_reasoning = result.get("ai_reasoning")
        existing.ai_study_type = result.get("ai_study_type")
        existing.ai_relevant_criteria = result.get("ai_relevant_criteria")
        existing.ai_red_flags = result.get("ai_red_flags")
        # Preserve human decisions; AI output is advisory only.
        existing.screened_at = utcnow()
        db.commit()
        db.refresh(existing)
        return existing
    else:
        screening = Screening(
            article_id=article_id,
            ai_decision=result.get("ai_decision"),
            ai_confidence=result.get("ai_confidence"),
            ai_reasoning=result.get("ai_reasoning"),
            ai_study_type=result.get("ai_study_type"),
            ai_relevant_criteria=result.get("ai_relevant_criteria"),
            ai_red_flags=result.get("ai_red_flags"),
            final_decision=None,
            screened_at=utcnow(),
        )
        db.add(screening)
        db.commit()
        db.refresh(screening)
        return screening


@router.put("/article/{article_id}", response_model=ScreeningResponse)
async def update_screening(
    article_id: int,
    update: ScreeningUpdate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Record one independent human title/abstract decision."""
    screening = db.query(Screening).filter(
        Screening.article_id == article_id
    ).first()

    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found")

    article = db.query(Article).filter(Article.id == article_id).first()
    await submit_review_decision(
        project_id=article.project_id,
        article_id=article_id,
        request=ReviewDecisionCreate(
            stage="title_abstract",
            decision=update.user_decision,
            exclusion_reason=(update.user_notes if update.user_decision == "exclude" else None),
            notes=update.user_notes,
        ),
        principal=principal,
        db=db,
    )
    db.refresh(screening)

    return screening


@router.post("/article/{article_id}/confirm")
async def confirm_ai_decision(
    article_id: int,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Record one human review agreeing with the AI recommendation."""
    screening = db.query(Screening).filter(
        Screening.article_id == article_id
    ).first()

    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found")

    if screening.ai_decision not in {"include", "exclude"}:
        raise HTTPException(status_code=422, detail="AI recommendation is not confirmable")
    article = db.query(Article).filter(Article.id == article_id).first()
    await submit_review_decision(
        project_id=article.project_id,
        article_id=article_id,
        request=ReviewDecisionCreate(
            stage="title_abstract",
            decision=screening.ai_decision,
            exclusion_reason=(
                screening.ai_reasoning if screening.ai_decision == "exclude" else None
            ),
            notes="Human reviewer confirmed the AI recommendation.",
        ),
        principal=principal,
        db=db,
    )
    db.refresh(screening)

    return {"message": "Decision confirmed", "final_decision": screening.final_decision}


@router.post("/{project_id}/bulk-confirm")
async def bulk_confirm_decisions(
    project_id: int,
    decision_type: str = "include",
    min_confidence: int = 70,
    db: Session = Depends(get_db),
):
    """
    Bulk confirmation is disabled because it bypasses independent record-level review.

    Args:
        decision_type: Which AI decisions to confirm (include/exclude)
        min_confidence: Minimum confidence threshold
    """
    raise HTTPException(
        status_code=410,
        detail=(
            "Bulk AI confirmation is disabled. Submit record-level decisions from two "
            "independent reviewer credentials."
        ),
    )
