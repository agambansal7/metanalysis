"""
Article screening API endpoints.
"""

import asyncio
import logging
import math
import random
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, BackgroundTasks, UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import Article, Job, Project, ReviewerDecision, Screening, get_db
from app.models.schemas import (
    ArticleWithScreening,
    BatchScreenRequest,
    ExcludeAuditRequest,
    FullTextDecisionUpdate,
    KappaRequest,
    ManualArticleRequest,
    ReviewerDecisionRequest,
    ScreeningCreate,
    ScreeningResponse,
    ScreeningUpdate,
    SeedCheckRequest,
)
from app.services.pdf_processor import PDFProcessor
from app.services.pubmed_client import PubMedClient
from app.services.screening_service import ScreeningService
from app.dependencies import project_access, article_access, study_access, outcome_access

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/{project_id}/batch", dependencies=[Depends(project_access)])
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

    # Durable job record so the run is trackable even across restarts.
    job = Job(project_id=project_id, kind="screening", status="queued",
              total=len(articles), progress=0)
    db.add(job)
    project.status = "screening"
    db.commit()
    db.refresh(job)

    article_ids = [a.id for a in articles]
    settings = get_settings()
    dispatched = "background_task"
    if getattr(settings, "use_celery", False):
        try:
            from app.celery_app import run_batch_screening_task
            run_batch_screening_task.delay(project_id, article_ids, request.batch_size, job.id)
            dispatched = "celery"
        except Exception as e:
            logger.warning(f"Celery dispatch failed, falling back to background task: {e}")
            background_tasks.add_task(_run_batch_screening, project_id, article_ids, request.batch_size, job.id)
    else:
        background_tasks.add_task(_run_batch_screening, project_id, article_ids, request.batch_size, job.id)

    return {
        "message": "Screening started",
        "articles_queued": len(articles),
        "job_id": job.id,
        "dispatched_via": dispatched,
    }


async def _run_batch_screening(
    project_id: int,
    article_ids: List[int],
    batch_size: int,
    job_id: int = None,
):
    """Background task to run batch screening."""
    from app.models.database import get_session_local

    SessionLocal = get_session_local()
    db = SessionLocal()

    def _job(**kw):
        if job_id is None:
            return
        j = db.query(Job).filter(Job.id == job_id).first()
        if j:
            for k, v in kw.items():
                setattr(j, k, v)
            db.commit()

    try:
        _job(status="running")
        project = db.query(Project).filter(Project.id == project_id).first()
        if not project:
            _job(status="failed", error="project not found")
            return

        settings = get_settings()
        screening_service = ScreeningService()

        articles = db.query(Article).filter(Article.id.in_(article_ids)).all()

        # ---- Near-duplicate detection before screening (#4) ----
        # Mark near-duplicates so the same study (e.g. across databases, or preprint +
        # published) isn't screened twice or double-counted downstream.
        if getattr(settings, "screening_dedup", True) and len(articles) > 1:
            try:
                dedup_dicts = [
                    {"id": a.id, "title": a.title, "abstract": a.abstract} for a in articles
                ]
                marked = await screening_service.detect_duplicates(
                    dedup_dicts, threshold=getattr(settings, "screening_dedup_threshold", 0.97)
                )
                dup_ids = {m["id"] for m in marked if m.get("is_duplicate")}
                if dup_ids:
                    for a in articles:
                        if a.id in dup_ids:
                            a.is_duplicate = True
                    db.commit()
                    logger.info(f"Marked {len(dup_ids)} near-duplicate articles (excluded from screening)")
            except Exception as e:
                logger.warning(f"Dedup step failed, continuing without it: {e}")

        # Screen only non-duplicates.
        to_screen = [a for a in articles if not a.is_duplicate]

        # Include the precomputed embedding similarity so the cascade's recall guard
        # can re-check confident excludes of highly-relevant articles.
        article_dicts = [
            {
                "id": a.id,
                "title": a.title,
                "abstract": a.abstract,
                "authors": a.authors,
                "year": a.year,
                "journal": a.journal,
                "similarity_score": a.similarity_score,
            }
            for a in to_screen
        ]

        # One screen_batch call over the whole set: concurrency and the cascade's
        # similarity percentile both work best with the full distribution (#3).
        results = await screening_service.screen_batch(
            article_dicts,
            project.research_question,
            project.inclusion_criteria or [],
            project.exclusion_criteria or [],
            pre_rank=False,  # embeddings already computed at search time
            review_type=getattr(project, 'review_type', 'meta_analysis'),
        )

        # Save results
        for result in results:
            article_id = result.get("id")
            existing = db.query(Screening).filter(Screening.article_id == article_id).first()
            if existing:
                # Update existing (advisory fields only; preserve any human decision)
                existing.ai_decision = result.get("ai_decision")
                existing.ai_confidence = result.get("ai_confidence")
                existing.ai_reasoning = result.get("ai_reasoning")
                existing.ai_study_type = result.get("ai_study_type")
                existing.ai_relevant_criteria = result.get("ai_relevant_criteria")
                existing.ai_red_flags = result.get("ai_red_flags")
                existing.ai_exclusion_reason = result.get("ai_exclusion_reason")
                existing.ai_model = result.get("ai_model")
                existing.has_abstract = result.get("has_abstract", True)
                existing.screening_error = result.get("screening_error", False)
                # Do NOT overwrite a human's final_decision on re-screen.
                if existing.user_decision is None:
                    existing.final_decision = result.get("final_decision")
            else:
                screening = Screening(
                    article_id=article_id,
                    ai_decision=result.get("ai_decision"),
                    ai_confidence=result.get("ai_confidence"),
                    ai_reasoning=result.get("ai_reasoning"),
                    ai_study_type=result.get("ai_study_type"),
                    ai_relevant_criteria=result.get("ai_relevant_criteria"),
                    ai_red_flags=result.get("ai_red_flags"),
                    ai_exclusion_reason=result.get("ai_exclusion_reason"),
                    ai_model=result.get("ai_model"),
                    has_abstract=result.get("has_abstract", True),
                    screening_error=result.get("screening_error", False),
                    final_decision=result.get("final_decision"),
                )
                db.add(screening)

        db.commit()

        # Record token usage for this screening run (cost tracking).
        try:
            from app.utils.usage import record
            record(db, project_id, "screening", screening_service.model, screening_service.usage)
        except Exception as e:
            logger.warning(f"usage recording failed: {e}")

        _job(status="completed", progress=len(article_ids),
             result={"screened": len(results), "usage": screening_service.usage})

    except Exception as e:
        logger.error(f"Error in batch screening: {e}")
        _job(status="failed", error=str(e))
    finally:
        db.close()


@router.post("/{project_id}/seed-check", dependencies=[Depends(project_access)])
async def seed_recall_check(
    project_id: int,
    request: SeedCheckRequest,
    db: Session = Depends(get_db),
):
    """
    Validate the pipeline against known-eligible 'seed' articles (#7).

    For each seed PMID the reviewer knows SHOULD be included, report whether it was
    (a) retrieved by the search and (b) recommended include/maybe by screening. Any seed
    that is not retrieved points to an under-sensitive search; any seed that is excluded
    points to a screening/calibration problem. This gives a per-topic recall estimate.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    details = []
    retrieved = 0
    kept = 0  # retrieved AND screened include/maybe (i.e., survived screening)
    for pmid in request.pmids:
        pmid = str(pmid).strip()
        article = db.query(Article).filter(
            Article.project_id == project_id, Article.pmid == pmid
        ).first()
        if not article:
            details.append({
                "pmid": pmid,
                "retrieved": False,
                "screened": False,
                "ai_decision": None,
                "issue": "NOT RETRIEVED by search (search under-sensitive)",
            })
            continue
        retrieved += 1
        screening = db.query(Screening).filter(Screening.article_id == article.id).first()
        if not screening:
            details.append({
                "pmid": pmid, "retrieved": True, "screened": False,
                "ai_decision": None, "title": article.title,
                "issue": "retrieved but not yet screened",
            })
            continue
        survives = screening.ai_decision in ("include", "maybe")
        if survives:
            kept += 1
        details.append({
            "pmid": pmid,
            "retrieved": True,
            "screened": True,
            "ai_decision": screening.ai_decision,
            "ai_confidence": screening.ai_confidence,
            "ai_model": screening.ai_model,
            "title": article.title,
            "issue": None if survives else "EXCLUDED by screening (potential false exclusion)",
        })

    n = len(request.pmids)
    return {
        "project_id": project_id,
        "seeds_total": n,
        "search_recall": {
            "retrieved": retrieved,
            "missed": n - retrieved,
            "rate": round(retrieved / n, 3) if n else 0,
        },
        "screening_recall": {
            "kept_include_or_maybe": kept,
            "of_retrieved": retrieved,
            "rate": round(kept / retrieved, 3) if retrieved else 0,
        },
        "overall_recall_rate": round(kept / n, 3) if n else 0,
        "details": details,
    }


# ==================== Dual independent human review (Cohen's kappa) ====================


@router.post("/{project_id}/reviewer-decision", dependencies=[Depends(project_access)])
async def submit_reviewer_decision(
    project_id: int,
    request: ReviewerDecisionRequest,
    db: Session = Depends(get_db),
):
    """Record one INDEPENDENT human reviewer's screening decision (for dual review)."""
    article = db.query(Article).filter(
        Article.id == request.article_id, Article.project_id == project_id
    ).first()
    if not article:
        raise HTTPException(status_code=404, detail="Article not found in project")

    existing = db.query(ReviewerDecision).filter(
        ReviewerDecision.article_id == request.article_id,
        ReviewerDecision.reviewer == request.reviewer,
    ).first()
    if existing:
        existing.decision = request.decision
        existing.notes = request.notes
    else:
        db.add(ReviewerDecision(article_id=request.article_id, project_id=project_id,
                                reviewer=request.reviewer, decision=request.decision,
                                notes=request.notes))
    db.commit()
    return {"article_id": request.article_id, "reviewer": request.reviewer, "decision": request.decision}


@router.post("/{project_id}/kappa", dependencies=[Depends(project_access)])
async def reviewer_kappa(project_id: int, request: KappaRequest, db: Session = Depends(get_db)):
    """
    Cohen's kappa between two independent reviewers, over the articles both screened, plus
    the list of disagreements to adjudicate. This is the Cochrane-standard inter-rater metric.
    """
    a_rows = {d.article_id: d.decision for d in db.query(ReviewerDecision).filter(
        ReviewerDecision.project_id == project_id, ReviewerDecision.reviewer == request.reviewer_a).all()}
    b_rows = {d.article_id: d.decision for d in db.query(ReviewerDecision).filter(
        ReviewerDecision.project_id == project_id, ReviewerDecision.reviewer == request.reviewer_b).all()}
    common = set(a_rows) & set(b_rows)
    if not common:
        return {"error": "No articles screened by both reviewers", "overlap": 0}

    # 2x2 counts: (include/exclude) x (include/exclude)
    ii = ie = ei = ee = 0
    conflicts = []
    for aid in common:
        da, db_ = a_rows[aid], b_rows[aid]
        if da == "include" and db_ == "include": ii += 1
        elif da == "include" and db_ == "exclude": ie += 1
        elif da == "exclude" and db_ == "include": ei += 1
        else: ee += 1
        if da != db_:
            art = db.query(Article).filter(Article.id == aid).first()
            conflicts.append({"article_id": aid, "title": art.title if art else None,
                              request.reviewer_a: da, request.reviewer_b: db_})
    n = len(common)
    po = (ii + ee) / n
    p_yes = ((ii + ie) / n) * ((ii + ei) / n)
    p_no = ((ei + ee) / n) * ((ie + ee) / n)
    pe = p_yes + p_no
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    interp = ("almost perfect" if kappa > 0.8 else "substantial" if kappa > 0.6
              else "moderate" if kappa > 0.4 else "fair" if kappa > 0.2 else "slight/poor")
    return {
        "reviewer_a": request.reviewer_a, "reviewer_b": request.reviewer_b,
        "articles_in_common": n, "observed_agreement": round(po, 3),
        "cohens_kappa": round(kappa, 3), "interpretation": interp,
        "confusion": {"both_include": ii, "a_include_b_exclude": ie,
                      "a_exclude_b_include": ei, "both_exclude": ee},
        "conflicts": conflicts,
    }


@router.get("/{project_id}/status", dependencies=[Depends(project_access)])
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

    # Quality signals for the human reviewer
    errors = sum(1 for s in screenings if getattr(s, "screening_error", False))
    no_abstract = sum(1 for s in screenings if getattr(s, "has_abstract", True) is False)
    exclusion_reasons: dict = {}
    for s in screenings:
        if s.ai_decision == "exclude" and getattr(s, "ai_exclusion_reason", None):
            exclusion_reasons[s.ai_exclusion_reason] = exclusion_reasons.get(s.ai_exclusion_reason, 0) + 1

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
        "exclusion_reasons": exclusion_reasons,
        "quality": {
            "screening_errors": errors,
            "no_abstract": no_abstract,
        },
        "user_reviewed": user_reviewed,
        "final_decisions": {
            "include": final_include,
            "exclude": final_exclude,
            "needs_review": needs_review,
        },
    }


@router.get("/{project_id}/articles", response_model=List[ArticleWithScreening], dependencies=[Depends(project_access)])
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


@router.post("/article/{article_id}", dependencies=[Depends(article_access)])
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
        existing.ai_exclusion_reason = result.get("ai_exclusion_reason")
        existing.ai_model = result.get("ai_model")
        existing.has_abstract = result.get("has_abstract", True)
        existing.screening_error = result.get("screening_error", False)
        if existing.user_decision is None:
            existing.final_decision = result.get("final_decision")
        existing.screened_at = datetime.utcnow()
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
            ai_exclusion_reason=result.get("ai_exclusion_reason"),
            ai_model=result.get("ai_model"),
            has_abstract=result.get("has_abstract", True),
            screening_error=result.get("screening_error", False),
            final_decision=result.get("final_decision"),
            screened_at=datetime.utcnow(),
        )
        db.add(screening)
        db.commit()
        db.refresh(screening)
        return screening


# ==================== Manual add / human control ====================


@router.post("/{project_id}/add-article", dependencies=[Depends(project_access)])
async def add_article_manually(
    project_id: int,
    request: ManualArticleRequest,
    db: Session = Depends(get_db),
):
    """
    Manually add an article the search missed — by PMID (fetched from PubMed) or by
    supplying metadata directly. Optionally mark it included at the title/abstract stage.
    The human can add articles at any point in the workflow.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    data = {}
    if request.pmid:
        existing = db.query(Article).filter(
            Article.project_id == project_id, Article.pmid == str(request.pmid)
        ).first()
        if existing:
            raise HTTPException(status_code=400, detail=f"Article with PMID {request.pmid} already in project")
        fetched = await PubMedClient().fetch_details([str(request.pmid)])
        if not fetched:
            raise HTTPException(status_code=404, detail=f"PMID {request.pmid} not found in PubMed")
        data = fetched[0]
    else:
        if not request.title:
            raise HTTPException(status_code=400, detail="Provide a pmid, or at least a title")
        data = {
            "pmid": None, "doi": request.doi, "title": request.title,
            "abstract": request.abstract, "authors": request.authors,
            "journal": request.journal, "year": request.year,
        }

    article = Article(
        project_id=project_id,
        pmid=data.get("pmid"),
        doi=data.get("doi"),
        title=data.get("title") or "Untitled",
        abstract=data.get("abstract"),
        authors=data.get("authors"),
        journal=data.get("journal"),
        year=data.get("year"),
        publication_date=data.get("publication_date"),
        source_database="manual",
        manually_added=True,
    )
    db.add(article)
    db.flush()

    # A manually added article is a human decision to include it at T/A stage.
    if request.mark_included:
        screening = Screening(
            article_id=article.id,
            ai_decision="include",
            ai_confidence=100,
            ai_reasoning="Manually added by reviewer.",
            ai_model="human",
            user_decision="include",
            final_decision="include",
            has_abstract=bool(data.get("abstract")),
            screening_error=False,
            reviewed_at=datetime.utcnow(),
        )
        db.add(screening)
    db.commit()
    db.refresh(article)
    return {
        "article_id": article.id,
        "pmid": article.pmid,
        "title": article.title,
        "manually_added": True,
        "final_decision": "include" if request.mark_included else None,
    }


# ==================== Full-text (second-stage) screening ====================


@router.post("/{project_id}/article/{article_id}/fulltext", dependencies=[Depends(project_access)])
async def upload_fulltext(
    project_id: int,
    article_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a full-text PDF for an article (for the full-text screening stage)."""
    article = db.query(Article).filter(
        Article.id == article_id, Article.project_id == project_id
    ).first()
    if not article:
        raise HTTPException(status_code=404, detail="Article not found in project")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    pdf = PDFProcessor()
    content = await file.read()
    filename, filepath = pdf.save_uploaded_pdf(content, file.filename, project_id)
    text = pdf.extract_text(filepath)

    article.fulltext_filename = filename
    article.fulltext_path = filepath
    article.full_text = text
    db.commit()
    return {
        "article_id": article.id,
        "fulltext_filename": filename,
        "characters_extracted": len(text or ""),
        "message": "Full text stored. Run POST /{project_id}/fulltext-screen to screen it.",
    }


@router.post("/{project_id}/fulltext-screen", dependencies=[Depends(project_access)])
async def run_fulltext_screening(
    project_id: int,
    article_id: Optional[int] = None,
    db: Session = Depends(get_db),
):
    """
    Run AI full-text eligibility screening on articles that have a full text uploaded
    (defaults to all uploaded-but-not-yet-full-text-screened; or a single article_id).
    Advisory: sets ft_decision; the human can override with the fulltext-decision endpoint.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    q = db.query(Article, Screening).join(Screening, Screening.article_id == Article.id).filter(
        Article.project_id == project_id, Article.full_text.isnot(None)
    )
    if article_id is not None:
        q = q.filter(Article.id == article_id)
    else:
        q = q.filter(Screening.ft_decision.is_(None))
    rows = q.all()
    if not rows:
        return {"message": "No articles with uploaded full text to screen", "count": 0}

    service = ScreeningService()
    criteria_text = service._build_criteria_text(
        project.research_question,
        project.inclusion_criteria or [],
        project.exclusion_criteria or [],
        getattr(project, "review_type", "meta_analysis"),
    )

    sem = asyncio.Semaphore(service.concurrency)

    async def _one(article):
        async with sem:
            return await service.screen_fulltext(
                {"title": article.title, "year": article.year, "journal": article.journal,
                 "full_text": article.full_text},
                project.research_question, [], [], criteria_text=criteria_text,
            )

    results = await asyncio.gather(*[_one(a) for a, _ in rows])
    for (article, screening), res in zip(rows, results):
        screening.ft_decision = res.get("ft_decision")
        screening.ft_confidence = res.get("ft_confidence")
        screening.ft_reasoning = res.get("ft_reasoning")
        screening.ft_exclusion_reason = res.get("ft_exclusion_reason")
        screening.ft_model = res.get("ft_model")
        screening.ft_screened_at = datetime.utcnow()
        # Advisory: leave ft_final_decision for the human unless already set by them.
        if screening.user_ft_decision is None:
            screening.ft_final_decision = None
    db.commit()

    inc = sum(1 for r in results if r.get("ft_decision") == "include")
    exc = sum(1 for r in results if r.get("ft_decision") == "exclude")
    mb = sum(1 for r in results if r.get("ft_decision") == "maybe")
    return {"screened": len(results), "ft_include": inc, "ft_exclude": exc, "ft_maybe": mb}


@router.put("/{project_id}/article/{article_id}/fulltext-decision", dependencies=[Depends(project_access)])
async def override_fulltext_decision(
    project_id: int,
    article_id: int,
    update: FullTextDecisionUpdate,
    db: Session = Depends(get_db),
):
    """Human override / confirmation at the full-text stage (final say)."""
    screening = db.query(Screening).join(Article).filter(
        Article.project_id == project_id, Screening.article_id == article_id
    ).first()
    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found")
    screening.user_ft_decision = update.user_decision
    screening.ft_final_decision = update.user_decision
    if update.notes:
        screening.user_notes = (screening.user_notes or "") + f"\n[full-text] {update.notes}"
    screening.reviewed_at = datetime.utcnow()
    db.commit()
    return {"article_id": article_id, "ft_final_decision": screening.ft_final_decision}


@router.get("/{project_id}/fulltext-status", dependencies=[Depends(project_access)])
async def fulltext_status(project_id: int, db: Session = Depends(get_db)):
    """Progress of the full-text screening stage."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Articles that passed title/abstract (human-confirmed include) are the FT candidates.
    ta_included = db.query(Article).join(Screening).filter(
        Article.project_id == project_id, Screening.final_decision == "include"
    ).all()
    ids = [a.id for a in ta_included]
    with_fulltext = sum(1 for a in ta_included if a.full_text)
    scr = db.query(Screening).filter(
        Screening.article_id.in_(ids), Screening.ft_decision.isnot(None)
    ).all() if ids else []
    ft_final_include = db.query(Screening).filter(
        Screening.article_id.in_(ids), Screening.ft_final_decision == "include"
    ).count() if ids else 0

    return {
        "project_id": project_id,
        "ta_included": len(ta_included),
        "fulltext_uploaded": with_fulltext,
        "fulltext_missing": len(ta_included) - with_fulltext,
        "ai_ft_screened": len(scr),
        "ai_ft_decisions": {
            "include": sum(1 for s in scr if s.ft_decision == "include"),
            "exclude": sum(1 for s in scr if s.ft_decision == "exclude"),
            "maybe": sum(1 for s in scr if s.ft_decision == "maybe"),
        },
        "human_confirmed_ft_include": ft_final_include,
    }


# ==================== Exclude audit (measured recall, step 4) ====================


@router.post("/{project_id}/audit-excludes", dependencies=[Depends(project_access)])
async def audit_excludes(
    project_id: int,
    request: ExcludeAuditRequest,
    db: Session = Depends(get_db),
):
    """
    Estimate the false-exclusion rate by re-screening a random sample of excluded
    articles with the STRONG model. Any that flip to include/maybe are potential false
    exclusions. Returns the rate with a 95% Wilson confidence interval.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    excluded = db.query(Article, Screening).join(Screening, Screening.article_id == Article.id).filter(
        Article.project_id == project_id,
        Screening.ai_decision == "exclude",
        Article.is_duplicate == False,  # noqa: E712
    ).all()
    if not excluded:
        return {"message": "No excluded articles to audit", "sampled": 0}

    n = min(request.sample_size, len(excluded))
    sample = random.sample(excluded, n)

    service = ScreeningService()
    criteria_text = service._build_criteria_text(
        project.research_question,
        project.inclusion_criteria or [],
        project.exclusion_criteria or [],
        getattr(project, "review_type", "meta_analysis"),
    )
    sem = asyncio.Semaphore(service.concurrency)

    async def _recheck(article):
        async with sem:
            return await service.screen_article(
                {"title": article.title, "abstract": article.abstract, "authors": article.authors,
                 "year": article.year, "journal": article.journal},
                "", [], [], criteria_text=criteria_text, model=service.escalation_model,
            )

    results = await asyncio.gather(*[_recheck(a) for a, _ in sample])
    disagreements = [
        {"pmid": a.pmid, "title": a.title, "strong_model_decision": r["ai_decision"],
         "confidence": r["ai_confidence"]}
        for (a, _), r in zip(sample, results)
        if r["ai_decision"] in ("include", "maybe")
    ]

    k = len(disagreements)
    p = k / n
    # Wilson 95% CI
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    lo, hi = max(0.0, center - half), min(1.0, center + half)

    total_excluded = len(excluded)
    return {
        "project_id": project_id,
        "total_excluded": total_excluded,
        "sampled": n,
        "flipped_to_include_or_maybe": k,
        "estimated_false_exclusion_rate": round(p, 4),
        "wilson_95ci": [round(lo, 4), round(hi, 4)],
        "projected_missed_excludes": round(p * total_excluded, 1),
        "disagreements": disagreements,
    }


@router.put("/article/{article_id}", response_model=ScreeningResponse, dependencies=[Depends(article_access)])
async def update_screening(
    article_id: int,
    update: ScreeningUpdate,
    db: Session = Depends(get_db),
):
    """Update screening decision (user override)."""
    screening = db.query(Screening).filter(
        Screening.article_id == article_id
    ).first()

    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found")

    screening.user_decision = update.user_decision
    screening.user_notes = update.user_notes
    screening.final_decision = update.user_decision  # User overrides AI
    screening.reviewed_at = datetime.utcnow()

    db.commit()
    db.refresh(screening)

    return screening


@router.post("/article/{article_id}/confirm", dependencies=[Depends(article_access)])
async def confirm_ai_decision(
    article_id: int,
    db: Session = Depends(get_db),
):
    """Confirm the AI screening decision."""
    screening = db.query(Screening).filter(
        Screening.article_id == article_id
    ).first()

    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found")

    # Confirm AI decision
    screening.user_decision = screening.ai_decision
    screening.final_decision = screening.ai_decision
    screening.reviewed_at = datetime.utcnow()

    db.commit()

    return {"message": "Decision confirmed", "final_decision": screening.final_decision}


@router.post("/{project_id}/bulk-confirm", dependencies=[Depends(project_access)])
async def bulk_confirm_decisions(
    project_id: int,
    decision_type: str = "include",
    min_confidence: int = 70,
    db: Session = Depends(get_db),
):
    """
    Bulk confirm AI decisions meeting criteria.

    Args:
        decision_type: Which AI decisions to confirm (include/exclude)
        min_confidence: Minimum confidence threshold
    """
    screenings = db.query(Screening).join(Article).filter(
        Article.project_id == project_id,
        Screening.ai_decision == decision_type,
        Screening.ai_confidence >= min_confidence,
        Screening.final_decision.is_(None),
    ).all()

    confirmed = 0
    for screening in screenings:
        screening.user_decision = screening.ai_decision
        screening.final_decision = screening.ai_decision
        screening.reviewed_at = datetime.utcnow()
        confirmed += 1

    db.commit()

    return {
        "confirmed": confirmed,
        "decision_type": decision_type,
        "min_confidence": min_confidence,
    }
