"""
Study management API endpoints.
"""

import logging
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.models.database import Article, Outcome, Project, Screening, Study, get_db
from app.models.schemas import (
    ConfirmInclusionRequest,
    OutcomeCreate,
    OutcomeResponse,
    OutcomeUpdate,
    StudyCreate,
    StudyResponse,
    StudyUpdate,
    VisionExtractionRequest,
    VisionExtractionResponse,
)
from app.services.data_extractor import DataExtractor
from app.services.pdf_processor import PDFProcessor
from app.services.vision_pdf_extractor import VisionPDFExtractor
from app.dependencies import project_access, article_access, study_access, outcome_access

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/study/{study_id}/pdf", dependencies=[Depends(study_access)])
async def get_study_pdf(study_id: int, db: Session = Depends(get_db)):
    """Serve the study's uploaded PDF (for the extraction viewer)."""
    study = db.query(Study).filter(Study.id == study_id).first()
    path = study.pdf_path if study else None
    if not path:
        # fall back to the article's uploaded full-text PDF
        if study and study.article_id:
            article = db.query(Article).filter(Article.id == study.article_id).first()
            path = article.fulltext_path if article else None
    if not path:
        raise HTTPException(status_code=404, detail="No PDF for this study")
    import os
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="PDF file missing on disk")
    return FileResponse(path, media_type="application/pdf")


@router.get("/study/{study_id}/extraction-view", dependencies=[Depends(study_access)])
async def get_extraction_view(study_id: int, db: Session = Depends(get_db)):
    """Study + extracted outcomes with provenance, for the extraction viewer UI."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")
    outcomes = db.query(Outcome).filter(Outcome.study_id == study_id).all()
    return {
        "study": {
            "id": study.id, "first_author": study.first_author, "year": study.year,
            "journal": study.journal, "study_design": study.study_design,
            "total_n": study.total_n, "intervention_n": study.intervention_n,
            "control_n": study.control_n, "intervention_name": study.intervention_name,
            "comparator_details": study.comparator_details,
            "has_pdf": bool(study.pdf_path),
            "extraction_verified": study.extraction_verified,
        },
        "outcomes": [
            {
                "id": o.id, "name": o.name, "name_standardized": o.name_standardized,
                "timepoint": o.timepoint, "result_type": o.result_type,
                "intervention_events": o.intervention_events, "intervention_total": o.intervention_total,
                "control_events": o.control_events, "control_total": o.control_total,
                "intervention_mean": o.intervention_mean, "intervention_sd": o.intervention_sd,
                "control_mean": o.control_mean, "control_sd": o.control_sd,
                "odds_ratio": o.odds_ratio, "risk_ratio": o.risk_ratio, "hazard_ratio": o.hazard_ratio,
                "p_value": o.p_value, "events_derived": o.events_derived,
                "needs_verification": o.needs_verification, "discrepancy_note": o.discrepancy_note,
                "source_type": o.source_type, "source_location": o.source_location,
                "source_quote": o.source_quote,
            }
            for o in outcomes
        ],
    }


# ==================== Final inclusion confirmation (gate to extraction) ====================


@router.get("/{project_id}/inclusion-candidates", dependencies=[Depends(project_access)])
async def get_inclusion_candidates(project_id: int, db: Session = Depends(get_db)):
    """
    Articles eligible for FINAL inclusion, for the human to confirm before extraction.

    A candidate is any article that survived title/abstract screening (final_decision =
    include) or full-text screening (ft_final_decision = include), or was manually added.
    Shows each one's title/abstract decision, full-text decision, whether a PDF is present,
    and whether it is already confirmed — so the reviewer can lock the final set.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    rows = db.query(Article, Screening).join(Screening, Screening.article_id == Article.id).filter(
        Article.project_id == project_id,
        (Screening.final_decision == "include")
        | (Screening.ft_final_decision == "include")
        | (Article.manually_added == True),  # noqa: E712
    ).all()

    candidates = []
    for a, s in rows:
        candidates.append({
            "article_id": a.id,
            "pmid": a.pmid,
            "title": a.title,
            "year": a.year,
            "journal": a.journal,
            "manually_added": bool(a.manually_added),
            "ta_decision": s.final_decision,
            "ft_decision": s.ft_final_decision or s.ft_decision,
            "has_fulltext": bool(a.full_text),
            "confirmed_for_analysis": bool(s.confirmed_for_analysis),
        })
    confirmed = sum(1 for c in candidates if c["confirmed_for_analysis"])
    return {
        "project_id": project_id,
        "candidate_count": len(candidates),
        "confirmed_count": confirmed,
        "candidates": candidates,
    }


@router.post("/{project_id}/confirm-inclusion", dependencies=[Depends(project_access)])
async def confirm_inclusion(
    project_id: int,
    request: ConfirmInclusionRequest,
    db: Session = Depends(get_db),
):
    """
    Confirm the FINAL analysis set. This is the explicit human gate between screening and
    extraction: only confirmed articles get a Study record and can be extracted. Re-callable
    to adjust the set (articles not in the list are un-confirmed and their empty Study removed).
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    requested = set(request.article_ids)
    articles = db.query(Article).filter(
        Article.project_id == project_id, Article.id.in_(requested)
    ).all()
    found_ids = {a.id for a in articles}
    missing = requested - found_ids
    if missing:
        raise HTTPException(status_code=400, detail=f"Article ids not in project: {sorted(missing)}")

    now = datetime.utcnow()
    confirmed, created = 0, 0
    # Confirm the requested set; create a Study for each if not present.
    for a in articles:
        screening = db.query(Screening).filter(Screening.article_id == a.id).first()
        if not screening:
            screening = Screening(article_id=a.id, ai_decision="include", final_decision="include")
            db.add(screening)
        screening.confirmed_for_analysis = True
        screening.confirmed_at = now
        confirmed += 1
        study = db.query(Study).filter(
            Study.project_id == project_id, Study.article_id == a.id
        ).first()
        if not study:
            db.add(Study(
                project_id=project_id, article_id=a.id,
                first_author=a.authors[0] if a.authors else None,
                year=a.year, journal=a.journal,
                pdf_text=a.full_text,  # carry over any uploaded full text for extraction
            ))
            created += 1

    # Un-confirm anything previously confirmed but not in the new set (and drop its empty study).
    prev = db.query(Screening).join(Article).filter(
        Article.project_id == project_id,
        Screening.confirmed_for_analysis == True,  # noqa: E712
        ~Screening.article_id.in_(requested),
    ).all()
    removed = 0
    for s in prev:
        s.confirmed_for_analysis = False
        s.confirmed_at = None
        study = db.query(Study).filter(
            Study.project_id == project_id, Study.article_id == s.article_id
        ).first()
        # Only remove studies that have not been extracted (no outcomes yet).
        if study and not study.outcomes:
            db.delete(study)
            removed += 1

    project.status = "extraction"
    db.commit()
    return {
        "project_id": project_id,
        "confirmed": confirmed,
        "studies_created": created,
        "unconfirmed_removed": removed,
        "status": project.status,
    }


@router.post("/{project_id}/upload-pdf", dependencies=[Depends(project_access)])
async def upload_pdf(
    project_id: int,
    article_id: Optional[int] = None,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a PDF for data extraction.

    Args:
        project_id: Project ID
        article_id: Optional article ID to link the study to
        file: PDF file
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    # Save PDF
    pdf_processor = PDFProcessor()
    content = await file.read()
    filename, filepath = pdf_processor.save_uploaded_pdf(content, file.filename, project_id)

    # Create study record
    study = Study(
        project_id=project_id,
        article_id=article_id,
        pdf_filename=filename,
        pdf_path=filepath,
    )
    db.add(study)
    db.commit()
    db.refresh(study)

    return {
        "study_id": study.id,
        "filename": filename,
        "message": "PDF uploaded successfully. Use /studies/{study_id}/extract to extract data.",
    }


@router.post("/{study_id}/extract", dependencies=[Depends(study_access)])
async def extract_study_data(
    study_id: int,
    use_ocr: bool = False,
    db: Session = Depends(get_db),
):
    """
    Extract data from study PDF using Claude AI.

    Args:
        study_id: Study ID
        use_ocr: Whether to use OCR for image-based pages
    """
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    # Extraction gate: the article must be human-confirmed for the analysis first.
    screening = db.query(Screening).filter(Screening.article_id == study.article_id).first()
    if not (screening and screening.confirmed_for_analysis):
        raise HTTPException(
            status_code=400,
            detail="Article not confirmed for analysis. Confirm inclusion via "
                   "POST /studies/{project_id}/confirm-inclusion before extracting.",
        )

    # Extract from the PDF if present; otherwise from already-stored full text
    # (e.g. the PDF uploaded at the full-text screening stage). Dual-extraction
    # reconciliation flags outcomes whose numbers disagree between two passes.
    from app.config import get_settings as _gs
    dual = getattr(_gs(), "dual_extraction", True)
    extractor = DataExtractor()
    text = None
    if study.pdf_path:
        study.pdf_text = PDFProcessor().extract_text(study.pdf_path)
        text = study.pdf_text
    elif study.pdf_text:
        text = study.pdf_text
    else:
        raise HTTPException(
            status_code=400,
            detail="No PDF or full text for this study. Upload a full-text PDF first.",
        )
    extracted = (await extractor.extract_reconciled(text)) if dual else (await extractor.extract_from_text(text))

    # Map to study fields
    study_data = extractor.map_extraction_to_study(extracted)

    # Update study
    for key, value in study_data.items():
        if value is not None:
            setattr(study, key, value)

    # Re-extraction replaces prior outcomes (idempotent), so re-running doesn't duplicate.
    db.query(Outcome).filter(Outcome.study_id == study_id).delete()

    outcomes_data = extractor.map_outcomes_to_model(
        extracted.get('outcomes', []),
        study_id,
    )

    for outcome_data in outcomes_data:
        outcome = Outcome(**outcome_data)
        db.add(outcome)

    db.commit()
    db.refresh(study)

    try:
        from app.utils.usage import record
        record(db, study.project_id, "extraction", extractor.model, extractor.usage)
    except Exception as e:
        logger.warning(f"usage recording failed: {e}")

    flagged = sum(1 for o in outcomes_data if o.get("needs_verification"))
    return {
        "study_id": study.id,
        "extraction_complete": True,
        "outcomes_extracted": len(outcomes_data),
        "outcomes_need_verification": flagged,
        "dual_extraction": dual,
        "extraction_notes": extracted.get('extraction_notes'),
    }


@router.get("/{project_id}/verification-queue", dependencies=[Depends(project_access)])
async def get_verification_queue(project_id: int, db: Session = Depends(get_db)):
    """Extracted outcomes flagged by dual-extraction disagreement, for human verification."""
    rows = db.query(Outcome, Study).join(Study, Outcome.study_id == Study.id).filter(
        Study.project_id == project_id, Outcome.needs_verification == True  # noqa: E712
    ).all()
    return {
        "project_id": project_id,
        "count": len(rows),
        "items": [{
            "outcome_id": o.id, "study_id": s.id, "study": f"{s.first_author or '?'} {s.year or ''}".strip(),
            "outcome": o.name_standardized or o.name, "timepoint": o.timepoint,
            "intervention": f"{o.intervention_events}/{o.intervention_total}" if o.result_type == "binary"
                            else f"{o.intervention_mean}±{o.intervention_sd}",
            "control": f"{o.control_events}/{o.control_total}" if o.result_type == "binary"
                       else f"{o.control_mean}±{o.control_sd}",
            "discrepancy_note": o.discrepancy_note, "source_location": o.source_location,
        } for o, s in rows],
    }


@router.get("/{project_id}", response_model=List[StudyResponse], dependencies=[Depends(project_access)])
async def list_studies(
    project_id: int,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
):
    """List all studies for a project."""
    studies = db.query(Study).filter(
        Study.project_id == project_id
    ).offset(skip).limit(limit).all()

    return studies


@router.get("/study/{study_id}", response_model=StudyResponse, dependencies=[Depends(study_access)])
async def get_study(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Get a specific study."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    return study


@router.put("/study/{study_id}", response_model=StudyResponse, dependencies=[Depends(study_access)])
async def update_study(
    study_id: int,
    update: StudyUpdate,
    db: Session = Depends(get_db),
):
    """Update study data (for manual corrections)."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    update_data = update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(study, key, value)

    db.commit()
    db.refresh(study)

    return study


@router.delete("/study/{study_id}", dependencies=[Depends(study_access)])
async def delete_study(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Delete a study."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    db.delete(study)
    db.commit()

    return {"message": "Study deleted"}


@router.post("/study/{study_id}/verify", dependencies=[Depends(study_access)])
async def verify_study(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Mark study extraction as verified."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    study.extraction_verified = True
    db.commit()

    return {"message": "Study verified"}


# Outcome endpoints

@router.post("/study/{study_id}/outcomes", response_model=OutcomeResponse, dependencies=[Depends(study_access)])
async def add_outcome(
    study_id: int,
    outcome: OutcomeCreate,
    db: Session = Depends(get_db),
):
    """Add an outcome to a study."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    db_outcome = Outcome(
        study_id=study_id,
        **outcome.model_dump(exclude={'study_id'}),
    )
    db.add(db_outcome)
    db.commit()
    db.refresh(db_outcome)

    return db_outcome


@router.get("/study/{study_id}/outcomes", response_model=List[OutcomeResponse], dependencies=[Depends(study_access)])
async def get_study_outcomes(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Get all outcomes for a study."""
    outcomes = db.query(Outcome).filter(Outcome.study_id == study_id).all()
    return outcomes


@router.put("/outcome/{outcome_id}", response_model=OutcomeResponse, dependencies=[Depends(outcome_access)])
async def update_outcome(
    outcome_id: int,
    update: OutcomeUpdate,
    db: Session = Depends(get_db),
):
    """Update an outcome."""
    outcome = db.query(Outcome).filter(Outcome.id == outcome_id).first()
    if not outcome:
        raise HTTPException(status_code=404, detail="Outcome not found")

    update_data = update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(outcome, key, value)

    db.commit()
    db.refresh(outcome)

    return outcome


@router.delete("/outcome/{outcome_id}", dependencies=[Depends(outcome_access)])
async def delete_outcome(
    outcome_id: int,
    db: Session = Depends(get_db),
):
    """Delete an outcome."""
    outcome = db.query(Outcome).filter(Outcome.id == outcome_id).first()
    if not outcome:
        raise HTTPException(status_code=404, detail="Outcome not found")

    db.delete(outcome)
    db.commit()

    return {"message": "Outcome deleted"}


@router.post("/{project_id}/create-from-included", dependencies=[Depends(project_access)])
async def create_studies_from_included_articles(
    project_id: int,
    db: Session = Depends(get_db),
):
    """
    Create study records from all included articles.
    This creates empty studies that need PDFs uploaded.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Get included articles without studies
    included_articles = db.query(Article).join(Screening).filter(
        Article.project_id == project_id,
        Screening.final_decision == "include",
    ).all()

    # Check which articles already have studies
    existing_article_ids = set(
        s.article_id for s in db.query(Study).filter(
            Study.project_id == project_id,
            Study.article_id.isnot(None),
        ).all()
    )

    created = 0
    for article in included_articles:
        if article.id not in existing_article_ids:
            study = Study(
                project_id=project_id,
                article_id=article.id,
                first_author=article.authors[0] if article.authors else None,
                year=article.year,
                journal=article.journal,
            )
            db.add(study)
            created += 1

    db.commit()

    # Update project status
    project.status = "extracting"
    db.commit()

    return {
        "studies_created": created,
        "total_included": len(included_articles),
    }


@router.get("/{project_id}/outcome-summary", dependencies=[Depends(project_access)])
async def get_outcome_summary(
    project_id: int,
    db: Session = Depends(get_db),
):
    """Get summary of all outcomes across studies in a project."""
    studies = db.query(Study).filter(Study.project_id == project_id).all()

    outcome_counts = {}
    for study in studies:
        for outcome in study.outcomes:
            name = outcome.name_standardized or outcome.name
            result_type = outcome.result_type

            key = (name, result_type)
            if key not in outcome_counts:
                outcome_counts[key] = {
                    "name": name,
                    "result_type": result_type,
                    "count": 0,
                    "study_ids": [],
                }
            outcome_counts[key]["count"] += 1
            outcome_counts[key]["study_ids"].append(study.id)

    return list(outcome_counts.values())


# ============== Vision-Based Extraction Endpoints ==============


@router.post("/{study_id}/extract-vision", response_model=VisionExtractionResponse, dependencies=[Depends(study_access)])
async def extract_with_vision(
    study_id: int,
    request: VisionExtractionRequest,
    db: Session = Depends(get_db),
):
    """
    Extract data from study PDF using Claude Vision API.

    This uses multi-pass extraction for maximum accuracy:
    - Pass 1: Document overview (metadata, design, population)
    - Pass 2: Outcomes and results
    - Pass 3: Risk of bias indicators
    - Pass 4: Table extraction
    - Pass 5: Verification

    Args:
        study_id: Study ID
        request: Extraction configuration
    """
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    if not study.pdf_path:
        raise HTTPException(status_code=400, detail="No PDF associated with this study")

    try:
        # Use Vision extractor
        extractor = VisionPDFExtractor()
        extracted = await extractor.extract_with_vision(
            study.pdf_path,
            request.extraction_type
        )

        # Map extracted data to study fields
        if "metadata" in extracted:
            metadata = extracted["metadata"]
            study.first_author = metadata.get("first_author") or study.first_author
            study.year = metadata.get("year") or study.year
            study.journal = metadata.get("journal") or study.journal
            study.registration_id = metadata.get("registration_id") or study.registration_id

        if "design" in extracted:
            design = extracted["design"]
            study.study_design = design.get("type") or study.study_design
            study.country = design.get("countries") or study.country

        if "population" in extracted:
            population = extracted["population"]
            study.total_n = population.get("total_n") or study.total_n
            study.intervention_n = population.get("intervention_n") or study.intervention_n
            study.control_n = population.get("control_n") or study.control_n
            study.mean_age = population.get("mean_age") or study.mean_age
            study.percent_female = population.get("percent_female") or study.percent_female

        if "intervention" in extracted:
            intervention = extracted["intervention"]
            study.intervention_name = intervention.get("name") or study.intervention_name
            study.intervention_dose = intervention.get("dose") or study.intervention_dose
            study.intervention_duration = intervention.get("duration") or study.intervention_duration

        if "comparator" in extracted:
            comparator = extracted["comparator"]
            study.comparator_type = comparator.get("type") or study.comparator_type
            study.comparator_details = comparator.get("details") or study.comparator_details

        # Map Risk of Bias
        if "risk_of_bias" in extracted:
            rob = extracted["risk_of_bias"]
            study.rob_randomization = rob.get("randomization", {}).get("judgment")
            study.rob_deviations = rob.get("deviations", {}).get("judgment")
            study.rob_missing_data = rob.get("missing_data", {}).get("judgment")
            study.rob_measurement = rob.get("measurement", {}).get("judgment")
            study.rob_selection = rob.get("selection", {}).get("judgment")
            study.rob_overall = extracted.get("overall_rob")

        # Create outcomes from extraction
        outcomes_extracted = 0
        for outcome_data in extracted.get("outcomes", []):
            outcome = Outcome(
                study_id=study_id,
                name=outcome_data.get("name", "Unknown"),
                name_standardized=outcome_data.get("name"),
                definition=outcome_data.get("definition"),
                timepoint=outcome_data.get("timepoint"),
                result_type=outcome_data.get("result_type", "continuous"),
            )

            # Set result-specific fields
            if outcome_data.get("result_type") == "binary":
                intervention_result = outcome_data.get("intervention_result", {})
                control_result = outcome_data.get("control_result", {})

                outcome.intervention_events = intervention_result.get("events")
                outcome.intervention_total = intervention_result.get("total")
                outcome.control_events = control_result.get("events")
                outcome.control_total = control_result.get("total")

                effect = outcome_data.get("effect_estimate", {})
                if effect.get("measure") == "OR":
                    outcome.odds_ratio = effect.get("value")
                    outcome.odds_ratio_ci_lower = effect.get("ci_lower")
                    outcome.odds_ratio_ci_upper = effect.get("ci_upper")
                elif effect.get("measure") == "RR":
                    outcome.risk_ratio = effect.get("value")
                    outcome.risk_ratio_ci_lower = effect.get("ci_lower")
                    outcome.risk_ratio_ci_upper = effect.get("ci_upper")

            elif outcome_data.get("result_type") == "continuous":
                intervention_result = outcome_data.get("intervention_result", {})
                control_result = outcome_data.get("control_result", {})

                outcome.intervention_mean = intervention_result.get("mean")
                outcome.intervention_sd = intervention_result.get("sd")
                outcome.intervention_n = intervention_result.get("n")
                outcome.control_mean = control_result.get("mean")
                outcome.control_sd = control_result.get("sd")
                outcome.control_n = control_result.get("n")

                effect = outcome_data.get("effect_estimate", {})
                outcome.mean_difference = effect.get("value")
                outcome.mean_difference_ci_lower = effect.get("ci_lower")
                outcome.mean_difference_ci_upper = effect.get("ci_upper")

            elif outcome_data.get("result_type") == "time_to_event":
                effect = outcome_data.get("effect_estimate", {})
                outcome.hazard_ratio = effect.get("value")
                outcome.hazard_ratio_ci_lower = effect.get("ci_lower")
                outcome.hazard_ratio_ci_upper = effect.get("ci_upper")

            outcome.p_value = outcome_data.get("p_value")

            db.add(outcome)
            outcomes_extracted += 1

        db.commit()
        db.refresh(study)

        # Get verification info
        verification = extracted.get("verification", {})

        return VisionExtractionResponse(
            study_id=study_id,
            extraction_complete=True,
            outcomes_extracted=outcomes_extracted,
            tables_extracted=len(extracted.get("tables", [])),
            verification={
                "confidence_score": verification.get("confidence_score", 0),
                "verified_fields": verification.get("verified_count", 0),
                "needs_review": verification.get("needs_review", []),
            },
            extraction_notes=extracted.get("extraction_notes"),
        )

    except Exception as e:
        logger.error(f"Vision extraction failed for study {study_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Vision extraction failed: {str(e)}"
        )


@router.get("/{study_id}/extraction-verification", dependencies=[Depends(study_access)])
async def get_extraction_verification(
    study_id: int,
    db: Session = Depends(get_db),
):
    """
    Get verification status for study extraction.

    Shows which fields need human review.
    """
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    # Check which fields are populated
    fields_status = {
        "metadata": {
            "first_author": bool(study.first_author),
            "year": bool(study.year),
            "journal": bool(study.journal),
        },
        "population": {
            "total_n": bool(study.total_n),
            "intervention_n": bool(study.intervention_n),
            "control_n": bool(study.control_n),
        },
        "intervention": {
            "name": bool(study.intervention_name),
            "dose": bool(study.intervention_dose),
        },
        "risk_of_bias": {
            "randomization": bool(study.rob_randomization),
            "deviations": bool(study.rob_deviations),
            "missing_data": bool(study.rob_missing_data),
            "measurement": bool(study.rob_measurement),
            "selection": bool(study.rob_selection),
            "overall": bool(study.rob_overall),
        },
        "outcomes": {
            "count": len(study.outcomes),
            "all_have_results": all(
                o.intervention_mean or o.intervention_events or o.hazard_ratio
                for o in study.outcomes
            ) if study.outcomes else False,
        },
    }

    # Calculate completeness score
    total_fields = 0
    filled_fields = 0
    for category, fields in fields_status.items():
        for field, value in fields.items():
            if isinstance(value, bool):
                total_fields += 1
                if value:
                    filled_fields += 1

    completeness = filled_fields / total_fields if total_fields > 0 else 0

    return {
        "study_id": study_id,
        "extraction_verified": study.extraction_verified,
        "fields_status": fields_status,
        "completeness_score": round(completeness, 2),
        "needs_review": [
            f"{cat}.{field}"
            for cat, fields in fields_status.items()
            for field, value in fields.items()
            if isinstance(value, bool) and not value
        ],
    }


@router.post("/{study_id}/human-verify", dependencies=[Depends(study_access)])
async def submit_human_verification(
    study_id: int,
    corrections: StudyUpdate,
    verified: bool = True,
    db: Session = Depends(get_db),
):
    """
    Submit human verification/corrections for extracted data.

    This endpoint allows reviewers to:
    - Confirm AI extraction is correct
    - Make corrections to extracted fields
    - Mark extraction as verified
    """
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    # Apply corrections
    update_data = corrections.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(study, key, value)

    # Mark as verified
    study.extraction_verified = verified

    db.commit()
    db.refresh(study)

    return {
        "study_id": study_id,
        "extraction_verified": study.extraction_verified,
        "corrections_applied": list(update_data.keys()),
        "message": "Study extraction verified and updated",
    }
