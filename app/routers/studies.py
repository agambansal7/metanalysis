"""
Study management API endpoints.
"""

import hashlib
import logging
from typing import List, Optional

import fitz
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import (
    Article,
    EvidenceSource,
    Outcome,
    Project,
    Screening,
    Study,
    get_db,
)
from app.models.schemas import (
    OutcomeCreate,
    OutcomeResponse,
    OutcomeUpdate,
    StudyCreate,
    StudyResponse,
    StudyUpdate,
    ExtractionVerificationCreate,
    VisionExtractionRequest,
    VisionExtractionResponse,
)
from app.services.data_extractor import DataExtractor
from app.services.pdf_processor import PDFProcessor
from app.services.vision_pdf_extractor import VisionPDFExtractor
from app.security import Principal, require_api_key
from app.services.governance import append_audit_event
from app.routers.governance import submit_extraction_verification

logger = logging.getLogger(__name__)

router = APIRouter()


async def _read_validated_pdf(file: UploadFile) -> tuple[bytes, str]:
    """Read an upload with a hard cap, then validate its actual PDF structure."""
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Filename must use the .pdf extension")

    if file.content_type and file.content_type not in {
        "application/pdf",
        "application/octet-stream",
    }:
        raise HTTPException(status_code=415, detail="Upload content type must be application/pdf")

    max_bytes = get_settings().max_upload_bytes
    chunks: list[bytes] = []
    size = 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the configured {max_bytes}-byte upload limit",
            )
        chunks.append(chunk)

    content = b"".join(chunks)
    if not content or b"%PDF-" not in content[:1024]:
        raise HTTPException(status_code=415, detail="Upload does not contain a valid PDF header")

    try:
        document = fitz.open(stream=content, filetype="pdf")
        try:
            if document.needs_pass:
                raise HTTPException(status_code=422, detail="Encrypted PDFs are not supported")
            if document.page_count < 1:
                raise HTTPException(status_code=422, detail="PDF contains no pages")
        finally:
            document.close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="PDF structure is invalid or corrupted") from exc

    return content, hashlib.sha256(content).hexdigest()


@router.post("/{project_id}/upload-pdf")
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

    if article_id is not None:
        article = db.query(Article).filter(
            Article.id == article_id,
            Article.project_id == project_id,
        ).first()
        if not article:
            raise HTTPException(status_code=404, detail="Article not found in this project")

    # Validate before persisting any data or file.
    pdf_processor = PDFProcessor()
    content, pdf_sha256 = await _read_validated_pdf(file)
    filename, filepath = pdf_processor.save_uploaded_pdf(
        content, file.filename or "upload.pdf", project_id
    )

    # Create study record
    study = Study(
        project_id=project_id,
        article_id=article_id,
        pdf_filename=filename,
        pdf_path=filepath,
        pdf_sha256=pdf_sha256,
    )
    db.add(study)
    db.commit()
    db.refresh(study)

    return {
        "study_id": study.id,
        "filename": filename,
        "sha256": pdf_sha256,
        "message": "PDF uploaded successfully. Use /studies/{study_id}/extract to extract data.",
    }


@router.post("/{study_id}/extract")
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

    if not study.pdf_path:
        raise HTTPException(status_code=400, detail="No PDF associated with this study")

    # Extract text and data
    extractor = DataExtractor()
    extracted = await extractor.extract_from_pdf(study.pdf_path, use_ocr)

    # Map to study fields
    study_data = extractor.map_extraction_to_study(extracted)

    # Update study
    for key, value in study_data.items():
        if value is not None:
            setattr(study, key, value)

    # Store extracted text
    pdf_processor = PDFProcessor()
    study.pdf_text = pdf_processor.extract_text(study.pdf_path)

    # Create outcomes
    outcomes_data = extractor.map_outcomes_to_model(
        extracted.get('outcomes', []),
        study_id,
    )

    # Re-extraction replaces the prior machine extraction atomically and
    # invalidates all prior evidence/verification tied to those values.
    old_outcome_ids = [outcome.id for outcome in study.outcomes]
    if old_outcome_ids:
        db.query(EvidenceSource).filter(
            EvidenceSource.outcome_id.in_(old_outcome_ids)
        ).delete(synchronize_session=False)
        db.query(Outcome).filter(Outcome.id.in_(old_outcome_ids)).delete(
            synchronize_session=False
        )
    study.extraction_verified = False
    for outcome_data in outcomes_data:
        outcome = Outcome(**outcome_data)
        db.add(outcome)

    db.commit()
    db.refresh(study)

    return {
        "study_id": study.id,
        "extraction_complete": True,
        "outcomes_extracted": len(outcomes_data),
        "extraction_notes": extracted.get('extraction_notes'),
    }


@router.get("/{project_id}", response_model=List[StudyResponse])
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


@router.get("/study/{study_id}", response_model=StudyResponse)
async def get_study(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Get a specific study."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    return study


@router.put("/study/{study_id}", response_model=StudyResponse)
async def update_study(
    study_id: int,
    update: StudyUpdate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Update study data (for manual corrections)."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    update_data = update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(study, key, value)

    study.extraction_verified = False
    append_audit_event(
        db,
        project_id=study.project_id,
        actor_id=principal.subject,
        event_type="extraction.study_corrected",
        entity_type="study",
        entity_id=study.id,
        payload={"fields": sorted(update_data)},
    )

    db.commit()
    db.refresh(study)

    return study


@router.delete("/study/{study_id}")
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


@router.post("/study/{study_id}/verify")
async def verify_study(
    study_id: int,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Record one independent extraction approval (two are required)."""
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")

    return await submit_extraction_verification(
        project_id=study.project_id,
        study_id=study.id,
        request=ExtractionVerificationCreate(decision="approve"),
        principal=principal,
        db=db,
    )


# Outcome endpoints

@router.post("/study/{study_id}/outcomes", response_model=OutcomeResponse)
async def add_outcome(
    study_id: int,
    outcome: OutcomeCreate,
    principal: Principal = Depends(require_api_key),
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
    study.extraction_verified = False
    db.flush()
    append_audit_event(
        db,
        project_id=study.project_id,
        actor_id=principal.subject,
        event_type="extraction.outcome_added",
        entity_type="outcome",
        entity_id=db_outcome.id,
        payload={"study_id": study.id, "name": db_outcome.name},
    )
    db.commit()
    db.refresh(db_outcome)

    return db_outcome


@router.get("/study/{study_id}/outcomes", response_model=List[OutcomeResponse])
async def get_study_outcomes(
    study_id: int,
    db: Session = Depends(get_db),
):
    """Get all outcomes for a study."""
    outcomes = db.query(Outcome).filter(Outcome.study_id == study_id).all()
    return outcomes


@router.put("/outcome/{outcome_id}", response_model=OutcomeResponse)
async def update_outcome(
    outcome_id: int,
    update: OutcomeUpdate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Update an outcome."""
    outcome = db.query(Outcome).filter(Outcome.id == outcome_id).first()
    if not outcome:
        raise HTTPException(status_code=404, detail="Outcome not found")

    update_data = update.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(outcome, key, value)

    outcome.study.extraction_verified = False
    append_audit_event(
        db,
        project_id=outcome.study.project_id,
        actor_id=principal.subject,
        event_type="extraction.outcome_corrected",
        entity_type="outcome",
        entity_id=outcome.id,
        payload={"fields": sorted(update_data)},
    )

    db.commit()
    db.refresh(outcome)

    return outcome


@router.delete("/outcome/{outcome_id}")
async def delete_outcome(
    outcome_id: int,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    """Delete an outcome."""
    outcome = db.query(Outcome).filter(Outcome.id == outcome_id).first()
    if not outcome:
        raise HTTPException(status_code=404, detail="Outcome not found")

    study = outcome.study
    study.extraction_verified = False
    append_audit_event(
        db,
        project_id=study.project_id,
        actor_id=principal.subject,
        event_type="extraction.outcome_deleted",
        entity_type="outcome",
        entity_id=outcome.id,
        payload={"study_id": study.id, "name": outcome.name},
    )
    db.delete(outcome)
    db.commit()

    return {"message": "Outcome deleted"}


@router.post("/{project_id}/create-from-included")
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


@router.get("/{project_id}/outcome-summary")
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


@router.post("/{study_id}/extract-vision", response_model=VisionExtractionResponse)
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
            study.rob_overall = rob.get("overall") or extracted.get("overall_rob")

        # Replace prior machine extraction; mixing passes would double-count outcomes.
        old_outcome_ids = [outcome.id for outcome in study.outcomes]
        if old_outcome_ids:
            db.query(EvidenceSource).filter(EvidenceSource.outcome_id.in_(old_outcome_ids)).delete()
            db.query(Outcome).filter(Outcome.id.in_(old_outcome_ids)).delete()
        study.extraction_verified = False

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


@router.get("/{study_id}/extraction-verification")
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


@router.post("/{study_id}/human-verify")
async def submit_human_verification(
    study_id: int,
    corrections: StudyUpdate,
    verified: bool = True,
    principal: Principal = Depends(require_api_key),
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

    study.extraction_verified = False
    append_audit_event(
        db,
        project_id=study.project_id,
        actor_id=principal.subject,
        event_type="extraction.study_corrected",
        entity_type="study",
        entity_id=study.id,
        payload={"fields": sorted(update_data)},
    )
    db.commit()
    db.refresh(study)

    verification = None
    if verified:
        verification = await submit_extraction_verification(
            project_id=study.project_id,
            study_id=study.id,
            request=ExtractionVerificationCreate(decision="approve"),
            principal=principal,
            db=db,
        )

    return {
        "study_id": study_id,
        "extraction_verified": study.extraction_verified,
        "corrections_applied": list(update_data.keys()),
        "verification": verification,
        "message": "Corrections saved; independent dual verification is required",
    }
