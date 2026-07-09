"""Publication governance: protocols, dual review, adjudication, and audit."""

import re
from typing import Any

import fitz
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import (
    Adjudication,
    Article,
    AuditEvent,
    EvidenceSource,
    ExtractionAdjudication,
    ExtractionVerification,
    Outcome,
    Project,
    ProtocolVersion,
    ReviewDecision,
    Screening,
    Study,
    get_db,
    utcnow,
)
from app.models.schemas import (
    AdjudicationCreate,
    AuditEventResponse,
    EvidenceSourceCreate,
    ExtractionAdjudicationCreate,
    ExtractionVerificationCreate,
    ProtocolVersionCreate,
    ProtocolVersionResponse,
    ReviewDecisionCreate,
    ReviewDecisionResponse,
)
from app.security import Principal, require_api_key
from app.services.governance import (
    append_audit_event,
    content_digest,
    canonical_json,
    validate_protocol_for_signing,
    verify_audit_chain,
)

router = APIRouter()

STUDY_EVIDENCE_FIELDS = {
    "first_author",
    "year",
    "study_design",
    "total_n",
    "intervention_n",
    "control_n",
    "rob_randomization",
    "rob_deviations",
    "rob_missing_data",
    "rob_measurement",
    "rob_selection",
    "rob_overall",
}
OUTCOME_EVIDENCE_FIELDS = {
    "name",
    "definition",
    "timepoint",
    "intervention_mean",
    "intervention_sd",
    "intervention_n",
    "control_mean",
    "control_sd",
    "control_n",
    "intervention_events",
    "intervention_total",
    "control_events",
    "control_total",
    "odds_ratio",
    "odds_ratio_ci_lower",
    "odds_ratio_ci_upper",
    "risk_ratio",
    "risk_ratio_ci_lower",
    "risk_ratio_ci_upper",
    "hazard_ratio",
    "hazard_ratio_ci_lower",
    "hazard_ratio_ci_upper",
    "mean_difference",
    "mean_difference_ci_lower",
    "mean_difference_ci_upper",
}


def _project_or_404(db: Session, project_id: int) -> Project:
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def _article_or_404(db: Session, project_id: int, article_id: int) -> Article:
    article = db.query(Article).filter(
        Article.id == article_id,
        Article.project_id == project_id,
    ).first()
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found in this project")
    return article


def _latest_decisions(
    db: Session, project_id: int, article_id: int, stage: str
) -> dict[str, ReviewDecision]:
    rows = (
        db.query(ReviewDecision)
        .filter(
            ReviewDecision.project_id == project_id,
            ReviewDecision.article_id == article_id,
            ReviewDecision.stage == stage,
        )
        .order_by(ReviewDecision.id.desc())
        .all()
    )
    latest: dict[str, ReviewDecision] = {}
    for row in rows:
        latest.setdefault(row.reviewer_id, row)
    return latest


def _consensus_payload(latest: dict[str, ReviewDecision]) -> dict[str, Any]:
    decisions = list(latest.values())
    if len(decisions) < 2:
        status = "awaiting_second_reviewer"
        final = None
    elif len({item.decision for item in decisions[:2]}) == 1:
        status = "consensus"
        final = decisions[0].decision
    else:
        status = "conflict_requires_adjudication"
        final = None
    return {
        "status": status,
        "final_decision": final,
        "reviewer_count": len(decisions),
        "decisions": [
            {
                "id": row.id,
                "reviewer_id": row.reviewer_id,
                "decision": row.decision,
                "exclusion_reason": row.exclusion_reason,
                "created_at": row.created_at,
            }
            for row in decisions
        ],
    }


def _sync_legacy_screening(
    db: Session, article_id: int, decision: str, notes: str | None = None
) -> None:
    screening = db.query(Screening).filter(Screening.article_id == article_id).first()
    if screening is None:
        screening = Screening(article_id=article_id)
        db.add(screening)
    screening.user_decision = decision
    screening.user_notes = notes
    screening.final_decision = decision
    screening.reviewed_at = utcnow()


def _study_or_404(db: Session, project_id: int, study_id: int) -> Study:
    study = db.query(Study).filter(
        Study.id == study_id,
        Study.project_id == project_id,
    ).first()
    if study is None:
        raise HTTPException(status_code=404, detail="Study not found in this project")
    return study


def _resolve_evidence_value(
    db: Session, study: Study, field_path: str
) -> tuple[Any, int | None]:
    parts = field_path.split(".")
    if len(parts) == 2 and parts[0] == "study" and parts[1] in STUDY_EVIDENCE_FIELDS:
        return getattr(study, parts[1]), None
    if len(parts) == 3 and parts[0] == "outcome" and parts[2] in OUTCOME_EVIDENCE_FIELDS:
        try:
            outcome_id = int(parts[1])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Outcome field path contains an invalid id") from exc
        outcome = db.query(Outcome).filter(
            Outcome.id == outcome_id,
            Outcome.study_id == study.id,
        ).first()
        if outcome is None:
            raise HTTPException(status_code=404, detail="Outcome not found in this study")
        return getattr(outcome, parts[2]), outcome.id
    raise HTTPException(status_code=422, detail="Unsupported evidence field path")


def _required_extraction_evidence(study: Study) -> tuple[set[str], list[str]]:
    required_study_fields = {
        "first_author", "year", "study_design", "rob_randomization", "rob_deviations",
        "rob_missing_data", "rob_measurement", "rob_selection", "rob_overall",
    }
    required = {f"study.{field}" for field in required_study_fields}
    missing_values = [
        f"value:study.{field}"
        for field in required_study_fields
        if getattr(study, field) is None
    ]
    for outcome in study.outcomes:
        prefix = f"outcome.{outcome.id}"
        descriptive = {"name", "definition", "timepoint"}
        for field in descriptive:
            required.add(f"{prefix}.{field}")
            if getattr(outcome, field) is None:
                missing_values.append(f"value:{prefix}.{field}")
        if outcome.result_type == "binary":
            raw = {
                "intervention_events", "intervention_total", "control_events", "control_total"
            }
            odds_ratio = {"odds_ratio", "odds_ratio_ci_lower", "odds_ratio_ci_upper"}
            risk_ratio = {"risk_ratio", "risk_ratio_ci_lower", "risk_ratio_ci_upper"}
            if all(getattr(outcome, field) is not None for field in raw):
                fields = raw
            elif all(getattr(outcome, field) is not None for field in odds_ratio):
                fields = odds_ratio
            elif all(getattr(outcome, field) is not None for field in risk_ratio):
                fields = risk_ratio
            else:
                fields = set()
                missing_values.append(f"value:{prefix}.complete_binary_result")
        elif outcome.result_type == "continuous":
            raw = {
                "intervention_mean", "intervention_sd", "intervention_n",
                "control_mean", "control_sd", "control_n",
            }
            direct = {
                "mean_difference", "mean_difference_ci_lower", "mean_difference_ci_upper"
            }
            if all(getattr(outcome, field) is not None for field in raw):
                fields = raw
            elif all(getattr(outcome, field) is not None for field in direct):
                fields = direct
            else:
                fields = set()
                missing_values.append(f"value:{prefix}.complete_continuous_result")
        elif outcome.result_type == "time_to_event":
            fields = {"hazard_ratio", "hazard_ratio_ci_lower", "hazard_ratio_ci_upper"}
            for field in fields:
                if getattr(outcome, field) is None:
                    missing_values.append(f"value:{prefix}.{field}")
        else:
            fields = set()
            missing_values.append(f"value:{prefix}.supported_result_type")
        required.update(
            f"{prefix}.{field}"
            for field in fields
        )
    return required, missing_values


def _missing_extraction_evidence(db: Session, study: Study) -> list[str]:
    if not study.pdf_sha256:
        return ["study.pdf_sha256"]
    if not study.outcomes:
        return ["study.outcomes"]
    required, missing_values = _required_extraction_evidence(study)
    rows = db.query(EvidenceSource).filter(
        EvidenceSource.study_id == study.id,
        EvidenceSource.source_sha256 == study.pdf_sha256,
    ).all()
    evidenced = set()
    for row in rows:
        try:
            current_value, _ = _resolve_evidence_value(db, study, row.field_path)
        except HTTPException:
            continue
        if canonical_json(row.value) == canonical_json(current_value):
            evidenced.add(row.field_path)
    missing_evidence = [f"evidence:{path}" for path in sorted(required - evidenced)]
    return sorted(missing_values) + missing_evidence


def _latest_extraction_reviews(db: Session, study_id: int) -> dict[str, ExtractionVerification]:
    rows = db.query(ExtractionVerification).filter(
        ExtractionVerification.study_id == study_id
    ).order_by(ExtractionVerification.id.desc()).all()
    latest: dict[str, ExtractionVerification] = {}
    for row in rows:
        latest.setdefault(row.reviewer_id, row)
    return latest


def _verify_quote_on_page(study: Study, page_number: int, quote: str) -> None:
    try:
        document = fitz.open(study.pdf_path)
        try:
            if page_number > document.page_count:
                raise HTTPException(status_code=422, detail="Evidence page is outside the PDF")
            page_text = document.load_page(page_number - 1).get_text("text")
        finally:
            document.close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Unable to verify evidence against the PDF") from exc

    normalize = lambda value: re.sub(r"\s+", " ", value).strip().casefold()
    if normalize(quote) not in normalize(page_text):
        raise HTTPException(
            status_code=422,
            detail="Evidence quote was not found on the stated PDF page",
        )


@router.post(
    "/{project_id}/protocols",
    response_model=ProtocolVersionResponse,
    status_code=201,
)
async def create_protocol_version(
    project_id: int,
    request: ProtocolVersionCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    _project_or_404(db, project_id)
    latest = (
        db.query(ProtocolVersion)
        .filter(ProtocolVersion.project_id == project_id)
        .order_by(ProtocolVersion.version.desc())
        .first()
    )
    if latest and latest.status == "signed" and not request.amendment_reason:
        raise HTTPException(status_code=422, detail="Amendments require a reason")
    protocol = ProtocolVersion(
        project_id=project_id,
        version=(latest.version + 1) if latest else 1,
        status="draft",
        content=request.content,
        content_sha256=content_digest(request.content),
        amendment_reason=request.amendment_reason,
        created_by=principal.subject,
    )
    db.add(protocol)
    db.flush()
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="protocol.version_created",
        entity_type="protocol",
        entity_id=protocol.id,
        payload={"version": protocol.version, "sha256": protocol.content_sha256},
    )
    db.commit()
    db.refresh(protocol)
    return protocol


@router.get("/{project_id}/protocols", response_model=list[ProtocolVersionResponse])
async def list_protocol_versions(project_id: int, db: Session = Depends(get_db)):
    _project_or_404(db, project_id)
    return (
        db.query(ProtocolVersion)
        .filter(ProtocolVersion.project_id == project_id)
        .order_by(ProtocolVersion.version.desc())
        .all()
    )


@router.post("/{project_id}/protocols/{protocol_id}/sign", response_model=ProtocolVersionResponse)
async def sign_protocol_version(
    project_id: int,
    protocol_id: int,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    protocol = db.query(ProtocolVersion).filter(
        ProtocolVersion.id == protocol_id,
        ProtocolVersion.project_id == project_id,
    ).first()
    if protocol is None:
        raise HTTPException(status_code=404, detail="Protocol version not found")
    if protocol.status != "draft":
        raise HTTPException(status_code=409, detail="Only a draft protocol can be signed")
    if protocol.content_sha256 != content_digest(protocol.content):
        raise HTTPException(status_code=409, detail="Protocol content hash does not match")
    validate_protocol_for_signing(protocol.content)
    protocol.status = "signed"
    protocol.signed_by = principal.subject
    protocol.signed_at = utcnow()
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="protocol.version_signed",
        entity_type="protocol",
        entity_id=protocol.id,
        payload={"version": protocol.version, "sha256": protocol.content_sha256},
    )
    db.commit()
    db.refresh(protocol)
    return protocol


@router.post(
    "/{project_id}/articles/{article_id}/decisions",
    response_model=ReviewDecisionResponse,
    status_code=201,
)
async def submit_review_decision(
    project_id: int,
    article_id: int,
    request: ReviewDecisionCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    _article_or_404(db, project_id, article_id)
    if request.decision == "exclude" and not request.exclusion_reason:
        raise HTTPException(status_code=422, detail="Exclusions require a reason")
    existing_reviewers = _latest_decisions(db, project_id, article_id, request.stage)
    if principal.subject not in existing_reviewers and len(existing_reviewers) >= 2:
        raise HTTPException(
            status_code=409,
            detail="Two independent reviewers are already assigned; use adjudication for conflicts",
        )
    row = ReviewDecision(
        project_id=project_id,
        article_id=article_id,
        stage=request.stage,
        reviewer_id=principal.subject,
        decision=request.decision,
        exclusion_reason=request.exclusion_reason,
        notes=request.notes,
    )
    db.add(row)
    db.flush()
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="screening.human_decision_recorded",
        entity_type="article",
        entity_id=article_id,
        payload={
            "decision_id": row.id,
            "stage": row.stage,
            "decision": row.decision,
            "exclusion_reason": row.exclusion_reason,
        },
    )
    latest = _latest_decisions(db, project_id, article_id, request.stage)
    consensus = _consensus_payload(latest)
    if consensus["status"] == "consensus":
        _sync_legacy_screening(db, article_id, consensus["final_decision"], request.notes)
    db.commit()
    db.refresh(row)
    return row


@router.get("/{project_id}/articles/{article_id}/consensus")
async def get_review_consensus(
    project_id: int,
    article_id: int,
    stage: str = "title_abstract",
    db: Session = Depends(get_db),
):
    if stage not in {"title_abstract", "full_text"}:
        raise HTTPException(status_code=422, detail="Unknown review stage")
    _article_or_404(db, project_id, article_id)
    return _consensus_payload(_latest_decisions(db, project_id, article_id, stage))


@router.post("/{project_id}/articles/{article_id}/adjudications", status_code=201)
async def adjudicate_review_conflict(
    project_id: int,
    article_id: int,
    request: AdjudicationCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    _article_or_404(db, project_id, article_id)
    latest = _latest_decisions(db, project_id, article_id, request.stage)
    consensus = _consensus_payload(latest)
    if consensus["status"] != "conflict_requires_adjudication":
        raise HTTPException(status_code=409, detail="No two-reviewer conflict requires adjudication")
    if principal.subject in latest:
        raise HTTPException(status_code=409, detail="Adjudicator must be independent of both reviewers")
    if request.decision == "exclude" and not request.exclusion_reason:
        raise HTTPException(status_code=422, detail="Exclusions require a reason")
    row = Adjudication(
        project_id=project_id,
        article_id=article_id,
        stage=request.stage,
        decision=request.decision,
        exclusion_reason=request.exclusion_reason,
        rationale=request.rationale,
        adjudicator_id=principal.subject,
    )
    db.add(row)
    db.flush()
    _sync_legacy_screening(db, article_id, request.decision, request.rationale)
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="screening.conflict_adjudicated",
        entity_type="article",
        entity_id=article_id,
        payload={
            "adjudication_id": row.id,
            "stage": row.stage,
            "decision": row.decision,
            "exclusion_reason": row.exclusion_reason,
        },
    )
    db.commit()
    return {"id": row.id, "status": "adjudicated", "final_decision": row.decision}


@router.post("/{project_id}/studies/{study_id}/evidence", status_code=201)
async def record_extraction_evidence(
    project_id: int,
    study_id: int,
    request: EvidenceSourceCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    study = _study_or_404(db, project_id, study_id)
    if not study.pdf_sha256:
        raise HTTPException(status_code=409, detail="Study PDF has no recorded content hash")
    actual_value, outcome_id = _resolve_evidence_value(db, study, request.field_path)
    if actual_value is None:
        raise HTTPException(status_code=409, detail="Cannot evidence an empty extracted field")
    if canonical_json(actual_value) != canonical_json(request.value):
        raise HTTPException(
            status_code=409,
            detail="Evidence value differs from the currently stored extracted value",
        )
    _verify_quote_on_page(study, request.page_number, request.source_quote)
    row = EvidenceSource(
        project_id=project_id,
        study_id=study_id,
        outcome_id=outcome_id,
        field_path=request.field_path,
        value=request.value,
        page_number=request.page_number,
        source_quote=request.source_quote,
        source_sha256=study.pdf_sha256,
        recorded_by=principal.subject,
    )
    db.add(row)
    db.flush()
    study.extraction_verified = False
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="extraction.evidence_recorded",
        entity_type="study",
        entity_id=study_id,
        payload={
            "evidence_id": row.id,
            "field_path": row.field_path,
            "page_number": row.page_number,
            "source_sha256": row.source_sha256,
        },
    )
    db.commit()
    return {
        "id": row.id,
        "field_path": row.field_path,
        "source_sha256": row.source_sha256,
    }


@router.get("/{project_id}/studies/{study_id}/extraction-readiness")
async def get_extraction_readiness(
    project_id: int, study_id: int, db: Session = Depends(get_db)
):
    study = _study_or_404(db, project_id, study_id)
    missing = _missing_extraction_evidence(db, study)
    reviews = _latest_extraction_reviews(db, study_id)
    return {
        "ready_for_verification": not missing,
        "missing_evidence": missing,
        "reviewer_count": len(reviews),
        "extraction_verified": study.extraction_verified,
    }


@router.post("/{project_id}/studies/{study_id}/extraction-verifications", status_code=201)
async def submit_extraction_verification(
    project_id: int,
    study_id: int,
    request: ExtractionVerificationCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    study = _study_or_404(db, project_id, study_id)
    if request.decision == "approve":
        missing = _missing_extraction_evidence(db, study)
        if missing:
            raise HTTPException(
                status_code=422,
                detail={"message": "Extraction evidence is incomplete", "missing": missing},
            )
    existing = _latest_extraction_reviews(db, study_id)
    if principal.subject not in existing and len(existing) >= 2:
        raise HTTPException(status_code=409, detail="Two extraction reviewers are already assigned")
    row = ExtractionVerification(
        project_id=project_id,
        study_id=study_id,
        reviewer_id=principal.subject,
        decision=request.decision,
        notes=request.notes,
    )
    db.add(row)
    db.flush()
    latest = _latest_extraction_reviews(db, study_id)
    decisions = {item.decision for item in latest.values()}
    status = "awaiting_second_reviewer"
    if len(latest) >= 2 and decisions == {"approve"}:
        study.extraction_verified = True
        status = "verified"
    elif len(latest) >= 2 and len(decisions) > 1:
        study.extraction_verified = False
        status = "conflict_requires_adjudication"
    elif "reject" in decisions:
        study.extraction_verified = False
        status = "rejected"
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="extraction.human_verification_recorded",
        entity_type="study",
        entity_id=study_id,
        payload={"verification_id": row.id, "decision": row.decision, "status": status},
    )
    db.commit()
    return {
        "id": row.id,
        "status": status,
        "extraction_verified": study.extraction_verified,
        "reviewer_count": len(latest),
    }


@router.post("/{project_id}/studies/{study_id}/extraction-adjudications", status_code=201)
async def adjudicate_extraction_conflict(
    project_id: int,
    study_id: int,
    request: ExtractionAdjudicationCreate,
    principal: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
):
    study = _study_or_404(db, project_id, study_id)
    latest = _latest_extraction_reviews(db, study_id)
    if len(latest) < 2 or len({item.decision for item in latest.values()}) < 2:
        raise HTTPException(status_code=409, detail="No extraction conflict requires adjudication")
    if principal.subject in latest:
        raise HTTPException(status_code=409, detail="Adjudicator must be independent of both reviewers")
    if request.decision == "approve":
        missing = _missing_extraction_evidence(db, study)
        if missing:
            raise HTTPException(status_code=422, detail={"missing": missing})
    row = ExtractionAdjudication(
        project_id=project_id,
        study_id=study_id,
        decision=request.decision,
        rationale=request.rationale,
        adjudicator_id=principal.subject,
    )
    db.add(row)
    db.flush()
    study.extraction_verified = request.decision == "approve"
    append_audit_event(
        db,
        project_id=project_id,
        actor_id=principal.subject,
        event_type="extraction.conflict_adjudicated",
        entity_type="study",
        entity_id=study_id,
        payload={"adjudication_id": row.id, "decision": row.decision},
    )
    db.commit()
    return {
        "id": row.id,
        "status": "adjudicated",
        "extraction_verified": study.extraction_verified,
    }


@router.get("/{project_id}/audit", response_model=list[AuditEventResponse])
async def list_audit_events(project_id: int, db: Session = Depends(get_db)):
    _project_or_404(db, project_id)
    return (
        db.query(AuditEvent)
        .filter(AuditEvent.project_id == project_id)
        .order_by(AuditEvent.id.asc())
        .all()
    )


@router.get("/{project_id}/audit/verify")
async def verify_project_audit_chain(project_id: int, db: Session = Depends(get_db)):
    _project_or_404(db, project_id)
    events = (
        db.query(AuditEvent)
        .filter(AuditEvent.project_id == project_id)
        .order_by(AuditEvent.id.asc())
        .all()
    )
    valid, broken_at = verify_audit_chain(events)
    return {"valid": valid, "events": len(events), "broken_at_event_id": broken_at}
