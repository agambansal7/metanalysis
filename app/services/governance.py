"""Protocol, consensus, and tamper-evident provenance helpers."""

import hashlib
import hmac
import json
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models.database import AuditEvent, Project, ProtocolVersion, utcnow


REQUIRED_PROTOCOL_FIELDS = {
    "review_question",
    "eligibility_criteria",
    "information_sources",
    "search_strategy",
    "outcomes",
    "analysis_plan",
    "risk_of_bias_plan",
    "certainty_plan",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def content_digest(content: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()


def validate_protocol_for_signing(content: dict[str, Any]) -> None:
    missing = sorted(
        field for field in REQUIRED_PROTOCOL_FIELDS if not content.get(field)
    )
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Protocol cannot be signed; complete: {', '.join(missing)}",
        )


def latest_signed_protocol(db: Session, project_id: int) -> ProtocolVersion | None:
    return (
        db.query(ProtocolVersion)
        .filter(
            ProtocolVersion.project_id == project_id,
            ProtocolVersion.status == "signed",
        )
        .order_by(ProtocolVersion.version.desc())
        .first()
    )


def require_signed_protocol(db: Session, project_id: int) -> ProtocolVersion:
    protocol = latest_signed_protocol(db, project_id)
    if protocol is None:
        raise HTTPException(
            status_code=409,
            detail="A complete, signed protocol version is required before evidence retrieval.",
        )
    return protocol


def append_audit_event(
    db: Session,
    *,
    project_id: int,
    actor_id: str,
    event_type: str,
    entity_type: str,
    entity_id: str | int,
    payload: dict[str, Any],
) -> AuditEvent:
    """Append one hash-linked event in the caller's database transaction."""
    # Serialize writers per project on databases that support row locks. SQLite
    # serializes writes at the database level.
    db.query(Project).filter(Project.id == project_id).with_for_update().one()
    previous = (
        db.query(AuditEvent)
        .filter(AuditEvent.project_id == project_id)
        .order_by(AuditEvent.id.desc())
        .with_for_update()
        .first()
    )
    created_at = utcnow()
    previous_hash = previous.event_hash if previous else None
    body = {
        "project_id": project_id,
        "actor_id": actor_id,
        "event_type": event_type,
        "entity_type": entity_type,
        "entity_id": str(entity_id),
        "payload": payload,
        "previous_hash": previous_hash,
        "created_at": created_at.isoformat(),
    }
    event_hash = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    event = AuditEvent(
        project_id=project_id,
        actor_id=actor_id,
        event_type=event_type,
        entity_type=entity_type,
        entity_id=str(entity_id),
        payload=payload,
        previous_hash=previous_hash,
        event_hash=event_hash,
        created_at=created_at,
    )
    db.add(event)
    db.flush()
    return event


def verify_audit_chain(events: list[AuditEvent]) -> tuple[bool, int | None]:
    previous_hash = None
    for event in events:
        body = {
            "project_id": event.project_id,
            "actor_id": event.actor_id,
            "event_type": event.event_type,
            "entity_type": event.entity_type,
            "entity_id": event.entity_id,
            "payload": event.payload,
            "previous_hash": previous_hash,
            "created_at": event.created_at.isoformat(),
        }
        expected = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
        if event.previous_hash != previous_hash or not hmac.compare_digest(
            event.event_hash, expected
        ):
            return False, event.id
        previous_hash = event.event_hash
    return True, None
