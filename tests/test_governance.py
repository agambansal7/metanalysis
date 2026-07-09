"""Tests for protocol locking, independent review, and audit integrity."""

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.models.database import Article, AuditEvent, Base, Project, Screening
from app.models.schemas import AdjudicationCreate, ReviewDecisionCreate
from app.routers.governance import adjudicate_review_conflict, submit_review_decision
from app.security import Principal
from app.services.governance import (
    append_audit_event,
    validate_protocol_for_signing,
    verify_audit_chain,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


@pytest.fixture
def article(db):
    project = Project(name="Review", research_question="Does treatment improve outcomes?")
    db.add(project)
    db.flush()
    article = Article(project_id=project.id, title="Trial")
    db.add(article)
    db.commit()
    return project, article


def test_protocol_signing_rejects_incomplete_content():
    with pytest.raises(HTTPException) as exc:
        validate_protocol_for_signing({"review_question": "Question"})
    assert exc.value.status_code == 422
    assert "search_strategy" in exc.value.detail


def test_audit_chain_detects_payload_tampering(db, article):
    project, row = article
    append_audit_event(
        db,
        project_id=project.id,
        actor_id="reviewer-a",
        event_type="test.created",
        entity_type="article",
        entity_id=row.id,
        payload={"decision": "include"},
    )
    append_audit_event(
        db,
        project_id=project.id,
        actor_id="reviewer-b",
        event_type="test.reviewed",
        entity_type="article",
        entity_id=row.id,
        payload={"decision": "include"},
    )
    db.commit()
    events = db.query(AuditEvent).order_by(AuditEvent.id).all()
    assert verify_audit_chain(events) == (True, None)

    events[0].payload = {"decision": "exclude"}
    db.flush()
    valid, broken_at = verify_audit_chain(events)
    assert valid is False
    assert broken_at == events[0].id


@pytest.mark.asyncio
async def test_two_independent_matching_reviews_create_consensus(db, article):
    project, row = article
    db.add(Screening(article_id=row.id, ai_decision="exclude", ai_confidence=99))
    db.commit()
    request = ReviewDecisionCreate(stage="title_abstract", decision="include")

    await submit_review_decision(
        project.id, row.id, request, Principal("reviewer-a"), db
    )
    screening = db.query(Screening).filter_by(article_id=row.id).one()
    assert screening.final_decision is None

    await submit_review_decision(
        project.id, row.id, request, Principal("reviewer-b"), db
    )
    db.refresh(screening)
    assert screening.final_decision == "include"


@pytest.mark.asyncio
async def test_conflict_requires_independent_adjudicator(db, article):
    project, row = article
    await submit_review_decision(
        project.id,
        row.id,
        ReviewDecisionCreate(stage="full_text", decision="include"),
        Principal("reviewer-a"),
        db,
    )
    await submit_review_decision(
        project.id,
        row.id,
        ReviewDecisionCreate(
            stage="full_text",
            decision="exclude",
            exclusion_reason="Wrong population",
        ),
        Principal("reviewer-b"),
        db,
    )

    adjudication = AdjudicationCreate(
        stage="full_text",
        decision="exclude",
        exclusion_reason="Wrong population",
        rationale="The enrolled population does not meet the signed criterion.",
    )
    with pytest.raises(HTTPException) as exc:
        await adjudicate_review_conflict(
            project.id, row.id, adjudication, Principal("reviewer-a"), db
        )
    assert exc.value.status_code == 409

    result = await adjudicate_review_conflict(
        project.id, row.id, adjudication, Principal("adjudicator-c"), db
    )
    assert result["final_decision"] == "exclude"


@pytest.mark.asyncio
async def test_third_reviewer_cannot_replace_adjudication(db, article):
    project, row = article
    request = ReviewDecisionCreate(stage="title_abstract", decision="include")
    await submit_review_decision(project.id, row.id, request, Principal("a"), db)
    await submit_review_decision(project.id, row.id, request, Principal("b"), db)
    with pytest.raises(HTTPException) as exc:
        await submit_review_decision(project.id, row.id, request, Principal("c"), db)
    assert exc.value.status_code == 409
