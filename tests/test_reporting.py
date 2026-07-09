"""Tests for deterministic reporting and PRISMA accounting."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.models.database import (
    Analysis, Article, Base, Project, ProtocolVersion, ReviewDecision, Search, Study,
)
from app.routers.reports import get_grade_summary, get_publication_readiness
from app.services.report_generator import ReportGenerator
from app.services.reporting import build_prisma_data, publication_readiness


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    session = sessionmaker(bind=engine)()
    Base.metadata.create_all(engine)
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


def test_prisma_uses_dual_stage_decisions_and_source_counts(db):
    project = Project(
        name="Review",
        research_question="Does intervention improve the specified outcome?",
        review_type="meta_analysis",
    )
    db.add(project)
    db.flush()
    db.add(Search(project_id=project.id, database="pubmed", query="q", total_results=100))
    included = Article(project_id=project.id, title="Included")
    excluded = Article(project_id=project.id, title="Excluded")
    duplicate = Article(project_id=project.id, title="Duplicate", is_duplicate=True)
    db.add_all([included, excluded, duplicate])
    db.flush()
    for reviewer in ("a", "b"):
        db.add_all([
            ReviewDecision(
                project_id=project.id, article_id=included.id, stage="title_abstract",
                reviewer_id=reviewer, decision="include",
            ),
            ReviewDecision(
                project_id=project.id, article_id=included.id, stage="full_text",
                reviewer_id=reviewer, decision="include",
            ),
            ReviewDecision(
                project_id=project.id, article_id=excluded.id, stage="title_abstract",
                reviewer_id=reviewer, decision="exclude", exclusion_reason="Wrong design",
            ),
        ])
    study = Study(project_id=project.id, article_id=included.id, extraction_verified=True)
    db.add(study)
    db.flush()
    db.add(Analysis(
        project_id=project.id, name="Primary", outcome_name="Mortality",
        effect_measure="RR", model="random", study_ids=[study.id], pooled_effect=0.0,
    ))
    db.add(ProtocolVersion(
        project_id=project.id, version=1, status="signed", content={"signed": True},
        content_sha256="0" * 64, created_by="a", signed_by="a",
    ))
    db.commit()

    prisma = build_prisma_data(db, project)
    assert prisma["total_identified"] == 100
    assert prisma["records_imported"] == 3
    assert prisma["duplicates_removed"] == 1
    assert prisma["screened"] == 2
    assert prisma["excluded_screening"] == 1
    assert prisma["full_text_assessed"] == 1
    assert prisma["included"] == 1
    assert prisma["included_in_meta_analysis"] == 1
    assert publication_readiness(db, project)["ready"] is True


@pytest.mark.asyncio
async def test_publication_readiness_endpoint_returns_blockers(db):
    project = Project(
        name="Incomplete review",
        research_question="Does intervention improve the specified outcome?",
        review_type="meta_analysis",
    )
    db.add(project)
    db.commit()

    readiness = await get_publication_readiness(project.id, db=db)

    assert readiness["ready"] is False
    assert "No signed protocol" in readiness["blockers"]
    assert readiness["audit_chain_valid"] is True


@pytest.mark.asyncio
async def test_report_results_exponentiate_log_ratio_effects():
    generator = ReportGenerator.__new__(ReportGenerator)
    text = await generator.generate_results_section(
        {"prisma": {}, "studies": []},
        [{
            "outcome_name": "Mortality", "effect_measure": "RR", "pooled_effect": 0.0,
            "pooled_effect_ci_lower": -0.1, "pooled_effect_ci_upper": 0.1,
            "pooled_effect_p_value": 1.0, "i_squared": 0.0,
            "q_statistic": 0.0, "q_p_value": 1.0, "tau_squared": 0.0,
        }],
    )
    assert "RR = 1.00" in text
    assert "0.90 to 1.11" in text


@pytest.mark.asyncio
async def test_heuristic_grade_is_disabled_by_default():
    with patch(
        "app.routers.reports.get_settings",
        return_value=MagicMock(enable_experimental_methods=False),
    ):
        with pytest.raises(HTTPException) as exc:
            await get_grade_summary(1, db=MagicMock())
    assert exc.value.status_code == 501
