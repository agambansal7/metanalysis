"""Deterministic PRISMA accounting and publication-readiness checks."""

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy.orm import Session

from app.models.database import (
    Adjudication,
    Article,
    AuditEvent,
    Project,
    ReviewDecision,
    Search,
    Study,
)
from app.services.governance import latest_signed_protocol, verify_audit_chain


def _stage_outcomes(db: Session, project_id: int, stage: str) -> dict[int, dict[str, Any]]:
    rows = db.query(ReviewDecision).filter(
        ReviewDecision.project_id == project_id,
        ReviewDecision.stage == stage,
    ).order_by(ReviewDecision.id.desc()).all()
    latest_by_article: dict[int, dict[str, ReviewDecision]] = defaultdict(dict)
    for row in rows:
        latest_by_article[row.article_id].setdefault(row.reviewer_id, row)

    outcomes: dict[int, dict[str, Any]] = {}
    for article_id, reviewers in latest_by_article.items():
        decisions = list(reviewers.values())
        if len(decisions) >= 2 and len({row.decision for row in decisions}) == 1:
            outcomes[article_id] = {
                "decision": decisions[0].decision,
                "reason": next(
                    (row.exclusion_reason for row in decisions if row.exclusion_reason), None
                ),
                "source": "consensus",
            }

    adjudications = db.query(Adjudication).filter(
        Adjudication.project_id == project_id,
        Adjudication.stage == stage,
    ).order_by(Adjudication.id.desc()).all()
    for row in adjudications:
        if row.article_id not in outcomes:
            outcomes[row.article_id] = {
                "decision": row.decision,
                "reason": row.exclusion_reason,
                "source": "adjudication",
            }
    return outcomes


def build_prisma_data(db: Session, project: Project) -> dict[str, Any]:
    searches = db.query(Search).filter(Search.project_id == project.id).all()
    source_counts = Counter()
    for search in searches:
        source_counts[search.database] += search.total_results or 0

    articles = db.query(Article).filter(Article.project_id == project.id).all()
    unique_articles = [article for article in articles if not article.is_duplicate]
    duplicate_count = len(articles) - len(unique_articles)
    unique_ids = {article.id for article in unique_articles}

    title = {
        article_id: value
        for article_id, value in _stage_outcomes(db, project.id, "title_abstract").items()
        if article_id in unique_ids
    }
    title_included = {
        article_id for article_id, value in title.items() if value["decision"] == "include"
    }
    title_excluded = len(title) - len(title_included)

    full_text = {
        article_id: value
        for article_id, value in _stage_outcomes(db, project.id, "full_text").items()
        if article_id in title_included
    }
    full_included = {
        article_id for article_id, value in full_text.items() if value["decision"] == "include"
    }
    full_excluded_rows = [value for value in full_text.values() if value["decision"] == "exclude"]
    exclusion_reasons = Counter(
        value["reason"] or "Reason not recorded" for value in full_excluded_rows
    )

    verified_article_ids = {
        study.article_id
        for study in db.query(Study).filter(
            Study.project_id == project.id,
            Study.extraction_verified == True,
        ).all()
        if study.article_id is not None
    }

    return {
        "identification": dict(sorted(source_counts.items())),
        "total_identified": sum(source_counts.values()),
        "records_imported": len(articles),
        "duplicates_removed": duplicate_count,
        "screened": len(title),
        "excluded_screening": title_excluded,
        "reports_sought_for_retrieval": len(title_included),
        "full_text_assessed": len(full_text),
        "excluded_full_text": len(full_excluded_rows),
        "excluded_reasons": dict(sorted(exclusion_reasons.items())),
        "included": len(full_included),
        "included_in_meta_analysis": len(full_included & verified_article_ids),
        "pending_title_abstract": len(unique_articles) - len(title),
        "pending_full_text": len(title_included) - len(full_text),
        "included_without_verified_extraction": len(full_included - verified_article_ids),
    }


def publication_readiness(db: Session, project: Project) -> dict[str, Any]:
    prisma = build_prisma_data(db, project)
    blockers = []
    protocol = latest_signed_protocol(db, project.id)
    if protocol is None:
        blockers.append("No signed protocol")
    if prisma["total_identified"] < 1:
        blockers.append("No executed literature search with source result counts")
    if prisma["pending_title_abstract"]:
        blockers.append(
            f"{prisma['pending_title_abstract']} records lack dual title/abstract decisions"
        )
    if prisma["pending_full_text"]:
        blockers.append(f"{prisma['pending_full_text']} reports lack dual full-text decisions")
    if prisma["included_without_verified_extraction"]:
        blockers.append(
            f"{prisma['included_without_verified_extraction']} included studies lack dual verified extraction"
        )
    if project.review_type == "meta_analysis" and not project.analyses:
        blockers.append("No completed pre-specified meta-analysis")

    events = db.query(AuditEvent).filter(AuditEvent.project_id == project.id).order_by(
        AuditEvent.id.asc()
    ).all()
    audit_valid, broken_at = verify_audit_chain(events)
    if not audit_valid:
        blockers.append(f"Audit chain is invalid at event {broken_at}")

    return {
        "ready": not blockers,
        "blockers": blockers,
        "protocol_version": protocol.version if protocol else None,
        "audit_chain_valid": audit_valid,
        "prisma": prisma,
    }
