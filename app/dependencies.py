"""Shared FastAPI dependencies (authentication / current user)."""
from typing import Optional

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models.database import User, get_db
from app.services.auth import decode_token


def _extract_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return authorization


async def get_current_user(
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Resolve the authenticated user from the Bearer token.

    If auth is DISABLED (require_auth=False) and no token is present, returns None so the
    single-user/demo flow keeps working. If auth is ENABLED, a valid token is required.
    """
    settings = get_settings()
    token = _extract_token(authorization)
    if not token:
        if settings.require_auth:
            raise HTTPException(status_code=401, detail="Authentication required")
        return None
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.query(User).filter(User.id == int(payload.get("sub", 0))).first()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


async def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    """Strict variant: always requires a valid authenticated user."""
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


# ---- Ownership guards ----
# These enforce that a project (or a sub-resource that belongs to one) is owned by the
# authenticated user. When auth is disabled (demo mode) they are permissive. A "not owned"
# resource is reported as 404 (not 403) so ownership isn't even disclosed.

def assert_owns_project(db: Session, project_id: int, user: Optional[User]):
    from app.models.database import Project
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if user and project.owner_id and project.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


async def project_access(
    project_id: int,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Guard for endpoints with a `{project_id}` path parameter."""
    return assert_owns_project(db, project_id, user)


async def article_access(
    article_id: int,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Guard for endpoints keyed by `{article_id}` — checks the article's project owner."""
    from app.models.database import Article
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")
    assert_owns_project(db, article.project_id, user)
    return article


async def study_access(
    study_id: int,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Guard for endpoints keyed by `{study_id}`."""
    from app.models.database import Study
    study = db.query(Study).filter(Study.id == study_id).first()
    if not study:
        raise HTTPException(status_code=404, detail="Study not found")
    assert_owns_project(db, study.project_id, user)
    return study


async def outcome_access(
    outcome_id: int,
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_current_user),
):
    """Guard for endpoints keyed by `{outcome_id}`."""
    from app.models.database import Outcome, Study
    outcome = db.query(Outcome).filter(Outcome.id == outcome_id).first()
    if not outcome:
        raise HTTPException(status_code=404, detail="Outcome not found")
    study = db.query(Study).filter(Study.id == outcome.study_id).first()
    if study:
        assert_owns_project(db, study.project_id, user)
    return outcome
