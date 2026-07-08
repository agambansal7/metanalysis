"""
Database models and Pydantic schemas for the AI Systematic Review System.
"""

from app.models.database import (
    Analysis,
    Article,
    Base,
    Outcome,
    Project,
    Search,
    Screening,
    Study,
    create_tables,
    get_db,
    get_engine,
)
from app.models.schemas import (
    AnalysisCreate,
    AnalysisResponse,
    ArticleCreate,
    ArticleResponse,
    OutcomeCreate,
    OutcomeResponse,
    ProjectCreate,
    ProjectResponse,
    ScreeningCreate,
    ScreeningResponse,
    SearchCreate,
    SearchResponse,
    StudyCreate,
    StudyResponse,
)

__all__ = [
    # Database
    "Base",
    "Project",
    "Search",
    "Article",
    "Screening",
    "Study",
    "Outcome",
    "Analysis",
    "create_tables",
    "get_engine",
    "get_db",
    # Schemas
    "ProjectCreate",
    "ProjectResponse",
    "SearchCreate",
    "SearchResponse",
    "ArticleCreate",
    "ArticleResponse",
    "ScreeningCreate",
    "ScreeningResponse",
    "StudyCreate",
    "StudyResponse",
    "OutcomeCreate",
    "OutcomeResponse",
    "AnalysisCreate",
    "AnalysisResponse",
]
