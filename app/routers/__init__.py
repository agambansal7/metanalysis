"""
API routers for the AI Systematic Review System.
"""

from app.routers import analysis, projects, reports, screening, search, studies

__all__ = [
    "projects",
    "search",
    "screening",
    "studies",
    "analysis",
    "reports",
]
