"""
FastAPI application entry point for AI Systematic Review System.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models.database import run_migrations
from app.routers import analysis, governance, projects, reports, screening, search, studies
from app.security import require_api_key

# Configure logging
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    logger.info("Starting AI Systematic Review System...")

    # Create data directories
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(parents=True, exist_ok=True)

    # Upgrade schema before accepting traffic; startup fails if migration fails.
    # Local/dev runs can disable this after running `alembic upgrade head`
    # explicitly, which is useful when the process supervisor manages schema
    # changes separately.
    if settings.run_migrations_on_startup:
        run_migrations()
        logger.info("Database migrations complete")
    else:
        logger.info("Database migration-on-startup disabled by configuration")

    yield

    # Shutdown
    logger.info("Shutting down AI Systematic Review System...")


# Create FastAPI app
app = FastAPI(
    title="AI Systematic Review & Meta-Analysis System",
    description="""
    An auditable, human-governed evidence-synthesis platform. AI outputs are
    advisory. Signed protocols, independent dual review, source-linked data
    verification, pre-specified analyses, and deterministic reports are enforced
    before publication output can be generated.
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
protected = [Depends(require_api_key)]
app.include_router(projects.router, prefix="/api/projects", tags=["Projects"], dependencies=protected)
app.include_router(search.router, prefix="/api/search", tags=["Search"], dependencies=protected)
app.include_router(
    screening.router, prefix="/api/screening", tags=["Screening"], dependencies=protected
)
app.include_router(studies.router, prefix="/api/studies", tags=["Studies"], dependencies=protected)
app.include_router(analysis.router, prefix="/api/analysis", tags=["Analysis"], dependencies=protected)
app.include_router(reports.router, prefix="/api/reports", tags=["Reports"], dependencies=protected)
app.include_router(
    governance.router,
    prefix="/api/governance",
    tags=["Governance"],
    dependencies=protected,
)

# Mount static files for frontend
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


@app.get("/")
async def root():
    """Root endpoint - serves info about the API."""
    return {
        "name": "AI Systematic Review & Meta-Analysis System",
        "version": "1.0.0",
        "docs": "/docs",
        "frontend": "/static/index.html",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )
