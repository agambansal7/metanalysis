"""
FastAPI application entry point for AI Systematic Review System.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models.database import create_tables, get_engine
from app.routers import analysis, projects, reports, screening, search, studies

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

    # Initialize database
    create_tables()
    logger.info("Database initialized")

    yield

    # Shutdown
    logger.info("Shutting down AI Systematic Review System...")


# Create FastAPI app
app = FastAPI(
    title="AI Systematic Review & Meta-Analysis System",
    description="""
    A fully automated end-to-end systematic review platform that:
    - Generates search strategies from research questions using Claude AI
    - Searches PubMed/Cochrane and ranks results by relevance
    - Performs AI-powered title/abstract screening
    - Extracts data from uploaded PDFs
    - Runs statistical meta-analysis
    - Generates PRISMA-compliant reports
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(projects.router, prefix="/api/projects", tags=["Projects"])
app.include_router(search.router, prefix="/api/search", tags=["Search"])
app.include_router(screening.router, prefix="/api/screening", tags=["Screening"])
app.include_router(studies.router, prefix="/api/studies", tags=["Studies"])
app.include_router(analysis.router, prefix="/api/analysis", tags=["Analysis"])
app.include_router(reports.router, prefix="/api/reports", tags=["Reports"])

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
