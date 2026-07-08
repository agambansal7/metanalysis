"""
SQLAlchemy database models for the AI Systematic Review System.
"""

from datetime import datetime
from typing import Generator

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

from app.config import get_settings

Base = declarative_base()


class Project(Base):
    """Systematic review project."""

    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(500), nullable=False)
    research_question = Column(Text, nullable=False)
    description = Column(Text)

    # Review type: systematic_review or meta_analysis
    # meta_analysis: excludes other meta-analyses/reviews to avoid double-counting
    # systematic_review: may include reviews as evidence sources
    review_type = Column(String(50), default="meta_analysis")

    # Criteria
    inclusion_criteria = Column(JSON)  # List of strings
    exclusion_criteria = Column(JSON)  # List of strings

    # PICO
    pico = Column(JSON)  # {population, intervention, comparison, outcomes}

    # Status tracking
    status = Column(
        String(50), default="created"
    )  # created, searching, screening, extracting, analyzing, completed

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    searches = relationship("Search", back_populates="project", cascade="all, delete-orphan")
    articles = relationship("Article", back_populates="project", cascade="all, delete-orphan")
    studies = relationship("Study", back_populates="project", cascade="all, delete-orphan")
    analyses = relationship("Analysis", back_populates="project", cascade="all, delete-orphan")


class Search(Base):
    """Literature search record."""

    __tablename__ = "searches"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)

    # Search details
    database = Column(String(100), nullable=False)  # pubmed, cochrane
    query = Column(Text, nullable=False)
    search_date = Column(DateTime, default=datetime.utcnow)

    # Results
    total_results = Column(Integer, default=0)
    fetched_results = Column(Integer, default=0)

    # Generated strategy
    mesh_terms = Column(JSON)  # {population: [], intervention: [], outcome: []}
    keywords = Column(JSON)  # {population: [], intervention: [], outcome: []}

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="searches")


class Article(Base):
    """Article retrieved from literature search."""

    __tablename__ = "articles"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)

    # Identifiers
    pmid = Column(String(50), index=True)
    doi = Column(String(200))
    cochrane_id = Column(String(100))
    nct_id = Column(String(50))  # ClinicalTrials.gov identifier

    # Metadata
    title = Column(Text, nullable=False)
    abstract = Column(Text)
    authors = Column(JSON)  # List of author names
    journal = Column(String(500))
    year = Column(Integer)
    publication_date = Column(String(50))

    # Source tracking
    source_database = Column(String(100))  # pubmed, cochrane

    # Embedding for similarity
    embedding = Column(JSON)  # List of floats
    similarity_score = Column(Float)  # Cosine similarity to research question

    # Duplicate detection
    is_duplicate = Column(Boolean, default=False)
    duplicate_of_id = Column(Integer, ForeignKey("articles.id"))

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="articles")
    screening = relationship("Screening", back_populates="article", uselist=False)
    duplicate_of = relationship("Article", remote_side=[id])


class Screening(Base):
    """Title/abstract screening decision."""

    __tablename__ = "screenings"

    id = Column(Integer, primary_key=True, index=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False, unique=True)

    # AI Decision
    ai_decision = Column(String(20))  # include, exclude, maybe
    ai_confidence = Column(Integer)  # 0-100
    ai_reasoning = Column(Text)
    ai_study_type = Column(String(50))
    ai_relevant_criteria = Column(JSON)  # List of criteria
    ai_red_flags = Column(JSON)  # List of concerns

    # User Decision
    user_decision = Column(String(20))  # include, exclude
    user_notes = Column(Text)

    # Final decision (user overrides AI)
    final_decision = Column(String(20))  # include, exclude

    # Timestamps
    screened_at = Column(DateTime, default=datetime.utcnow)
    reviewed_at = Column(DateTime)

    # Relationships
    article = relationship("Article", back_populates="screening")


class Study(Base):
    """Included study with extracted data."""

    __tablename__ = "studies"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    article_id = Column(Integer, ForeignKey("articles.id"))

    # PDF
    pdf_filename = Column(String(500))
    pdf_path = Column(String(1000))
    pdf_text = Column(Text)

    # Study metadata
    first_author = Column(String(200))
    year = Column(Integer)
    journal = Column(String(500))
    study_design = Column(String(100))
    country = Column(String(200))
    setting = Column(String(200))
    registration_id = Column(String(100))

    # Population
    total_n = Column(Integer)
    intervention_n = Column(Integer)
    control_n = Column(Integer)
    inclusion_criteria = Column(JSON)
    exclusion_criteria = Column(JSON)
    mean_age = Column(Float)
    percent_female = Column(Float)
    baseline_characteristics = Column(JSON)

    # Intervention
    intervention_name = Column(String(500))
    intervention_dose = Column(String(200))
    intervention_duration = Column(String(200))
    intervention_delivery = Column(String(200))

    # Comparator
    comparator_type = Column(String(100))
    comparator_details = Column(Text)

    # Follow-up
    follow_up_duration = Column(String(200))

    # Risk of Bias
    rob_randomization = Column(String(50))
    rob_deviations = Column(String(50))
    rob_missing_data = Column(String(50))
    rob_measurement = Column(String(50))
    rob_selection = Column(String(50))
    rob_overall = Column(String(50))
    rob_notes = Column(Text)

    # Extraction
    extraction_notes = Column(Text)
    extraction_verified = Column(Boolean, default=False)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="studies")
    article = relationship("Article")
    outcomes = relationship("Outcome", back_populates="study", cascade="all, delete-orphan")


class Outcome(Base):
    """Extracted outcome from a study."""

    __tablename__ = "outcomes"

    id = Column(Integer, primary_key=True, index=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False)

    # Outcome identification
    name = Column(String(500), nullable=False)
    name_standardized = Column(String(500))  # Harmonized name
    definition = Column(Text)
    timepoint = Column(String(200))

    # Result type
    result_type = Column(String(50))  # continuous, binary, time_to_event

    # Continuous outcomes
    intervention_mean = Column(Float)
    intervention_sd = Column(Float)
    intervention_n = Column(Integer)
    control_mean = Column(Float)
    control_sd = Column(Float)
    control_n = Column(Integer)
    mean_difference = Column(Float)
    mean_difference_ci_lower = Column(Float)
    mean_difference_ci_upper = Column(Float)

    # Binary outcomes
    intervention_events = Column(Integer)
    intervention_total = Column(Integer)
    control_events = Column(Integer)
    control_total = Column(Integer)
    odds_ratio = Column(Float)
    odds_ratio_ci_lower = Column(Float)
    odds_ratio_ci_upper = Column(Float)
    risk_ratio = Column(Float)
    risk_ratio_ci_lower = Column(Float)
    risk_ratio_ci_upper = Column(Float)

    # Time-to-event outcomes
    hazard_ratio = Column(Float)
    hazard_ratio_ci_lower = Column(Float)
    hazard_ratio_ci_upper = Column(Float)

    # P-value
    p_value = Column(Float)

    # Standardized effect size (computed)
    effect_size = Column(Float)  # SMD, log(OR), log(RR), log(HR)
    effect_size_se = Column(Float)  # Standard error
    effect_size_type = Column(String(50))  # smd, log_or, log_rr, log_hr

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    study = relationship("Study", back_populates="outcomes")


class Analysis(Base):
    """Meta-analysis results."""

    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)

    # Analysis configuration
    name = Column(String(500), nullable=False)
    outcome_name = Column(String(500), nullable=False)
    effect_measure = Column(String(50))  # SMD, OR, RR, HR, MD
    model = Column(String(50))  # fixed, random

    # Included studies
    study_ids = Column(JSON)  # List of study IDs

    # Results
    pooled_effect = Column(Float)
    pooled_effect_ci_lower = Column(Float)
    pooled_effect_ci_upper = Column(Float)
    pooled_effect_p_value = Column(Float)

    # Heterogeneity
    q_statistic = Column(Float)
    q_p_value = Column(Float)
    i_squared = Column(Float)
    tau_squared = Column(Float)
    prediction_interval_lower = Column(Float)
    prediction_interval_upper = Column(Float)

    # Publication bias
    egger_intercept = Column(Float)
    egger_p_value = Column(Float)
    trim_fill_adjusted_effect = Column(Float)
    trim_fill_studies_imputed = Column(Integer)

    # Individual study results
    study_results = Column(JSON)  # List of {study_id, effect, se, weight, ci_lower, ci_upper}

    # Subgroup analyses
    subgroup_results = Column(JSON)

    # Sensitivity analyses
    sensitivity_results = Column(JSON)  # Leave-one-out results

    # Visualization paths
    forest_plot_path = Column(String(1000))
    funnel_plot_path = Column(String(1000))

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="analyses")


# Database engine and session
_engine = None
_SessionLocal = None


def get_engine():
    """Get or create database engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
        )
    return _engine


def get_session_local():
    """Get or create session factory."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SessionLocal


def create_tables():
    """Create all database tables."""
    Base.metadata.create_all(bind=get_engine())


def get_db() -> Generator[Session, None, None]:
    """Dependency for getting database session."""
    SessionLocal = get_session_local()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
