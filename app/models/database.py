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


class User(Base):
    """A registered user (owner of projects)."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    name = Column(String(200))
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Project(Base):
    """Systematic review project."""

    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), index=True)  # multi-tenancy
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

    # Full text (uploaded by the human for the full-text screening stage)
    fulltext_path = Column(String(500))
    fulltext_filename = Column(String(300))
    full_text = Column(Text)

    # Provenance: True if the reviewer added this article by hand (not from search)
    manually_added = Column(Boolean, default=False)

    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="articles")
    screening = relationship("Screening", back_populates="article", uselist=False,
                             cascade="all, delete-orphan")
    duplicate_of = relationship("Article", remote_side=[id])


class Screening(Base):
    """Title/abstract screening decision."""

    __tablename__ = "screenings"

    id = Column(Integer, primary_key=True, index=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False, unique=True)

    # AI Decision (advisory only — the human reviewer has final say)
    ai_decision = Column(String(20))  # include, exclude, maybe
    ai_confidence = Column(Integer)  # 0-100
    ai_reasoning = Column(Text)
    ai_study_type = Column(String(50))
    ai_relevant_criteria = Column(JSON)  # List of criteria
    ai_red_flags = Column(JSON)  # List of concerns
    ai_exclusion_reason = Column(String(50))  # PICO category when decision=exclude: population/intervention/comparator/outcome/design/other
    ai_model = Column(String(80))  # audit: model that produced this decision
    has_abstract = Column(Boolean, default=True)  # False -> screened on title only
    screening_error = Column(Boolean, default=False)  # True -> API/parse error, needs human review

    # User Decision (title/abstract stage)
    user_decision = Column(String(20))  # include, exclude
    user_notes = Column(Text)

    # Final decision (user overrides AI) — title/abstract stage
    final_decision = Column(String(20))  # include, exclude

    # ---- Full-text screening stage (second stage; PRISMA) ----
    ft_decision = Column(String(20))          # AI full-text recommendation
    ft_confidence = Column(Integer)
    ft_reasoning = Column(Text)
    ft_exclusion_reason = Column(String(50))  # PICOS category
    ft_model = Column(String(80))
    ft_screened_at = Column(DateTime)
    user_ft_decision = Column(String(20))     # human override at full-text stage
    ft_final_decision = Column(String(20))    # resolved full-text decision

    # ---- Final confirmation gate (human locks the analysis set before extraction) ----
    confirmed_for_analysis = Column(Boolean, default=False)
    confirmed_at = Column(DateTime)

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

    # Provenance — WHERE in the paper each number came from, so the reviewer can verify.
    source_type = Column(String(50))       # results_text | table | figure | abstract
    source_location = Column(String(300))  # e.g. "Table 2", "Figure 3B", "Results, para 4"
    source_quote = Column(Text)            # verbatim text supporting the extracted numbers
    events_derived = Column(Boolean, default=False)  # True if events back-calculated from %

    # Dual-extraction verification: flagged when two independent passes disagree.
    needs_verification = Column(Boolean, default=False)
    discrepancy_note = Column(Text)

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


class UsageEvent(Base):
    """One LLM call's token usage, for cost/usage tracking."""

    __tablename__ = "usage_events"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    kind = Column(String(40))          # screening | extraction | report | search_strategy | fulltext | audit
    model = Column(String(80))
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    cache_read_tokens = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


class Job(Base):
    """Durable background job (pragmatic persistent queue without Redis)."""

    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey("projects.id"))
    kind = Column(String(40))          # screening | fulltext_screen | analysis | benchmark
    status = Column(String(20), default="queued")  # queued | running | completed | failed
    progress = Column(Integer, default=0)
    total = Column(Integer, default=0)
    result = Column(JSON)
    error = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ReviewerDecision(Base):
    """An INDEPENDENT human reviewer's screening decision (for dual review + Cohen's kappa)."""

    __tablename__ = "reviewer_decisions"

    id = Column(Integer, primary_key=True, index=True)
    article_id = Column(Integer, ForeignKey("articles.id"), nullable=False)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    reviewer = Column(String(120), nullable=False)   # reviewer identifier (name/email)
    decision = Column(String(20))                    # include | exclude
    notes = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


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


def _run_lightweight_migrations(engine):
    """Add columns introduced after initial release to existing SQLite tables.

    Base.metadata.create_all() does not ALTER existing tables, so newly added
    model columns must be backfilled for databases created by older versions.
    """
    from sqlalchemy import text

    additions = {
        "screenings": {
            "ai_exclusion_reason": "VARCHAR(50)",
            "ai_model": "VARCHAR(80)",
            "has_abstract": "BOOLEAN DEFAULT 1",
            "screening_error": "BOOLEAN DEFAULT 0",
            "ft_decision": "VARCHAR(20)",
            "ft_confidence": "INTEGER",
            "ft_reasoning": "TEXT",
            "ft_exclusion_reason": "VARCHAR(50)",
            "ft_model": "VARCHAR(80)",
            "ft_screened_at": "DATETIME",
            "user_ft_decision": "VARCHAR(20)",
            "ft_final_decision": "VARCHAR(20)",
            "confirmed_for_analysis": "BOOLEAN DEFAULT 0",
            "confirmed_at": "DATETIME",
        },
        "articles": {
            "fulltext_path": "VARCHAR(500)",
            "fulltext_filename": "VARCHAR(300)",
            "full_text": "TEXT",
            "manually_added": "BOOLEAN DEFAULT 0",
        },
        "outcomes": {
            "source_type": "VARCHAR(50)",
            "source_location": "VARCHAR(300)",
            "source_quote": "TEXT",
            "events_derived": "BOOLEAN DEFAULT 0",
            "needs_verification": "BOOLEAN DEFAULT 0",
            "discrepancy_note": "TEXT",
        },
        "projects": {
            "owner_id": "INTEGER",
        },
    }

    from sqlalchemy import inspect as _inspect
    inspector = _inspect(engine)

    def _existing_columns(conn, table):
        # DB-agnostic column introspection (works on SQLite and Postgres).
        try:
            return {c["name"] for c in inspector.get_columns(table)}
        except Exception:
            return set()

    with engine.begin() as conn:
        for table, cols in additions.items():
            existing = _existing_columns(conn, table)
            if not existing:
                continue  # table doesn't exist yet; create_all handles it
            for name, ddl in cols.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


def create_tables():
    """Create all database tables and apply lightweight migrations."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _run_lightweight_migrations(engine)


def get_db() -> Generator[Session, None, None]:
    """Dependency for getting database session."""
    SessionLocal = get_session_local()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
