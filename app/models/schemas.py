"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ============== Project Schemas ==============


class ProjectCreate(BaseModel):
    """Schema for creating a new project."""

    name: str = Field(..., min_length=1, max_length=500)
    research_question: str = Field(..., min_length=10)
    description: Optional[str] = None
    # Review type determines screening behavior:
    # - meta_analysis: excludes other meta-analyses/reviews to avoid double-counting patients
    # - systematic_review: may include reviews as evidence sources
    review_type: str = Field(
        default="meta_analysis",
        pattern="^(systematic_review|meta_analysis)$",
        description="Type of review: 'meta_analysis' (excludes reviews) or 'systematic_review' (may include reviews)"
    )
    inclusion_criteria: Optional[List[str]] = None
    exclusion_criteria: Optional[List[str]] = None


class ProjectUpdate(BaseModel):
    """Schema for updating a project."""

    name: Optional[str] = Field(None, min_length=1, max_length=500)
    research_question: Optional[str] = Field(None, min_length=10)
    description: Optional[str] = None
    review_type: Optional[str] = Field(
        None,
        pattern="^(systematic_review|meta_analysis)$"
    )
    inclusion_criteria: Optional[List[str]] = None
    exclusion_criteria: Optional[List[str]] = None
    status: Optional[str] = None


class ProjectResponse(BaseModel):
    """Schema for project response."""

    id: int
    name: str
    research_question: str
    description: Optional[str]
    review_type: str  # systematic_review or meta_analysis
    inclusion_criteria: Optional[List[str]]
    exclusion_criteria: Optional[List[str]]
    pico: Optional[Dict[str, Any]]
    status: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# ============== Search Schemas ==============


class SearchStrategyRequest(BaseModel):
    """Request to generate search strategy."""

    research_question: str


class SearchStrategyResponse(BaseModel):
    """Generated search strategy."""

    pico: Dict[str, Any]
    mesh_terms: Dict[str, List[str]]
    keywords: Dict[str, List[str]]
    pubmed_query: str
    cochrane_query: str


class SearchCreate(BaseModel):
    """Schema for creating a search."""

    project_id: int
    database: str = Field(..., pattern="^(pubmed|cochrane)$")
    query: str
    mesh_terms: Optional[Dict[str, List[str]]] = None
    keywords: Optional[Dict[str, List[str]]] = None


class SearchResponse(BaseModel):
    """Schema for search response."""

    id: int
    project_id: int
    database: str
    query: str
    search_date: datetime
    total_results: int
    fetched_results: int
    mesh_terms: Optional[Dict[str, List[str]]]
    keywords: Optional[Dict[str, List[str]]]
    created_at: datetime

    class Config:
        from_attributes = True


class ExecuteSearchRequest(BaseModel):
    """Request to execute a literature search."""

    project_id: int
    database: str = Field(..., pattern="^(pubmed|cochrane|both)$")
    query: Optional[str] = None  # If not provided, use generated strategy
    # Default to PubMed's ceiling so the COMPLETE result set is fetched unless the caller
    # deliberately narrows it. Capping below the true hit count silently drops eligible
    # studies (and PubMed returns most-recent first, so the dropped ones skew older).
    max_results: int = Field(default=10000, ge=1, le=10000)
    # Optional publication-date range (YYYY/MM/DD or YYYY). Restricts the search window.
    date_from: Optional[str] = None
    date_to: Optional[str] = None


# ============== Article Schemas ==============


class ArticleCreate(BaseModel):
    """Schema for creating an article."""

    project_id: int
    pmid: Optional[str] = None
    doi: Optional[str] = None
    cochrane_id: Optional[str] = None
    title: str
    abstract: Optional[str] = None
    authors: Optional[List[str]] = None
    journal: Optional[str] = None
    year: Optional[int] = None
    publication_date: Optional[str] = None
    source_database: str


class ArticleResponse(BaseModel):
    """Schema for article response."""

    id: int
    project_id: int
    pmid: Optional[str]
    doi: Optional[str]
    cochrane_id: Optional[str]
    title: str
    abstract: Optional[str]
    authors: Optional[List[str]]
    journal: Optional[str]
    year: Optional[int]
    publication_date: Optional[str]
    source_database: Optional[str]
    similarity_score: Optional[float]
    is_duplicate: bool
    created_at: datetime

    class Config:
        from_attributes = True


class ArticleWithScreening(ArticleResponse):
    """Article with screening information."""

    screening: Optional["ScreeningResponse"] = None


# ============== Screening Schemas ==============


class ScreeningCreate(BaseModel):
    """Schema for requesting AI screening of an article."""

    inclusion_criteria: Optional[List[str]] = None
    exclusion_criteria: Optional[List[str]] = None
    research_question: Optional[str] = None


class ScreeningResult(BaseModel):
    """Schema for AI screening result."""

    article_id: int
    ai_decision: str = Field(..., pattern="^(include|exclude|maybe)$")
    ai_confidence: int = Field(..., ge=0, le=100)
    ai_reasoning: str
    ai_study_type: Optional[str] = None
    ai_relevant_criteria: Optional[List[str]] = None
    ai_red_flags: Optional[List[str]] = None


class ScreeningUpdate(BaseModel):
    """Schema for updating a screening (user decision)."""

    user_decision: str = Field(..., pattern="^(include|exclude)$")
    user_notes: Optional[str] = None


class ScreeningResponse(BaseModel):
    """Schema for screening response."""

    id: int
    article_id: int
    ai_decision: Optional[str]
    ai_confidence: Optional[int]
    ai_reasoning: Optional[str]
    ai_study_type: Optional[str]
    ai_relevant_criteria: Optional[List[str]]
    ai_red_flags: Optional[List[str]]
    ai_exclusion_reason: Optional[str] = None
    ai_model: Optional[str] = None
    has_abstract: Optional[bool] = None
    screening_error: Optional[bool] = None
    user_decision: Optional[str]
    user_notes: Optional[str]
    final_decision: Optional[str]
    screened_at: datetime
    reviewed_at: Optional[datetime]

    class Config:
        from_attributes = True


class BatchScreenRequest(BaseModel):
    """Request for batch screening."""

    article_ids: Optional[List[int]] = None  # If None, screen all unscreened
    inclusion_criteria: Optional[List[str]] = None
    exclusion_criteria: Optional[List[str]] = None
    research_question: Optional[str] = None
    batch_size: int = Field(default=10, ge=1, le=50)


class SeedCheckRequest(BaseModel):
    """Known-eligible ('seed') articles to validate search + screening recall against."""

    pmids: List[str] = Field(..., min_length=1)


class FullTextDecisionUpdate(BaseModel):
    """Human override at the full-text screening stage."""

    user_decision: str = Field(..., pattern="^(include|exclude)$")
    notes: Optional[str] = None


class ReviewerDecisionRequest(BaseModel):
    """One independent human reviewer's screening decision for an article."""

    article_id: int
    reviewer: str = Field(..., min_length=1)
    decision: str = Field(..., pattern="^(include|exclude)$")
    notes: Optional[str] = None


class KappaRequest(BaseModel):
    """Compute inter-rater agreement between two reviewers."""

    reviewer_a: str
    reviewer_b: str


class ManualArticleRequest(BaseModel):
    """Manually add an article to a project (by PMID, or by supplying metadata)."""

    pmid: Optional[str] = None
    # Manual metadata (used when pmid is not supplied)
    title: Optional[str] = None
    abstract: Optional[str] = None
    authors: Optional[List[str]] = None
    journal: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    # If true, mark this article include at title/abstract stage right away.
    mark_included: bool = True


class ExcludeAuditRequest(BaseModel):
    """Sample-based audit of excluded articles to estimate the false-exclusion rate."""

    sample_size: int = Field(default=50, ge=5, le=500)


class ConfirmInclusionRequest(BaseModel):
    """Confirm the FINAL set of articles to include in the analysis (extraction gate)."""

    article_ids: List[int] = Field(..., min_length=1)


class PublishedOutcome(BaseModel):
    name: str
    effect: float
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None


class ValidateRequest(BaseModel):
    """Validate a run against a known-answer gold standard."""

    gold_pmids: List[str] = Field(..., min_length=1)
    published_outcomes: Optional[List[PublishedOutcome]] = None


class BenchmarkRequest(BaseModel):
    """Run a published review end-to-end and measure agreement against its known includes."""

    name: str
    research_question: str = Field(..., min_length=10)
    inclusion_criteria: Optional[List[str]] = None
    exclusion_criteria: Optional[List[str]] = None
    gold_included_pmids: List[str] = Field(..., min_length=1)
    max_results: int = Field(default=2000, ge=1, le=10000)


# ============== Study Schemas ==============


class StudyCreate(BaseModel):
    """Schema for creating a study."""

    project_id: int
    article_id: Optional[int] = None
    pdf_filename: Optional[str] = None
    pdf_path: Optional[str] = None


class StudyUpdate(BaseModel):
    """Schema for updating study extracted data."""

    first_author: Optional[str] = None
    year: Optional[int] = None
    journal: Optional[str] = None
    study_design: Optional[str] = None
    country: Optional[str] = None
    setting: Optional[str] = None
    registration_id: Optional[str] = None

    total_n: Optional[int] = None
    intervention_n: Optional[int] = None
    control_n: Optional[int] = None
    mean_age: Optional[float] = None
    percent_female: Optional[float] = None

    intervention_name: Optional[str] = None
    intervention_dose: Optional[str] = None
    intervention_duration: Optional[str] = None
    intervention_delivery: Optional[str] = None

    comparator_type: Optional[str] = None
    comparator_details: Optional[str] = None

    follow_up_duration: Optional[str] = None

    rob_randomization: Optional[str] = None
    rob_deviations: Optional[str] = None
    rob_missing_data: Optional[str] = None
    rob_measurement: Optional[str] = None
    rob_selection: Optional[str] = None
    rob_overall: Optional[str] = None
    rob_notes: Optional[str] = None

    extraction_verified: Optional[bool] = None


class StudyResponse(BaseModel):
    """Schema for study response."""

    id: int
    project_id: int
    article_id: Optional[int]
    pdf_filename: Optional[str]

    first_author: Optional[str]
    year: Optional[int]
    journal: Optional[str]
    study_design: Optional[str]
    country: Optional[str]
    setting: Optional[str]
    registration_id: Optional[str]

    total_n: Optional[int]
    intervention_n: Optional[int]
    control_n: Optional[int]
    mean_age: Optional[float]
    percent_female: Optional[float]

    intervention_name: Optional[str]
    intervention_dose: Optional[str]
    intervention_duration: Optional[str]
    intervention_delivery: Optional[str]

    comparator_type: Optional[str]
    comparator_details: Optional[str]

    follow_up_duration: Optional[str]

    rob_randomization: Optional[str]
    rob_deviations: Optional[str]
    rob_missing_data: Optional[str]
    rob_measurement: Optional[str]
    rob_selection: Optional[str]
    rob_overall: Optional[str]
    rob_notes: Optional[str]

    extraction_verified: bool
    created_at: datetime
    updated_at: datetime

    outcomes: List["OutcomeResponse"] = []

    class Config:
        from_attributes = True


# ============== Outcome Schemas ==============


class OutcomeCreate(BaseModel):
    """Schema for creating an outcome."""

    study_id: int
    name: str
    name_standardized: Optional[str] = None
    definition: Optional[str] = None
    timepoint: Optional[str] = None
    result_type: str = Field(..., pattern="^(continuous|binary|time_to_event)$")

    # Continuous
    intervention_mean: Optional[float] = None
    intervention_sd: Optional[float] = None
    intervention_n: Optional[int] = None
    control_mean: Optional[float] = None
    control_sd: Optional[float] = None
    control_n: Optional[int] = None
    mean_difference: Optional[float] = None
    mean_difference_ci_lower: Optional[float] = None
    mean_difference_ci_upper: Optional[float] = None

    # Binary
    intervention_events: Optional[int] = None
    intervention_total: Optional[int] = None
    control_events: Optional[int] = None
    control_total: Optional[int] = None
    odds_ratio: Optional[float] = None
    odds_ratio_ci_lower: Optional[float] = None
    odds_ratio_ci_upper: Optional[float] = None
    risk_ratio: Optional[float] = None
    risk_ratio_ci_lower: Optional[float] = None
    risk_ratio_ci_upper: Optional[float] = None

    # Time-to-event
    hazard_ratio: Optional[float] = None
    hazard_ratio_ci_lower: Optional[float] = None
    hazard_ratio_ci_upper: Optional[float] = None

    p_value: Optional[float] = None


class OutcomeUpdate(BaseModel):
    """Schema for updating an outcome."""

    name: Optional[str] = None
    name_standardized: Optional[str] = None
    definition: Optional[str] = None
    timepoint: Optional[str] = None
    result_type: Optional[str] = None

    intervention_mean: Optional[float] = None
    intervention_sd: Optional[float] = None
    intervention_n: Optional[int] = None
    control_mean: Optional[float] = None
    control_sd: Optional[float] = None
    control_n: Optional[int] = None
    mean_difference: Optional[float] = None
    mean_difference_ci_lower: Optional[float] = None
    mean_difference_ci_upper: Optional[float] = None

    intervention_events: Optional[int] = None
    intervention_total: Optional[int] = None
    control_events: Optional[int] = None
    control_total: Optional[int] = None
    odds_ratio: Optional[float] = None
    odds_ratio_ci_lower: Optional[float] = None
    odds_ratio_ci_upper: Optional[float] = None
    risk_ratio: Optional[float] = None
    risk_ratio_ci_lower: Optional[float] = None
    risk_ratio_ci_upper: Optional[float] = None

    hazard_ratio: Optional[float] = None
    hazard_ratio_ci_lower: Optional[float] = None
    hazard_ratio_ci_upper: Optional[float] = None

    p_value: Optional[float] = None


class OutcomeResponse(BaseModel):
    """Schema for outcome response."""

    id: int
    study_id: int
    name: str
    name_standardized: Optional[str]
    definition: Optional[str]
    timepoint: Optional[str]
    result_type: Optional[str]

    intervention_mean: Optional[float]
    intervention_sd: Optional[float]
    intervention_n: Optional[int]
    control_mean: Optional[float]
    control_sd: Optional[float]
    control_n: Optional[int]
    mean_difference: Optional[float]
    mean_difference_ci_lower: Optional[float]
    mean_difference_ci_upper: Optional[float]

    intervention_events: Optional[int]
    intervention_total: Optional[int]
    control_events: Optional[int]
    control_total: Optional[int]
    odds_ratio: Optional[float]
    odds_ratio_ci_lower: Optional[float]
    odds_ratio_ci_upper: Optional[float]
    risk_ratio: Optional[float]
    risk_ratio_ci_lower: Optional[float]
    risk_ratio_ci_upper: Optional[float]

    hazard_ratio: Optional[float]
    hazard_ratio_ci_lower: Optional[float]
    hazard_ratio_ci_upper: Optional[float]

    p_value: Optional[float]

    effect_size: Optional[float]
    effect_size_se: Optional[float]
    effect_size_type: Optional[str]

    created_at: datetime

    class Config:
        from_attributes = True


# ============== Analysis Schemas ==============


class AnalysisCreate(BaseModel):
    """Schema for creating an analysis."""

    project_id: int
    name: str
    outcome_name: str
    effect_measure: str = Field(..., pattern="^(SMD|OR|RR|HR|MD)$")
    model: str = Field(default="random", pattern="^(fixed|random)$")
    study_ids: List[int]


class AnalysisResponse(BaseModel):
    """Schema for analysis response."""

    id: int
    project_id: int
    name: str
    outcome_name: str
    effect_measure: str
    model: str

    study_ids: List[int]

    pooled_effect: Optional[float]
    pooled_effect_ci_lower: Optional[float]
    pooled_effect_ci_upper: Optional[float]
    pooled_effect_p_value: Optional[float]

    q_statistic: Optional[float]
    q_p_value: Optional[float]
    i_squared: Optional[float]
    tau_squared: Optional[float]
    prediction_interval_lower: Optional[float]
    prediction_interval_upper: Optional[float]

    egger_intercept: Optional[float]
    egger_p_value: Optional[float]
    trim_fill_adjusted_effect: Optional[float]
    trim_fill_studies_imputed: Optional[int]

    study_results: Optional[List[Dict[str, Any]]]
    subgroup_results: Optional[Dict[str, Any]]
    sensitivity_results: Optional[List[Dict[str, Any]]]

    forest_plot_path: Optional[str]
    funnel_plot_path: Optional[str]

    created_at: datetime

    class Config:
        from_attributes = True


# ============== Report Schemas ==============


class PRISMAData(BaseModel):
    """PRISMA flow diagram data."""

    identification: Dict[str, int]  # {database: count}
    duplicates_removed: int
    screened: int
    excluded_screening: int
    full_text_assessed: int
    excluded_full_text: int
    excluded_reasons: Dict[str, int]
    included: int


class ReportRequest(BaseModel):
    """Request for report generation."""

    project_id: int
    include_methods: bool = True
    include_results: bool = True
    include_prisma: bool = True
    include_forest_plots: bool = True
    include_tables: bool = True
    format: str = Field(default="docx", pattern="^(docx|pdf|html)$")


class ReportResponse(BaseModel):
    """Report generation response."""

    project_id: int
    report_path: str
    prisma_path: Optional[str]
    tables: List[str]
    figures: List[str]
    created_at: datetime


# ============== Question Validation Schemas ==============


class QuestionValidationRequest(BaseModel):
    """Request for research question validation."""

    research_question: str = Field(..., min_length=10)
    check_similarity: bool = True


class QuestionValidationResponse(BaseModel):
    """Research question validation response."""

    pico_scores: Dict[str, int]
    quality_scores: Dict[str, int]
    overall_score: int
    is_valid: bool
    issues: List[str]
    suggestions: List[Dict[str, str]]
    recommended_review_type: Optional[str]
    pico_extracted: Optional[Dict[str, Any]]
    feedback_message: str
    similar_projects: Optional[List[Dict[str, Any]]] = None


class QuestionImprovementRequest(BaseModel):
    """Request for question improvement suggestions."""

    research_question: str = Field(..., min_length=10)
    specific_issue: Optional[str] = None


# ============== Enhanced Search Schemas ==============


class SearchFiltersRequest(BaseModel):
    """Search filters for literature search."""

    date_from: Optional[str] = None  # YYYY/MM/DD
    date_to: Optional[str] = None  # YYYY/MM/DD
    publication_types: Optional[List[str]] = None  # ["RCT", "Meta-Analysis", etc.]
    languages: Optional[List[str]] = Field(default=["English"])
    humans_only: bool = True


class EnhancedSearchRequest(BaseModel):
    """Request for enhanced literature search."""

    project_id: int
    databases: List[str] = Field(
        default=["pubmed"],
        description="Databases to search. PubMed is the primary source for medical systematic reviews."
    )
    query: Optional[str] = None
    max_results: int = Field(default=1000, ge=1, le=10000)
    filters: Optional[SearchFiltersRequest] = None
    deduplicate: bool = True


class DeduplicationResult(BaseModel):
    """Result of article deduplication."""

    total_articles: int
    duplicates_found: int
    duplicates_by_method: Dict[str, int]
    retained_articles: int


# ============== Vision Extraction Schemas ==============


class VisionExtractionRequest(BaseModel):
    """Request for vision-based PDF extraction."""

    extraction_type: str = Field(
        default="full",
        pattern="^(full|tables_only|outcomes_only)$"
    )
    verify_extraction: bool = True


class VisionExtractionResponse(BaseModel):
    """Response from vision-based extraction."""

    study_id: int
    extraction_complete: bool
    outcomes_extracted: int
    tables_extracted: int
    verification: Dict[str, Any]
    extraction_notes: Optional[str]


# ============== Advanced Analysis Schemas ==============


class BayesianAnalysisRequest(BaseModel):
    """Request for Bayesian meta-analysis."""

    project_id: int
    name: str
    outcome_name: str
    effect_measure: str = Field(..., pattern="^(SMD|OR|RR|HR|MD)$")
    study_ids: List[int]
    prior_mu: float = 0.0
    prior_tau: float = 1.0
    n_iterations: int = Field(default=10000, ge=1000, le=100000)
    n_burnin: int = Field(default=2000, ge=100, le=20000)


class BayesianAnalysisResponse(BaseModel):
    """Response from Bayesian meta-analysis."""

    posterior_mean: float
    posterior_sd: float
    credible_interval_lower: float
    credible_interval_upper: float
    posterior_tau: float
    probability_positive: float
    probability_clinically_significant: Optional[float]
    diagnostics: Dict[str, Any]
    convergence_met: bool


class OutlierDetectionRequest(BaseModel):
    """Request for outlier detection in meta-analysis."""

    analysis_id: int
    methods: List[str] = Field(
        default=["cooks_distance", "dfbetas", "studentized_residuals"],
        description="Methods to use for outlier detection"
    )
    threshold_cooks: float = Field(default=1.0, gt=0)
    threshold_dfbetas: float = Field(default=1.0, gt=0)


class OutlierDetectionResponse(BaseModel):
    """Response from outlier detection."""

    outliers: List[Dict[str, Any]]
    influential_studies: List[Dict[str, Any]]
    diagnostics: Dict[str, Any]
    recommendations: List[str]


# ============== Interactive Visualization Schemas ==============


class InteractivePlotRequest(BaseModel):
    """Request for interactive plot generation."""

    analysis_id: int
    plot_type: str = Field(
        ...,
        pattern="^(forest|funnel|cumulative|labbe|subgroup)$"
    )
    include_subgroups: bool = False
    subgroup_variable: Optional[str] = None


class InteractivePlotResponse(BaseModel):
    """Response with interactive plot."""

    plot_html: str
    plot_json: Optional[Dict[str, Any]]
    summary: Dict[str, Any]


# ============== GRADE Assessment Schemas ==============


class GRADEAssessmentRequest(BaseModel):
    """Request for GRADE assessment."""

    project_id: int
    outcome_names: List[str]
    analysis_ids: List[int]
    is_rct: bool = True


class GRADEDomainAssessment(BaseModel):
    """Assessment for a single GRADE domain."""

    rating: str
    downgrade: int
    explanation: str


class GRADEOutcomeAssessment(BaseModel):
    """GRADE assessment for a single outcome."""

    outcome: str
    starting_quality: str
    domains: Dict[str, GRADEDomainAssessment]
    total_downgrades: int
    final_quality: str
    final_level: int
    summary: str


class GRADEAssessmentResponse(BaseModel):
    """Complete GRADE assessment response."""

    project_id: int
    assessments: List[GRADEOutcomeAssessment]
    evidence_profile: Dict[str, Any]
    summary_of_findings_table: Optional[str]


# ============== Enhanced Report Schemas ==============


class EnhancedReportRequest(BaseModel):
    """Request for enhanced report generation."""

    project_id: int
    include_methods: bool = True
    include_results: bool = True
    include_prisma: bool = True
    include_forest_plots: bool = True
    include_tables: bool = True
    include_grade: bool = True
    include_bibliography: bool = True
    bibliography_format: str = Field(
        default="apa",
        pattern="^(apa|vancouver|harvard)$"
    )
    include_structured_abstract: bool = True
    format: str = Field(default="docx", pattern="^(docx|pdf|html)$")


class EnhancedReportResponse(BaseModel):
    """Enhanced report generation response."""

    project_id: int
    report_path: str
    prisma_path: Optional[str]
    grade_table_path: Optional[str]
    bibliography_path: Optional[str]
    abstract: Optional[str]
    tables: List[str]
    figures: List[str]
    created_at: datetime


# Update forward references
ArticleWithScreening.model_rebuild()
StudyResponse.model_rebuild()
