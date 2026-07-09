"""
Application configuration and settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # API Keys
    anthropic_api_key: str
    openai_api_key: str
    # NCBI API key for PubMed (free, get at https://www.ncbi.nlm.nih.gov/account/settings/)
    # With key: 10 requests/sec | Without: 3 requests/sec
    ncbi_api_key: Optional[str] = None

    # Database
    database_url: str = "sqlite:///./data/reviews.db"

    # Application
    debug: bool = False
    log_level: str = "INFO"
    allowed_origins: List[str] = ["http://127.0.0.1:8000", "http://localhost:8000"]
    app_api_keys: str = ""
    enable_experimental_methods: bool = False
    enable_ai_narrative_drafts: bool = False
    run_migrations_on_startup: bool = True
    max_upload_bytes: int = 50 * 1024 * 1024

    # Rate limiting (PubMed: 10/sec with API key, 3/sec without)
    pubmed_requests_per_second: int = 10  # Assumes API key; PubMedClient adjusts if missing
    claude_requests_per_minute: int = 50
    openai_requests_per_minute: int = 3000

    # AI Models
    claude_model: str = "claude-sonnet-4-20250514"  # Will be overridden by env or use claude-3-5-sonnet-20241022
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Paths
    upload_dir: Path = Path("data/uploads")
    output_dir: Path = Path("data/outputs")

    # Screening thresholds
    auto_include_confidence: int = 70
    auto_exclude_confidence: int = 90

@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Claude prompts
SEARCH_STRATEGY_PROMPT = """
Generate a systematic review search strategy for:
"{research_question}"

1. PICO EXTRACTION
   - Population: [who - the patient group or condition]
   - Intervention: [what treatment/exposure]
   - Comparison: [comparator - control/placebo/alternative treatment]
   - Outcome: [measured outcomes]

2. SEARCH TERMS
   For each PICO element, provide:
   - MeSH terms (with [MeSH Terms] notation for PubMed)
   - Free-text keywords (with * truncation where appropriate)
   - Synonyms and variations

3. PUBMED SEARCH QUERY
   Construct Boolean query combining:
   - (Population terms) AND
   - (Intervention terms) AND
   - (Comparison terms - if specific) AND
   - (Outcome terms)
   Use appropriate field tags: [MeSH Terms], [Title/Abstract], [tiab]

4. COCHRANE SEARCH QUERY
   Similar structure adapted for Cochrane Library syntax

Return ONLY valid JSON with this exact structure:
{{
  "pico": {{
    "population": "description",
    "intervention": "description",
    "comparison": "description",
    "outcomes": ["outcome1", "outcome2"]
  }},
  "mesh_terms": {{
    "population": ["term1", "term2"],
    "intervention": ["term1", "term2"],
    "outcome": ["term1", "term2"]
  }},
  "keywords": {{
    "population": ["keyword1", "keyword2"],
    "intervention": ["keyword1", "keyword2"],
    "outcome": ["keyword1", "keyword2"]
  }},
  "pubmed_query": "full boolean search query for PubMed",
  "cochrane_query": "full search query for Cochrane"
}}
"""

SCREENING_PROMPT = """
Screen this article for inclusion in a systematic review.

RESEARCH QUESTION: {question}

INCLUSION CRITERIA:
{inclusion_criteria}

EXCLUSION CRITERIA:
{exclusion_criteria}

ARTICLE TO SCREEN:
Title: {title}
Abstract: {abstract}
Authors: {authors}
Year: {year}
Journal: {journal}

Based on the title and abstract, determine if this article should be included in the systematic review.

Return ONLY valid JSON with this exact structure:
{{
  "decision": "include" | "exclude" | "maybe",
  "confidence": <number 0-100>,
  "reasoning": "brief explanation of decision",
  "relevant_criteria": ["list of applicable inclusion/exclusion criteria"],
  "study_type": "RCT" | "cohort" | "case-control" | "cross-sectional" | "case-report" | "review" | "meta-analysis" | "other" | "unclear",
  "red_flags": ["any concerns about the study"]
}}
"""

EXTRACTION_PROMPT = """
Extract structured data from this clinical study for meta-analysis.

STUDY TEXT:
{study_text}

Extract the following information:

1. STUDY METADATA
   - First author's last name
   - Publication year
   - Journal name
   - PMID (if available)
   - Study design (RCT/Cohort/Case-control/Cross-sectional/Other)
   - Country/Countries
   - Setting (hospital, community, etc.)
   - Trial registration ID (if available)

2. POPULATION
   - Total sample size (N)
   - Intervention group N
   - Control group N
   - Key inclusion criteria
   - Key exclusion criteria
   - Mean age (or median with IQR)
   - Percentage female
   - Key baseline characteristics

3. INTERVENTION & COMPARATOR
   - Intervention name
   - Intervention dose/intensity
   - Intervention duration
   - Intervention delivery method
   - Comparator type (placebo/active/usual care)
   - Comparator details
   - Follow-up duration

4. OUTCOMES (extract ALL reported outcomes)
   For each outcome, provide:
   - Outcome name (standardized)
   - Outcome definition/measurement method
   - Timepoint of measurement
   - Results format and values:
     * For continuous outcomes: mean ± SD for each group, OR mean difference with 95% CI
     * For binary outcomes: events/N for each group, OR odds ratio/risk ratio with 95% CI
     * For time-to-event: hazard ratio with 95% CI
   - p-value (if reported)

5. RISK OF BIAS (Cochrane RoB 2.0 for RCTs, or appropriate tool)
   Rate each domain as: "low" | "some_concerns" | "high" | "unclear"
   - Randomization process
   - Deviations from intervention
   - Missing outcome data
   - Outcome measurement
   - Selection of reported result
   - Overall risk of bias

Return ONLY valid JSON with this structure:
{{
  "metadata": {{
    "first_author": "string",
    "year": number,
    "journal": "string",
    "pmid": "string or null",
    "study_design": "string",
    "country": "string",
    "setting": "string",
    "registration_id": "string or null"
  }},
  "population": {{
    "total_n": number,
    "intervention_n": number,
    "control_n": number,
    "inclusion_criteria": ["list"],
    "exclusion_criteria": ["list"],
    "mean_age": number or null,
    "percent_female": number or null,
    "baseline_characteristics": {{}}
  }},
  "intervention": {{
    "name": "string",
    "dose": "string",
    "duration": "string",
    "delivery": "string"
  }},
  "comparator": {{
    "type": "string",
    "details": "string"
  }},
  "follow_up_duration": "string",
  "outcomes": [
    {{
      "name": "string",
      "definition": "string",
      "timepoint": "string",
      "result_type": "continuous" | "binary" | "time_to_event",
      "intervention_result": {{}},
      "control_result": {{}},
      "effect_estimate": {{}},
      "p_value": number or null
    }}
  ],
  "risk_of_bias": {{
    "randomization": "string",
    "deviations": "string",
    "missing_data": "string",
    "measurement": "string",
    "selection": "string",
    "overall": "string",
    "notes": "string"
  }},
  "extraction_notes": "any uncertainties or assumptions made"
}}
"""

REPORT_METHODS_PROMPT = """
Write a Methods section for a systematic review manuscript based on this information:

RESEARCH QUESTION: {research_question}

SEARCH STRATEGY:
{search_strategy}

DATABASES SEARCHED: {databases}
SEARCH DATE: {search_date}

INCLUSION CRITERIA:
{inclusion_criteria}

EXCLUSION CRITERIA:
{exclusion_criteria}

SCREENING PROCESS:
- Total articles identified: {total_identified}
- Duplicates removed: {duplicates_removed}
- Screened at title/abstract: {screened}
- Excluded at title/abstract: {excluded_abstract}
- Full-text assessed: {full_text_assessed}
- Excluded at full-text: {excluded_full_text}
- Studies included: {included}

DATA EXTRACTION:
{extraction_details}

STATISTICAL METHODS:
{statistical_methods}

Write a comprehensive Methods section following PRISMA guidelines. Include:
1. Search strategy
2. Eligibility criteria
3. Study selection process
4. Data extraction process
5. Risk of bias assessment
6. Statistical analysis methods

Write in academic third-person passive voice. Be specific and reproducible.
"""

REPORT_RESULTS_PROMPT = """
Write a Results section for a systematic review manuscript based on this data:

STUDY SELECTION:
{prisma_numbers}

STUDY CHARACTERISTICS:
{study_characteristics}

RISK OF BIAS SUMMARY:
{risk_of_bias_summary}

META-ANALYSIS RESULTS:
{meta_analysis_results}

HETEROGENEITY:
{heterogeneity}

SUBGROUP ANALYSES:
{subgroup_analyses}

SENSITIVITY ANALYSES:
{sensitivity_analyses}

PUBLICATION BIAS:
{publication_bias}

Write a comprehensive Results section following PRISMA guidelines. Include:
1. Study selection summary
2. Study characteristics summary
3. Risk of bias across studies
4. Results of meta-analyses
5. Additional analyses

Reference tables and figures as appropriate (e.g., "Table 1", "Figure 2").
Write in academic third-person passive voice with precise statistical reporting.
"""
