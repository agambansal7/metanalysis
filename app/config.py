"""
Application configuration and settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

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

    # Screening
    # NOTE: AI screening is advisory only — the human reviewer makes the final
    # decision. These confidence values are retained for UI hinting/highlighting.
    auto_include_confidence: int = 70
    auto_exclude_confidence: int = 90
    # Number of concurrent screening API calls (bounded fan-out).
    screening_concurrency: int = 40

    # Two-model cascade: a fast, cheap model screens every article; only uncertain
    # calls are escalated to a stronger model. Big speed/cost win at equal recall.
    screening_model: str = "claude-haiku-4-5-20251001"      # fast first-pass reviewer
    escalation_model: str = "claude-sonnet-5"               # adjudicates uncertain cases
    enable_screening_escalation: bool = True
    # Escalate to the strong model when the fast model says "maybe" OR confidence < this.
    screening_escalate_below_confidence: int = 75
    # Number of articles sent to the model in a single screening call. Default 1
    # (batching OFF): output generation is serial within a call, so batching sacrifices
    # parallelism and is ~3x SLOWER; with prompt caching already cutting input cost, it
    # buys little. Raise only for cost-constrained runs where wall-clock doesn't matter.
    screening_articles_per_call: int = 1
    # Run embedding-based near-duplicate detection before screening.
    screening_dedup: bool = True
    screening_dedup_threshold: float = 0.97

    # Extraction: run two independent passes and flag numeric disagreements for review.
    dual_extraction: bool = True

    # ---- Auth / multi-tenancy ----
    # When True, all project/data endpoints require a valid token and projects are scoped
    # to the authenticated user. Default False keeps the single-user/demo flow working.
    require_auth: bool = False
    jwt_secret: str = "change-me-in-production-use-a-32-byte-random-secret"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24 * 7  # 7 days

    # ---- Background processing ----
    # When a Redis URL is set and use_celery is True, long jobs (screening, analysis) are
    # dispatched to a Celery worker instead of in-process FastAPI BackgroundTasks.
    redis_url: str = ""
    use_celery: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Claude prompts
SEARCH_STRATEGY_PROMPT = """
Generate a systematic review search strategy for:
"{research_question}"

You are an expert systematic-review information specialist. Follow Cochrane search
methodology, whose overriding goal is SENSITIVITY (recall): the search must not miss
eligible studies. Precision is handled later by screening, not by the search string.

1. PICO EXTRACTION
   - Population: [who - the patient group or condition]
   - Intervention: [what treatment/exposure]
   - Comparison: [comparator - control/placebo/alternative treatment]
   - Outcome: [measured outcomes]

2. SEARCH TERMS
   For each concept, provide a WIDE set of:
   - MeSH terms (with [MeSH Terms] notation for PubMed)
   - Free-text keywords in [Title/Abstract], including synonyms, acronyms/abbreviations,
     brand and generic names, spelling variants, and * truncation where appropriate.

3. PUBMED SEARCH QUERY — CRITICAL RULES
   Identify the DISTINCT core concepts of the question (usually the Population/disease and
   the Intervention; sometimes the Population has two facets, e.g. a disease AND a required
   support context). Make each distinct concept its OWN block, and combine the blocks with
   AND. Within a block, OR together all MeSH and free-text synonyms for that ONE concept.
   Aim for 2-3 AND-blocks total.

   Example shape for "drug X in disease Y on support Z":
     (disease Y synonyms)  AND  (support Z synonyms)  AND  (drug X synonyms)
   Do NOT merge two DIFFERENT concepts into one OR-block (e.g. do not write
   "(diseaseY OR supportZ)") — that inflates results with irrelevant records. Distinct
   concepts are joined by AND; only true synonyms of the SAME concept are joined by OR.

   DO NOT, under any circumstances, add an OUTCOME block to the query. Outcome terms
   (mortality, survival, complications, length of stay, etc.) are reported and indexed
   inconsistently; ANDing them silently drops eligible studies. Outcomes are assessed
   during screening, NOT in the search.

   DO NOT add a Comparison block when the comparator is generic (e.g., "placebo",
   "standard care", "control", "alone", "no treatment", "usual care") — that over-restricts.
   Only add a comparison block if the comparator is a SPECIFIC named intervention/device/drug.

   Use field tags [MeSH Terms], [Title/Abstract], [tiab].

4. COCHRANE SEARCH QUERY
   Same concept blocks and the same no-outcome-block rule, adapted to Cochrane syntax.

Note: still extract the outcomes into the "pico" and "keywords" objects below (they are
used by screening and documentation) — just keep them OUT of the query strings.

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
  "pubmed_query": "full boolean search query for PubMed (Population AND Intervention, NO outcome block)",
  "cochrane_query": "full search query for Cochrane (Population AND Intervention, NO outcome block)"
}}
"""

# Screening is split into three parts so the static instructions and the
# per-project criteria can be sent as cacheable prompt-prefix blocks, while
# only the per-article text varies. This cuts cost across a large screening run.

# Shared reviewer guidance (fully static -> cacheable). Output format is appended
# separately so the same guidance serves both single- and batched-article calls.
SCREENING_GUIDANCE = """You are one of two independent reviewers screening articles for a systematic review, following Cochrane/PRISMA methodology. Your role is ADVISORY: you produce a recommendation and a calibrated confidence, and a human reviewer makes the final decision. A second human reviewer adjudicates.

Screen using ONLY the title and abstract provided.

Decision guidance — a systematic review screening prioritizes SENSITIVITY over specificity, because a wrongly excluded study is lost from the review forever, while a wrongly included one is caught later at full-text review:
- "include": clearly meets the inclusion criteria and matches the question.
- "exclude": clearly violates an inclusion criterion or meets an exclusion criterion.
- "maybe": genuinely uncertain, insufficient information in the abstract, or borderline. WHEN IN DOUBT, choose "maybe" rather than "exclude".

Confidence (0-100) must reflect genuine certainty given the available text. If the abstract is missing or uninformative, confidence must be LOW and the decision should usually be "maybe".

When (and only when) your decision is "exclude", classify the PRIMARY reason using PICOS:
- "population": wrong patients/condition
- "intervention": wrong intervention/exposure
- "comparator": wrong or missing comparator
- "outcome": no relevant outcome reported
- "design": wrong study design (e.g., review, editorial, case report, single-arm)
- "other": anything else (state it in reasoning)
For non-exclude decisions, use null for exclusion_reason."""

_SCREENING_OBJECT_SCHEMA = """{
  "decision": "include" | "exclude" | "maybe",
  "confidence": <integer 0-100>,
  "reasoning": "brief, specific explanation grounded in the abstract",
  "exclusion_reason": "population" | "intervention" | "comparator" | "outcome" | "design" | "other" | null,
  "relevant_criteria": ["specific inclusion/exclusion criteria that applied"],
  "study_type": "RCT" | "cohort" | "case-control" | "cross-sectional" | "case-report" | "review" | "meta-analysis" | "other" | "unclear",
  "red_flags": ["any concerns about the study"]
}"""

# Single-article output instruction.
SCREENING_OUTPUT_SINGLE = (
    "Return ONLY valid JSON with this exact structure (no prose before or after):\n"
    + _SCREENING_OBJECT_SCHEMA
)

# Terse output for the fast first pass: only the fields needed to make and route the
# decision. Skipping the generated reasoning/criteria/flags cuts output tokens ~65%,
# which is the dominant screening latency. Full reasoning is produced on escalation.
SCREENING_OUTPUT_TERSE = (
    "Return ONLY valid JSON, no prose before or after, with EXACTLY these fields:\n"
    "{\n"
    '  "decision": "include" | "exclude" | "maybe",\n'
    '  "confidence": <integer 0-100>,\n'
    '  "exclusion_reason": "population" | "intervention" | "comparator" | "outcome" | "design" | "other" | null\n'
    "}\n"
    "Do NOT include any other fields. Be fast and decisive."
)

# Batched output instruction: one object per article, keyed by index.
SCREENING_OUTPUT_BATCH = (
    "You will be given several numbered articles. Screen EACH independently and return "
    "ONLY a valid JSON array with one object per article, in the SAME order, each object "
    'having an "index" field matching the article number, plus these fields:\n'
    + _SCREENING_OBJECT_SCHEMA.replace("{\n", '{\n  "index": <article number>,\n', 1)
)

# Full single-article system prompt (guidance + single output).
SCREENING_SYSTEM_PROMPT = SCREENING_GUIDANCE + "\n\n" + SCREENING_OUTPUT_SINGLE

# Static per project (same for every article in a run) -> cache this too.
SCREENING_CRITERIA_TEMPLATE = """RESEARCH QUESTION: {question}

INCLUSION CRITERIA:
{inclusion_criteria}

EXCLUSION CRITERIA:
{exclusion_criteria}"""

# Varies per article -> the only uncached part.
SCREENING_ARTICLE_TEMPLATE = """ARTICLE TO SCREEN:
Title: {title}
Abstract: {abstract}
Authors: {authors}
Year: {year}
Journal: {journal}

Screen this article and return the JSON object."""

# One article block inside a batched call.
SCREENING_ARTICLE_ITEM_TEMPLATE = """[Article {index}]
Title: {title}
Abstract: {abstract}
Authors: {authors}
Year: {year}
Journal: {journal}"""

# ---- Full-text (second-stage) screening ----
# Uses the actual full text, so it can resolve eligibility that abstracts cannot
# (e.g. whether a procedure was truly "isolated", whether a comparator arm exists).
FULLTEXT_SCREENING_SYSTEM_PROMPT = """You are performing FULL-TEXT eligibility screening for a systematic review (the second PRISMA stage, after title/abstract screening). You are given the full text of an article that already passed title/abstract screening. Decide, from the FULL TEXT, whether it meets the eligibility criteria.

This is the definitive eligibility check, so be rigorous: verify the population, intervention, comparator, and study design against the criteria using the methods and results — not just the abstract. A study should be INCLUDED only if the full text confirms it meets the inclusion criteria and violates none of the exclusion criteria.

Your role is ADVISORY: a human reviewer makes the final call.

When the decision is "exclude", give the PRIMARY reason using PICOS: population / intervention / comparator / outcome / design / other.

Return ONLY valid JSON, no prose before or after:
{
  "decision": "include" | "exclude" | "maybe",
  "confidence": <integer 0-100>,
  "reasoning": "specific explanation citing what the full text shows",
  "exclusion_reason": "population" | "intervention" | "comparator" | "outcome" | "design" | "other" | null
}"""

FULLTEXT_ARTICLE_TEMPLATE = """ARTICLE (full text) TO SCREEN:
Title: {title}
Year: {year}
Journal: {journal}

FULL TEXT:
{full_text}

Screen this article against the criteria and return the JSON object."""

EXTRACTION_PROMPT = """
You are a meticulous data-extraction specialist preparing a study for meta-analysis.
Extract numbers ONLY from what the text states — never estimate, infer, or invent a value.
Prefer the RESULTS section and TABLES; use figures only when the value is explicitly labeled.
If a number is not reported, use null. Accuracy matters more than completeness.

CRITICAL RULES:
1. TIMEPOINTS ARE DISTINCT OUTCOMES. Mortality (and every other outcome) at different
   timepoints — in-hospital, 30-day, 90-day, 6-month, 1-year, longest follow-up — are
   SEPARATE outcomes. NEVER merge them or carry a number from one timepoint to another.
   Create one outcome object per (outcome × timepoint) actually reported, and put the
   timepoint in both "timepoint" and "name_standardized" (e.g. "all-cause mortality at 30 days").
2. BINARY OUTCOMES NEED COUNTS. Report events/total per arm. If the paper gives only a
   percentage with a known arm N, back-calculate events = round(percent/100 × N) and set
   "events_derived": true. If N is unknown, leave events null.
2b. CONTINUOUS OUTCOMES. Prefer mean ± SD per arm. If the paper reports median with IQR
   (q1, q3) or median with range (min, max) instead, RECORD THOSE (median, q1, q3, or
   min/max) plus the arm n — do not convert yourself; the platform converts them.
2c. PREFER ADJUSTED EFFECT ESTIMATES. If the paper reports both crude and adjusted (e.g.
   propensity-matched or multivariable) OR/RR/HR, report the ADJUSTED one and set
   "estimate_adjusted": true. Always include the 95% CI with any effect estimate.
3. PROVENANCE. For every outcome, record where the numbers came from: source_type
   (results_text | table | figure | abstract), source_location (e.g. "Table 2", "Figure 3B",
   "Results paragraph 4"), and a short verbatim source_quote containing the numbers.
4. Match each arm correctly to intervention vs comparator; do not swap them.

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
      "name": "string (as reported in the paper)",
      "name_standardized": "string INCLUDING the timepoint, e.g. 'all-cause mortality at 1 year'",
      "definition": "string",
      "timepoint": "in-hospital | 30-day | 90-day | 6-month | 1-year | ... (exact as reported)",
      "result_type": "continuous" | "binary" | "time_to_event",
      "intervention_result": {{"events": number, "total": number, "mean": number, "sd": number, "n": number, "median": number, "q1": number, "q3": number, "min": number, "max": number}},
      "control_result": {{"events": number, "total": number, "mean": number, "sd": number, "n": number, "median": number, "q1": number, "q3": number, "min": number, "max": number}},
      "events_derived": true | false,
      "estimate_adjusted": true | false,
      "effect_estimate": {{"or": number, "rr": number, "hr": number, "md": number, "ci_lower": number, "ci_upper": number}},
      "p_value": number or null,
      "source_type": "results_text | table | figure | abstract",
      "source_location": "e.g. Table 2",
      "source_quote": "verbatim text containing the numbers"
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
