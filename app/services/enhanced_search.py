"""
Enhanced Literature Search Service.
Supports multiple databases, filters, and intelligent deduplication.
"""

import asyncio
import hashlib
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from difflib import SequenceMatcher

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class SearchFilters:
    """Search filter configuration."""

    def __init__(
        self,
        study_types: Optional[List[str]] = None,
        publication_types: Optional[List[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        languages: Optional[List[str]] = None,
        humans_only: bool = True,
        adults_only: bool = False,
    ):
        # Support both study_types and publication_types for compatibility
        self.study_types = study_types or publication_types or []
        self.publication_types = publication_types or study_types or []
        self.date_from = date_from
        self.date_to = date_to
        self.languages = languages or ["english"]
        self.humans_only = humans_only
        self.adults_only = adults_only

    def to_pubmed_filters(self) -> str:
        """Convert filters to PubMed query syntax."""
        filters = []

        # Study type filters
        type_map = {
            "rct": "randomized controlled trial[pt]",
            "systematic_review": "systematic review[pt]",
            "meta_analysis": "meta-analysis[pt]",
            "cohort": "cohort studies[mesh]",
            "case_control": "case-control studies[mesh]",
            "clinical_trial": "clinical trial[pt]",
        }

        if self.study_types:
            type_filters = [type_map.get(t.lower(), "") for t in self.study_types]
            type_filters = [f for f in type_filters if f]
            if type_filters:
                filters.append(f"({' OR '.join(type_filters)})")

        # Date filters
        if self.date_from or self.date_to:
            date_from = self.date_from or "1900/01/01"
            date_to = self.date_to or datetime.now().strftime("%Y/%m/%d")
            filters.append(f'("{date_from}"[Date - Publication] : "{date_to}"[Date - Publication])')

        # Language filter
        if self.languages:
            lang_filters = [f"{lang}[Language]" for lang in self.languages]
            filters.append(f"({' OR '.join(lang_filters)})")

        # Population filters
        if self.humans_only:
            filters.append("humans[mesh]")

        if self.adults_only:
            filters.append("adult[mesh]")

        return " AND ".join(filters) if filters else ""


class ArticleDeduplicator:
    """Intelligent article deduplication using multiple matching strategies."""

    def __init__(self, title_similarity_threshold: float = 0.90):
        self.seen_dois = set()
        self.seen_pmids = set()
        self.seen_titles = {}  # normalized_title -> article_id
        self.title_similarity_threshold = title_similarity_threshold

    def normalize_title(self, title: str) -> str:
        """Normalize title for comparison."""
        if not title:
            return ""
        # Remove punctuation, lowercase, remove extra spaces
        normalized = re.sub(r'[^\w\s]', '', title.lower())
        normalized = ' '.join(normalized.split())
        return normalized

    def title_similarity(self, title1: str, title2: str) -> float:
        """Calculate title similarity using SequenceMatcher."""
        norm1 = self.normalize_title(title1)
        norm2 = self.normalize_title(title2)
        return SequenceMatcher(None, norm1, norm2).ratio()

    def is_duplicate(
        self,
        article: Dict[str, Any],
        similarity_threshold: float = 0.90
    ) -> Tuple[bool, Optional[str], Optional[float]]:
        """
        Check if article is a duplicate.

        Returns:
            Tuple of (is_duplicate, reason, similarity_score)
        """
        doi = article.get("doi", "").strip().lower()
        pmid = article.get("pmid", "").strip()
        title = article.get("title", "")
        normalized_title = self.normalize_title(title)

        # Check DOI match (exact)
        if doi and doi in self.seen_dois:
            return True, "doi_match", 1.0

        # Check PMID match (exact)
        if pmid and pmid in self.seen_pmids:
            return True, "pmid_match", 1.0

        # Check title similarity (fuzzy)
        for seen_title, seen_id in self.seen_titles.items():
            similarity = self.title_similarity(title, seen_title)
            if similarity >= similarity_threshold:
                return True, f"title_similarity_with_{seen_id}", similarity

        return False, None, None

    def add_article(self, article: Dict[str, Any], article_id: int):
        """Add article to seen sets."""
        doi = article.get("doi", "").strip().lower()
        pmid = article.get("pmid", "").strip()
        title = article.get("title", "")

        if doi:
            self.seen_dois.add(doi)
        if pmid:
            self.seen_pmids.add(pmid)
        if title:
            self.seen_titles[title] = article_id

    async def find_duplicates(
        self,
        articles: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Find duplicates in a list of articles.

        Args:
            articles: List of article dicts with id, pmid, doi, title, etc.

        Returns:
            List of duplicate records with original_id, duplicate_id, method
        """
        duplicates = []
        seen_dois = {}  # doi -> article_id
        seen_pmids = {}  # pmid -> article_id
        seen_titles = {}  # normalized_title -> (article_id, original_title)

        for article in articles:
            article_id = article.get("id")
            doi = (article.get("doi") or "").strip().lower()
            pmid = (article.get("pmid") or "").strip()
            title = article.get("title", "")
            normalized_title = self.normalize_title(title)

            # Check DOI match
            if doi and doi in seen_dois:
                duplicates.append({
                    "duplicate_id": article_id,
                    "original_id": seen_dois[doi],
                    "method": "doi",
                    "similarity": 1.0,
                })
                continue

            # Check PMID match
            if pmid and pmid in seen_pmids:
                duplicates.append({
                    "duplicate_id": article_id,
                    "original_id": seen_pmids[pmid],
                    "method": "pmid",
                    "similarity": 1.0,
                })
                continue

            # Check title similarity
            found_duplicate = False
            for seen_norm, (seen_id, seen_orig) in seen_titles.items():
                similarity = self.title_similarity(title, seen_orig)
                if similarity >= self.title_similarity_threshold:
                    duplicates.append({
                        "duplicate_id": article_id,
                        "original_id": seen_id,
                        "method": "title_fuzzy",
                        "similarity": similarity,
                    })
                    found_duplicate = True
                    break

            if not found_duplicate:
                # Add to seen sets
                if doi:
                    seen_dois[doi] = article_id
                if pmid:
                    seen_pmids[pmid] = article_id
                if normalized_title:
                    seen_titles[normalized_title] = (article_id, title)

        return duplicates


class CochraneClient:
    """Client for Cochrane Library API."""

    BASE_URL = "https://www.cochranelibrary.com/api"

    def __init__(self):
        settings = get_settings()
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self,
        query: str,
        max_results: int = 100,
        filters: Optional[SearchFilters] = None
    ) -> List[Dict[str, Any]]:
        """
        Search Cochrane Library.

        Note: Cochrane's actual API requires institutional access.
        This is a structured implementation that can be connected to their API.
        """
        raise RuntimeError(
            "Enhanced Cochrane retrieval is not configured. Supply a licensed, validated "
            "Cochrane connector before listing it in a signed protocol."
        )

    async def close(self):
        await self.client.aclose()


class ClinicalTrialsClient:
    """Client for ClinicalTrials.gov API."""

    BASE_URL = "https://clinicaltrials.gov/api/v2"

    def __init__(self):
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search(
        self,
        query: str,
        max_results: int = 100,
        status: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search ClinicalTrials.gov for registered trials.
        """
        try:
            params = {
                "query.term": query,
                "pageSize": min(max_results, 100),
                "format": "json",
            }

            if status:
                params["filter.overallStatus"] = ",".join(status)

            response = await self.client.get(
                f"{self.BASE_URL}/studies",
                params=params
            )

            if response.status_code == 200:
                data = response.json()
                studies = data.get("studies", [])

                articles = []
                for study in studies:
                    protocol = study.get("protocolSection", {})
                    id_module = protocol.get("identificationModule", {})
                    status_module = protocol.get("statusModule", {})
                    design_module = protocol.get("designModule", {})

                    articles.append({
                        "nct_id": id_module.get("nctId"),
                        "title": id_module.get("briefTitle"),
                        "official_title": id_module.get("officialTitle"),
                        "status": status_module.get("overallStatus"),
                        "phase": design_module.get("phases", []),
                        "start_date": status_module.get("startDateStruct", {}).get("date"),
                        "completion_date": status_module.get("completionDateStruct", {}).get("date"),
                        "source_database": "clinicaltrials.gov",
                    })

                logger.info(f"ClinicalTrials.gov: Found {len(articles)} trials")
                return articles

            raise RuntimeError(
                f"ClinicalTrials.gov returned HTTP {response.status_code}"
            )

        except Exception as e:
            logger.error(f"ClinicalTrials.gov search error: {e}")
            raise RuntimeError("ClinicalTrials.gov retrieval failed") from e

    async def close(self):
        await self.client.aclose()


class EnhancedSearchService:
    """Enhanced search service with multi-database support and deduplication."""

    def __init__(self):
        settings = get_settings()
        self.deduplicator = ArticleDeduplicator()
        self.cochrane_client = CochraneClient()
        self.clinicaltrials_client = ClinicalTrialsClient()

        # Import additional clients
        try:
            from app.services.semantic_scholar_client import SemanticScholarClient, OpenAlexClient
            self.semantic_scholar_client = SemanticScholarClient()
            self.openalex_client = OpenAlexClient()
        except ImportError:
            self.semantic_scholar_client = None
            self.openalex_client = None

    async def search_all_databases(
        self,
        query: Optional[str] = None,
        pubmed_query: Optional[str] = None,
        cochrane_query: Optional[str] = None,
        databases: Optional[List[str]] = None,
        filters: Optional[SearchFilters] = None,
        max_results: int = 500,
        max_results_per_db: int = 500,
        include_trials: bool = True,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Search multiple databases and deduplicate results.

        Args:
            query: General query (used if pubmed_query not provided)
            pubmed_query: Query for PubMed
            cochrane_query: Query for Cochrane (optional, uses query if not provided)
            databases: List of databases to search (pubmed, cochrane, clinicaltrials)
            filters: Search filters
            max_results: Max results total
            max_results_per_db: Max results per database
            include_trials: Whether to include ClinicalTrials.gov

        Returns:
            Dict mapping database name to list of articles
        """
        from app.services.pubmed_client import PubMedClient

        # Normalize parameters
        actual_query = pubmed_query or query or ""
        if not actual_query:
            return {}

        # Default to PubMed only (gold standard for medical systematic reviews)
        if databases is None:
            databases = ["pubmed"]

        # Use max_results if max_results_per_db not explicitly set
        per_db_limit = max_results_per_db if max_results_per_db != 500 else max_results

        tasks = []
        db_names = []

        pubmed_client = PubMedClient()

        # Apply filters to query
        filtered_query = actual_query
        if filters:
            filter_string = filters.to_pubmed_filters()
            if filter_string:
                filtered_query = f"({actual_query}) AND {filter_string}"

        # Setup searches based on requested databases
        if "pubmed" in databases:
            tasks.append(self._search_pubmed(pubmed_client, filtered_query, per_db_limit))
            db_names.append("pubmed")

        if "cochrane" in databases:
            tasks.append(self._search_cochrane(cochrane_query or actual_query, per_db_limit, filters))
            db_names.append("cochrane")

        if "clinicaltrials" in databases:
            trial_query = self._extract_trial_query(actual_query)
            tasks.append(self._search_trials(trial_query, per_db_limit))
            db_names.append("clinicaltrials")

        # Run searches in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results into dict by database
        results_by_db = {}
        failures = []
        for i, result in enumerate(results):
            db_name = db_names[i]

            if isinstance(result, Exception):
                logger.error(f"Error searching {db_name}: {result}")
                failures.append(f"{db_name}: {result}")
            elif isinstance(result, list):
                results_by_db[db_name] = result
            else:
                failures.append(f"{db_name}: unexpected response type")

        if failures:
            raise RuntimeError("One or more evidence sources failed: " + "; ".join(failures))

        return results_by_db

    async def _search_pubmed(
        self,
        client,
        query: str,
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Search PubMed."""
        try:
            # PubMedClient.search() returns search metadata and a PMID list.
            # The enhanced pipeline needs fully hydrated article records.
            articles = await client.search_and_fetch(query, max_results=max_results)
            for article in articles:
                article["source_database"] = "pubmed"
            return articles
        except Exception as e:
            logger.error(f"PubMed search error: {e}")
            raise RuntimeError("PubMed retrieval failed") from e

    async def _search_cochrane(
        self,
        query: str,
        max_results: int,
        filters: Optional[SearchFilters]
    ) -> List[Dict[str, Any]]:
        """Search Cochrane Library."""
        try:
            articles = await self.cochrane_client.search(query, max_results, filters)
            for article in articles:
                article["source_database"] = "cochrane"
            return articles
        except Exception as e:
            logger.error(f"Cochrane search error: {e}")
            raise RuntimeError("Cochrane retrieval failed") from e

    async def _search_trials(
        self,
        query: str,
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Search ClinicalTrials.gov."""
        try:
            return await self.clinicaltrials_client.search(
                query,
                max_results=max_results,
                status=["COMPLETED", "ACTIVE_NOT_RECRUITING", "RECRUITING"]
            )
        except Exception as e:
            logger.error(f"ClinicalTrials.gov search error: {e}")
            return []

    def _extract_trial_query(self, pubmed_query: str) -> str:
        """Extract key terms from PubMed query for trial search."""
        # Remove PubMed-specific syntax
        query = re.sub(r'\[.*?\]', '', pubmed_query)
        query = re.sub(r'[()]', '', query)
        query = re.sub(r'\b(AND|OR|NOT)\b', ' ', query, flags=re.IGNORECASE)
        query = ' '.join(query.split())
        return query[:200]  # Limit length

    async def close(self):
        """Close all clients."""
        await self.cochrane_client.close()
        await self.clinicaltrials_client.close()


# Note on Google Scholar:
# Google Scholar does not provide an official API and explicitly prohibits scraping.
# Alternatives for grey literature include:
# - OpenGrey (European grey literature)
# - BASE (Bielefeld Academic Search Engine)
# - CORE (Open access research outputs)
# - Semantic Scholar API (has academic paper API)
# These could be added as additional search sources.
