"""
Semantic Scholar API Client.
Free API with 200M+ papers - better alternative to Google Scholar.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)


class SemanticScholarClient:
    """
    Client for Semantic Scholar API.

    Benefits over Google Scholar:
    - Official API (no scraping)
    - 200M+ papers
    - Includes citations, references, abstracts
    - Free tier: 100 requests per 5 minutes
    """

    BASE_URL = "https://api.semanticscholar.org/graph/v1"

    def __init__(self):
        self.client = httpx.AsyncClient(timeout=30.0)
        settings = get_settings()
        # Optional API key for higher rate limits
        self.api_key = getattr(settings, 'semantic_scholar_api_key', None)

    async def search(
        self,
        query: str,
        max_results: int = 100,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        fields_of_study: Optional[List[str]] = None,
        open_access_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Search for papers.

        Args:
            query: Search query
            max_results: Maximum results to return (max 100 per request)
            year_from: Filter by publication year (start)
            year_to: Filter by publication year (end)
            fields_of_study: Filter by field (e.g., ["Medicine", "Biology"])
            open_access_only: Only return open access papers

        Returns:
            List of paper metadata
        """
        papers = []
        offset = 0
        limit = min(max_results, 100)

        # Build year filter
        year_filter = ""
        if year_from and year_to:
            year_filter = f"{year_from}-{year_to}"
        elif year_from:
            year_filter = f"{year_from}-"
        elif year_to:
            year_filter = f"-{year_to}"

        while len(papers) < max_results:
            params = {
                "query": query,
                "offset": offset,
                "limit": limit,
                "fields": "paperId,title,abstract,authors,year,venue,publicationDate,citationCount,openAccessPdf,externalIds",
            }

            if year_filter:
                params["year"] = year_filter

            if fields_of_study:
                params["fieldsOfStudy"] = ",".join(fields_of_study)

            if open_access_only:
                params["openAccessPdf"] = ""

            headers = {}
            if self.api_key:
                headers["x-api-key"] = self.api_key

            try:
                response = await self.client.get(
                    f"{self.BASE_URL}/paper/search",
                    params=params,
                    headers=headers,
                )

                if response.status_code == 429:
                    # Rate limited - wait and retry
                    logger.warning("Semantic Scholar rate limited, waiting 60s...")
                    await asyncio.sleep(60)
                    continue

                if response.status_code != 200:
                    logger.error(f"Semantic Scholar error: {response.status_code}")
                    break

                data = response.json()
                batch = data.get("data", [])

                if not batch:
                    break

                # Transform to our format
                for paper in batch:
                    external_ids = paper.get("externalIds", {})
                    authors = paper.get("authors", [])

                    papers.append({
                        "semantic_scholar_id": paper.get("paperId"),
                        "title": paper.get("title"),
                        "abstract": paper.get("abstract"),
                        "authors": [a.get("name") for a in authors],
                        "year": paper.get("year"),
                        "journal": paper.get("venue"),
                        "publication_date": paper.get("publicationDate"),
                        "citation_count": paper.get("citationCount", 0),
                        "pmid": external_ids.get("PubMed"),
                        "doi": external_ids.get("DOI"),
                        "arxiv_id": external_ids.get("ArXiv"),
                        "open_access_url": paper.get("openAccessPdf", {}).get("url") if paper.get("openAccessPdf") else None,
                        "source_database": "semantic_scholar",
                    })

                offset += limit

                # Respect rate limits
                await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(f"Semantic Scholar search error: {e}")
                break

        return papers[:max_results]

    async def get_paper_details(self, paper_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a specific paper.

        Args:
            paper_id: Semantic Scholar paper ID, DOI, or PMID

        Returns:
            Paper details including references and citations
        """
        fields = "paperId,title,abstract,authors,year,venue,publicationDate,citationCount,referenceCount,references,citations,openAccessPdf,externalIds,tldr"

        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        try:
            response = await self.client.get(
                f"{self.BASE_URL}/paper/{paper_id}",
                params={"fields": fields},
                headers=headers,
            )

            if response.status_code != 200:
                return None

            return response.json()

        except Exception as e:
            logger.error(f"Error getting paper details: {e}")
            return None

    async def get_citations(
        self,
        paper_id: str,
        max_results: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Get papers that cite a given paper (forward citation search).
        Useful for finding newer related studies.
        """
        papers = []
        offset = 0

        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        while len(papers) < max_results:
            try:
                response = await self.client.get(
                    f"{self.BASE_URL}/paper/{paper_id}/citations",
                    params={
                        "offset": offset,
                        "limit": min(100, max_results - len(papers)),
                        "fields": "paperId,title,abstract,authors,year,venue,externalIds",
                    },
                    headers=headers,
                )

                if response.status_code != 200:
                    break

                data = response.json()
                batch = data.get("data", [])

                if not batch:
                    break

                for item in batch:
                    citing_paper = item.get("citingPaper", {})
                    if citing_paper:
                        papers.append(citing_paper)

                offset += 100
                await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(f"Error getting citations: {e}")
                break

        return papers

    async def get_references(
        self,
        paper_id: str,
        max_results: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Get papers referenced by a given paper (backward citation search).
        Useful for finding foundational studies.
        """
        papers = []
        offset = 0

        headers = {}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        while len(papers) < max_results:
            try:
                response = await self.client.get(
                    f"{self.BASE_URL}/paper/{paper_id}/references",
                    params={
                        "offset": offset,
                        "limit": min(100, max_results - len(papers)),
                        "fields": "paperId,title,abstract,authors,year,venue,externalIds",
                    },
                    headers=headers,
                )

                if response.status_code != 200:
                    break

                data = response.json()
                batch = data.get("data", [])

                if not batch:
                    break

                for item in batch:
                    cited_paper = item.get("citedPaper", {})
                    if cited_paper:
                        papers.append(cited_paper)

                offset += 100
                await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(f"Error getting references: {e}")
                break

        return papers

    async def search_by_author(
        self,
        author_name: str,
        max_results: int = 100,
    ) -> List[Dict[str, Any]]:
        """Search for papers by a specific author."""
        return await self.search(f"author:{author_name}", max_results=max_results)

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()


# Also add OpenAlex as another free alternative
class OpenAlexClient:
    """
    Client for OpenAlex API.

    Completely free, no API key required.
    250M+ works indexed.
    """

    BASE_URL = "https://api.openalex.org"

    def __init__(self):
        self.client = httpx.AsyncClient(timeout=30.0)
        # Polite pool - add email for better rate limits
        self.email = None

    async def search(
        self,
        query: str,
        max_results: int = 100,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        open_access_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Search for works in OpenAlex.
        """
        papers = []
        page = 1
        per_page = min(max_results, 200)

        while len(papers) < max_results:
            params = {
                "search": query,
                "page": page,
                "per-page": per_page,
            }

            # Build filter
            filters = []
            if year_from:
                filters.append(f"from_publication_date:{year_from}-01-01")
            if year_to:
                filters.append(f"to_publication_date:{year_to}-12-31")
            if open_access_only:
                filters.append("is_oa:true")

            if filters:
                params["filter"] = ",".join(filters)

            if self.email:
                params["mailto"] = self.email

            try:
                response = await self.client.get(
                    f"{self.BASE_URL}/works",
                    params=params,
                )

                if response.status_code != 200:
                    break

                data = response.json()
                results = data.get("results", [])

                if not results:
                    break

                for work in results:
                    # Get authors
                    authorships = work.get("authorships", [])
                    authors = [
                        a.get("author", {}).get("display_name")
                        for a in authorships
                        if a.get("author", {}).get("display_name")
                    ]

                    # Get IDs
                    ids = work.get("ids", {})

                    papers.append({
                        "openalex_id": work.get("id"),
                        "title": work.get("title"),
                        "abstract": work.get("abstract"),
                        "authors": authors,
                        "year": work.get("publication_year"),
                        "journal": work.get("primary_location", {}).get("source", {}).get("display_name"),
                        "publication_date": work.get("publication_date"),
                        "citation_count": work.get("cited_by_count", 0),
                        "pmid": ids.get("pmid", "").replace("https://pubmed.ncbi.nlm.nih.gov/", "") if ids.get("pmid") else None,
                        "doi": ids.get("doi", "").replace("https://doi.org/", "") if ids.get("doi") else None,
                        "open_access_url": work.get("open_access", {}).get("oa_url"),
                        "source_database": "openalex",
                    })

                page += 1
                await asyncio.sleep(0.1)  # Be polite

            except Exception as e:
                logger.error(f"OpenAlex search error: {e}")
                break

        return papers[:max_results]

    async def close(self):
        await self.client.aclose()
