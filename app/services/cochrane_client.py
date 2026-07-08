"""
Cochrane Library API client for literature search.

Note: The Cochrane Library API access may require institutional credentials.
This implementation uses the public search interface.
"""

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# Cochrane Library search endpoint (public interface)
COCHRANE_SEARCH_URL = "https://www.cochranelibrary.com/cdsr/reviews/search"
COCHRANE_API_URL = "https://www.cochranelibrary.com/api/search"


class CochraneClient:
    """Client for Cochrane Library search."""

    def __init__(self):
        settings = get_settings()
        self.requests_per_second = 2  # Be conservative with Cochrane
        self._last_request_time = 0

    async def _rate_limit(self):
        """Implement rate limiting."""
        now = asyncio.get_event_loop().time()
        min_interval = 1.0 / self.requests_per_second
        elapsed = now - self._last_request_time
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        self._last_request_time = asyncio.get_event_loop().time()

    def _convert_pubmed_to_cochrane_query(self, pubmed_query: str) -> str:
        """
        Convert PubMed query syntax to Cochrane Library syntax.

        Args:
            pubmed_query: Query in PubMed format

        Returns:
            Query in Cochrane format
        """
        # Remove PubMed-specific field tags
        query = pubmed_query

        # Convert [MeSH Terms] to Cochrane format
        query = re.sub(r'\[MeSH Terms?\]', '', query, flags=re.IGNORECASE)
        query = re.sub(r'\[MeSH\]', '', query, flags=re.IGNORECASE)

        # Convert [Title/Abstract] to :ti,ab
        query = re.sub(r'\[Title/Abstract\]', ':ti,ab', query, flags=re.IGNORECASE)
        query = re.sub(r'\[tiab\]', ':ti,ab', query, flags=re.IGNORECASE)

        # Convert [Title] to :ti
        query = re.sub(r'\[Title\]', ':ti', query, flags=re.IGNORECASE)
        query = re.sub(r'\[ti\]', ':ti', query, flags=re.IGNORECASE)

        # Convert [Abstract] to :ab
        query = re.sub(r'\[Abstract\]', ':ab', query, flags=re.IGNORECASE)
        query = re.sub(r'\[ab\]', ':ab', query, flags=re.IGNORECASE)

        # Clean up extra spaces
        query = re.sub(r'\s+', ' ', query).strip()

        return query

    async def search(
        self,
        query: str,
        max_results: int = 500,
        convert_from_pubmed: bool = True,
    ) -> Dict[str, Any]:
        """
        Search Cochrane Library.

        Args:
            query: Search query
            max_results: Maximum results to return
            convert_from_pubmed: Whether to convert PubMed query syntax

        Returns:
            Dict with 'count', 'articles'
        """
        await self._rate_limit()

        if convert_from_pubmed:
            query = self._convert_pubmed_to_cochrane_query(query)

        logger.info(f"Searching Cochrane with query: {query[:200]}...")

        # Try to use the API endpoint
        try:
            articles = await self._search_api(query, max_results)
            return {
                "count": len(articles),
                "articles": articles,
                "query_used": query,
            }
        except Exception as e:
            logger.warning(f"Cochrane API search failed: {e}, trying alternative method")

            # Fall back to web scraping approach (limited functionality)
            try:
                articles = await self._search_web(query, max_results)
                return {
                    "count": len(articles),
                    "articles": articles,
                    "query_used": query,
                }
            except Exception as e2:
                logger.error(f"Cochrane search failed completely: {e2}")
                return {
                    "count": 0,
                    "articles": [],
                    "query_used": query,
                    "error": str(e2),
                }

    async def _search_api(
        self,
        query: str,
        max_results: int,
    ) -> List[Dict[str, Any]]:
        """Search using Cochrane API."""
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Research Tool)",
        }

        # Cochrane API request body
        payload = {
            "searchText": query,
            "pageSize": min(max_results, 100),
            "pageNumber": 1,
            "searchType": "standard",
            "orderBy": "relevancy",
            "contentType": "trials",  # Search CENTRAL database
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            articles = []
            page = 1
            total_fetched = 0

            while total_fetched < max_results:
                payload["pageNumber"] = page

                response = await client.post(
                    COCHRANE_API_URL,
                    json=payload,
                    headers=headers,
                )

                if response.status_code != 200:
                    logger.warning(f"Cochrane API returned status {response.status_code}")
                    break

                data = response.json()
                results = data.get("results", [])

                if not results:
                    break

                for item in results:
                    article = self._parse_cochrane_result(item)
                    if article:
                        articles.append(article)
                        total_fetched += 1
                        if total_fetched >= max_results:
                            break

                page += 1
                await self._rate_limit()

            logger.info(f"Cochrane search found {len(articles)} articles")
            return articles

    async def _search_web(
        self,
        query: str,
        max_results: int,
    ) -> List[Dict[str, Any]]:
        """
        Fallback web search when API is not available.
        Note: This provides limited functionality.
        """
        headers = {
            "User-Agent": "Mozilla/5.0 (Research Tool)",
            "Accept": "text/html,application/xhtml+xml",
        }

        params = {
            "searchText": query,
            "searchType": "standard",
        }

        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            try:
                response = await client.get(
                    COCHRANE_SEARCH_URL,
                    params=params,
                    headers=headers,
                )

                if response.status_code == 200:
                    # Parse HTML response (limited data extraction)
                    articles = self._parse_html_results(response.text, max_results)
                    return articles
                else:
                    logger.warning(f"Cochrane web search returned {response.status_code}")
                    return []

            except Exception as e:
                logger.error(f"Cochrane web search error: {e}")
                return []

    def _parse_cochrane_result(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Parse a Cochrane API result item."""
        try:
            # Extract fields based on Cochrane API response structure
            cochrane_id = item.get("id") or item.get("doi") or ""

            title = item.get("title", "")
            abstract = item.get("abstract", "") or item.get("summary", "")

            # Authors may be in different formats
            authors = []
            author_data = item.get("authors", [])
            if isinstance(author_data, list):
                for author in author_data:
                    if isinstance(author, str):
                        authors.append(author)
                    elif isinstance(author, dict):
                        name = author.get("name", "")
                        if not name:
                            first = author.get("firstName", "")
                            last = author.get("lastName", "")
                            name = f"{first} {last}".strip()
                        if name:
                            authors.append(name)

            # Publication year
            year = None
            pub_date = item.get("publicationDate") or item.get("year")
            if pub_date:
                if isinstance(pub_date, int):
                    year = pub_date
                elif isinstance(pub_date, str):
                    year_match = re.search(r'(\d{4})', pub_date)
                    if year_match:
                        year = int(year_match.group(1))

            journal = item.get("journal", "") or item.get("source", "")
            doi = item.get("doi", "")

            return {
                "cochrane_id": cochrane_id,
                "doi": doi,
                "pmid": item.get("pmid"),  # Some Cochrane records have PMID
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "journal": journal,
                "year": year,
                "publication_date": str(year) if year else "",
                "source_database": "cochrane",
            }

        except Exception as e:
            logger.error(f"Error parsing Cochrane result: {e}")
            return None

    def _parse_html_results(self, html: str, max_results: int) -> List[Dict[str, Any]]:
        """Parse HTML search results (fallback method)."""
        articles = []

        # Simple regex-based extraction (fallback only)
        # This is limited and may not work well
        title_pattern = r'<h3[^>]*class="[^"]*result-title[^"]*"[^>]*>([^<]+)</h3>'
        titles = re.findall(title_pattern, html, re.IGNORECASE)

        for i, title in enumerate(titles[:max_results]):
            articles.append({
                "cochrane_id": f"cochrane_web_{i}",
                "title": title.strip(),
                "abstract": "",
                "authors": [],
                "journal": "Cochrane Library",
                "year": None,
                "publication_date": "",
                "source_database": "cochrane",
            })

        return articles

    async def search_central(
        self,
        query: str,
        max_results: int = 500,
    ) -> Dict[str, Any]:
        """
        Search specifically in CENTRAL (Cochrane Central Register of Controlled Trials).

        Args:
            query: Search query
            max_results: Maximum results

        Returns:
            Dict with search results
        """
        # CENTRAL-specific search
        return await self.search(query, max_results, convert_from_pubmed=True)
