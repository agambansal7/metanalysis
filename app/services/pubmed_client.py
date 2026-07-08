"""
PubMed E-utilities API client for literature search.

PubMed is the gold standard for medical systematic reviews because:
1. Complete abstracts for all indexed articles
2. MeSH terms for precise searching
3. Required by Cochrane/PRISMA guidelines
4. Curated metadata (publication types, etc.)

Rate limits (with free API key): 10 requests/second
- Get free API key at: https://www.ncbi.nlm.nih.gov/account/settings/
- Add to .env as: NCBI_API_KEY=your_key_here
"""

import asyncio
import logging
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

PUBMED_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class PubMedClient:
    """
    Client for PubMed E-utilities API.

    Performance with API key (free from NCBI):
    - 10 requests/second
    - 1000 articles fetched in ~1 second
    - 10,000 articles in ~10 seconds
    """

    def __init__(self):
        settings = get_settings()
        self.api_key = settings.ncbi_api_key
        self._last_request_time = 0

        # Adjust rate limit based on API key presence
        if self.api_key:
            self.requests_per_second = 10  # With API key
            logger.info("PubMed client initialized with API key (10 req/sec)")
        else:
            self.requests_per_second = 3  # Without API key
            logger.warning(
                "No NCBI API key configured. Rate limited to 3 req/sec. "
                "Get a free key at: https://www.ncbi.nlm.nih.gov/account/settings/"
            )

    async def _rate_limit(self):
        """Implement rate limiting."""
        now = asyncio.get_event_loop().time()
        min_interval = 1.0 / self.requests_per_second
        elapsed = now - self._last_request_time
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        self._last_request_time = asyncio.get_event_loop().time()

    def _get_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Add API key to parameters if available."""
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    async def search(
        self,
        query: str,
        max_results: int = 1000,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search PubMed and return PMIDs.

        Args:
            query: PubMed search query
            max_results: Maximum number of results to return
            date_from: Start date (YYYY/MM/DD)
            date_to: End date (YYYY/MM/DD)

        Returns:
            Dict with 'count', 'pmids', 'query_translation'
        """
        await self._rate_limit()

        params = {
            "db": "pubmed",
            "term": query,
            "retmax": min(max_results, 10000),  # PubMed limit
            "retmode": "json",
            "usehistory": "y",
        }

        if date_from:
            params["mindate"] = date_from
        if date_to:
            params["maxdate"] = date_to
            params["datetype"] = "pdat"

        params = self._get_params(params)

        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                response = await client.get(f"{PUBMED_BASE_URL}/esearch.fcgi", params=params)
                response.raise_for_status()

                data = response.json()
                result = data.get("esearchresult", {})

                pmids = result.get("idlist", [])
                count = int(result.get("count", 0))
                query_translation = result.get("querytranslation", "")

                logger.info(f"PubMed search found {count} results, retrieved {len(pmids)} PMIDs")

                return {
                    "count": count,
                    "pmids": pmids,
                    "query_translation": query_translation,
                    "webenv": result.get("webenv"),
                    "query_key": result.get("querykey"),
                }

            except httpx.HTTPError as e:
                logger.error(f"PubMed search error: {e}")
                raise

    async def fetch_details(
        self,
        pmids: List[str],
        batch_size: int = 200,
    ) -> List[Dict[str, Any]]:
        """
        Fetch article details for a list of PMIDs.

        Args:
            pmids: List of PubMed IDs
            batch_size: Number of PMIDs to fetch per request

        Returns:
            List of article dictionaries
        """
        if not pmids:
            return []

        articles = []

        # Process in batches
        for i in range(0, len(pmids), batch_size):
            batch = pmids[i : i + batch_size]
            batch_articles = await self._fetch_batch(batch)
            articles.extend(batch_articles)
            logger.info(f"Fetched {len(articles)}/{len(pmids)} articles from PubMed")

        return articles

    async def _fetch_batch(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch a batch of articles."""
        await self._rate_limit()

        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        params = self._get_params(params)

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.get(f"{PUBMED_BASE_URL}/efetch.fcgi", params=params)
                response.raise_for_status()

                articles = self._parse_pubmed_xml(response.text)
                return articles

            except httpx.HTTPError as e:
                logger.error(f"PubMed fetch error: {e}")
                raise

    def _parse_pubmed_xml(self, xml_text: str) -> List[Dict[str, Any]]:
        """Parse PubMed XML response into article dictionaries."""
        articles = []

        try:
            root = ET.fromstring(xml_text)

            for article_elem in root.findall(".//PubmedArticle"):
                article = self._parse_article(article_elem)
                if article:
                    articles.append(article)

        except ET.ParseError as e:
            logger.error(f"XML parsing error: {e}")

        return articles

    def _parse_article(self, article_elem: ET.Element) -> Optional[Dict[str, Any]]:
        """Parse a single PubmedArticle element."""
        try:
            medline = article_elem.find(".//MedlineCitation")
            if medline is None:
                return None

            pmid_elem = medline.find(".//PMID")
            pmid = pmid_elem.text if pmid_elem is not None else None

            article = medline.find(".//Article")
            if article is None:
                return None

            # Title
            title_elem = article.find(".//ArticleTitle")
            title = self._get_text_content(title_elem) if title_elem is not None else ""

            # Abstract
            abstract_elem = article.find(".//Abstract")
            abstract = ""
            if abstract_elem is not None:
                abstract_texts = []
                for abstract_text in abstract_elem.findall(".//AbstractText"):
                    label = abstract_text.get("Label", "")
                    text = self._get_text_content(abstract_text)
                    if label:
                        abstract_texts.append(f"{label}: {text}")
                    else:
                        abstract_texts.append(text)
                abstract = " ".join(abstract_texts)

            # Authors
            authors = []
            author_list = article.find(".//AuthorList")
            if author_list is not None:
                for author in author_list.findall(".//Author"):
                    last_name = author.find("LastName")
                    fore_name = author.find("ForeName")
                    if last_name is not None:
                        name = last_name.text
                        if fore_name is not None:
                            name = f"{fore_name.text} {name}"
                        authors.append(name)

            # Journal
            journal_elem = article.find(".//Journal/Title")
            journal = journal_elem.text if journal_elem is not None else ""

            # Publication date
            pub_date = article.find(".//PubDate")
            year = None
            pub_date_str = ""
            if pub_date is not None:
                year_elem = pub_date.find("Year")
                if year_elem is not None:
                    year = int(year_elem.text)
                    pub_date_str = year_elem.text

                    month_elem = pub_date.find("Month")
                    if month_elem is not None:
                        pub_date_str = f"{pub_date_str}/{month_elem.text}"

                        day_elem = pub_date.find("Day")
                        if day_elem is not None:
                            pub_date_str = f"{pub_date_str}/{day_elem.text}"

            # DOI
            doi = None
            for article_id in article_elem.findall(".//ArticleIdList/ArticleId"):
                if article_id.get("IdType") == "doi":
                    doi = article_id.text
                    break

            return {
                "pmid": pmid,
                "doi": doi,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "journal": journal,
                "year": year,
                "publication_date": pub_date_str,
                "source_database": "pubmed",
            }

        except Exception as e:
            logger.error(f"Error parsing article: {e}")
            return None

    def _get_text_content(self, element: ET.Element) -> str:
        """Get all text content from an element, including nested elements."""
        if element is None:
            return ""

        texts = []
        if element.text:
            texts.append(element.text)

        for child in element:
            child_text = self._get_text_content(child)
            if child_text:
                texts.append(child_text)
            if child.tail:
                texts.append(child.tail)

        return "".join(texts).strip()

    async def search_and_fetch(
        self,
        query: str,
        max_results: int = 1000,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search PubMed and fetch all article details.

        Args:
            query: PubMed search query
            max_results: Maximum results to return
            date_from: Start date
            date_to: End date

        Returns:
            List of article dictionaries with full details
        """
        search_result = await self.search(query, max_results, date_from, date_to)
        pmids = search_result["pmids"]

        if not pmids:
            logger.warning("No PMIDs found for query")
            return []

        articles = await self.fetch_details(pmids)

        # Add search metadata
        for article in articles:
            article["search_count"] = search_result["count"]
            article["query_translation"] = search_result["query_translation"]

        return articles
