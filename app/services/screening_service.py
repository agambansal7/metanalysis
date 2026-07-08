"""
AI-powered title/abstract screening using Claude.
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from anthropic import Anthropic

from app.config import SCREENING_PROMPT, get_settings
from app.models.database import Article, Screening
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class ScreeningService:
    """Service for AI-powered article screening."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model
        self.embedding_service = EmbeddingService()

        # Thresholds
        self.auto_include_confidence = settings.auto_include_confidence
        self.auto_exclude_confidence = settings.auto_exclude_confidence

        # Rate limiting
        self.requests_per_minute = settings.claude_requests_per_minute
        self._request_count = 0
        self._last_reset = 0

    async def _rate_limit(self):
        """Implement rate limiting for Claude API."""
        now = asyncio.get_event_loop().time()

        if now - self._last_reset >= 60:
            self._request_count = 0
            self._last_reset = now

        if self._request_count >= self.requests_per_minute:
            wait_time = 60 - (now - self._last_reset)
            if wait_time > 0:
                logger.info(f"Rate limit reached, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                self._request_count = 0
                self._last_reset = asyncio.get_event_loop().time()

        self._request_count += 1

    async def screen_article(
        self,
        article: Dict[str, Any],
        research_question: str,
        inclusion_criteria: List[str],
        exclusion_criteria: List[str],
        review_type: str = "meta_analysis",
    ) -> Dict[str, Any]:
        """
        Screen a single article using Claude.

        Args:
            article: Article dict with title, abstract, authors, year, journal
            research_question: The systematic review research question
            inclusion_criteria: List of inclusion criteria
            exclusion_criteria: List of exclusion criteria
            review_type: "meta_analysis" (excludes reviews) or "systematic_review"

        Returns:
            Screening decision dict
        """
        await self._rate_limit()

        # For meta-analysis projects, add automatic exclusion of reviews/meta-analyses
        # to prevent double-counting of patients
        exclusion_criteria = list(exclusion_criteria) if exclusion_criteria else []
        if review_type == "meta_analysis":
            meta_exclusion = "Meta-analyses, systematic reviews, narrative reviews, and pooled analyses (to avoid double-counting patients from primary studies)"
            if not any("meta-analy" in c.lower() or "review" in c.lower() for c in exclusion_criteria):
                exclusion_criteria.insert(0, meta_exclusion)

        # Format criteria
        inclusion_str = "\n".join(f"- {c}" for c in inclusion_criteria) if inclusion_criteria else "- Not specified"
        exclusion_str = "\n".join(f"- {c}" for c in exclusion_criteria) if exclusion_criteria else "- Not specified"

        # Format authors
        authors = article.get("authors", [])
        authors_str = ", ".join(authors[:5]) if authors else "Not available"
        if len(authors) > 5:
            authors_str += f" et al. ({len(authors)} authors)"

        prompt = SCREENING_PROMPT.format(
            question=research_question,
            inclusion_criteria=inclusion_str,
            exclusion_criteria=exclusion_str,
            title=article.get("title", "No title"),
            abstract=article.get("abstract", "No abstract available"),
            authors=authors_str,
            year=article.get("year", "Unknown"),
            journal=article.get("journal", "Unknown"),
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            content = response.content[0].text

            # Parse JSON response
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            # Validate and normalize response
            decision = result.get("decision", "maybe").lower()
            if decision not in ["include", "exclude", "maybe"]:
                decision = "maybe"

            confidence = result.get("confidence", 50)
            if not isinstance(confidence, int):
                try:
                    confidence = int(confidence)
                except (ValueError, TypeError):
                    confidence = 50
            confidence = max(0, min(100, confidence))

            return {
                "ai_decision": decision,
                "ai_confidence": confidence,
                "ai_reasoning": result.get("reasoning", ""),
                "ai_study_type": result.get("study_type"),
                "ai_relevant_criteria": result.get("relevant_criteria", []),
                "ai_red_flags": result.get("red_flags", []),
            }

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Claude response: {e}")
            return {
                "ai_decision": "maybe",
                "ai_confidence": 0,
                "ai_reasoning": f"Error parsing response: {e}",
                "ai_study_type": None,
                "ai_relevant_criteria": [],
                "ai_red_flags": ["Parse error"],
            }
        except Exception as e:
            logger.error(f"Error screening article: {e}")
            return {
                "ai_decision": "maybe",
                "ai_confidence": 0,
                "ai_reasoning": f"Error: {e}",
                "ai_study_type": None,
                "ai_relevant_criteria": [],
                "ai_red_flags": ["Screening error"],
            }

    async def screen_batch(
        self,
        articles: List[Dict[str, Any]],
        research_question: str,
        inclusion_criteria: List[str],
        exclusion_criteria: List[str],
        pre_rank: bool = True,
        review_type: str = "meta_analysis",
    ) -> List[Dict[str, Any]]:
        """
        Screen a batch of articles.

        Args:
            articles: List of article dicts
            research_question: Research question
            inclusion_criteria: Inclusion criteria
            exclusion_criteria: Exclusion criteria
            pre_rank: Whether to pre-rank articles by embedding similarity
            review_type: "meta_analysis" (excludes reviews) or "systematic_review"

        Returns:
            List of articles with screening decisions
        """
        results = []

        # Pre-rank by embedding similarity if enabled
        if pre_rank and articles:
            logger.info("Pre-ranking articles by semantic similarity...")

            # Create combined texts for embedding
            texts = [
                f"{a.get('title', '')} {a.get('abstract', '')}"
                for a in articles
            ]

            # Rank by similarity
            rankings = await self.embedding_service.rank_by_similarity(
                research_question,
                texts,
            )

            # Reorder articles and add similarity scores
            ranked_articles = []
            for idx, score in rankings:
                article = articles[idx].copy()
                article["similarity_score"] = score
                ranked_articles.append(article)

            articles = ranked_articles
            logger.info("Pre-ranking complete")

        # Screen each article
        for i, article in enumerate(articles):
            logger.info(f"Screening article {i + 1}/{len(articles)}: {article.get('title', '')[:60]}...")

            screening_result = await self.screen_article(
                article,
                research_question,
                inclusion_criteria,
                exclusion_criteria,
                review_type=review_type,
            )

            # Combine article data with screening result
            result = {
                **article,
                **screening_result,
            }

            # Determine final decision based on thresholds
            result["final_decision"] = self._determine_final_decision(
                screening_result["ai_decision"],
                screening_result["ai_confidence"],
            )

            results.append(result)

        return results

    def _determine_final_decision(self, decision: str, confidence: int) -> Optional[str]:
        """
        Determine final decision based on AI decision and confidence.

        Conservative approach:
        - Include with high confidence -> include (pending user confirmation)
        - Exclude with very high confidence -> exclude (user can override)
        - Otherwise -> needs user review
        """
        if decision == "include" and confidence >= self.auto_include_confidence:
            return "include"
        elif decision == "exclude" and confidence >= self.auto_exclude_confidence:
            return "exclude"
        else:
            return None  # Needs user review

    async def detect_duplicates(
        self,
        articles: List[Dict[str, Any]],
        threshold: float = 0.95,
    ) -> List[Dict[str, Any]]:
        """
        Detect and mark duplicate articles.

        Args:
            articles: List of article dicts
            threshold: Similarity threshold for duplicate detection

        Returns:
            Articles with duplicate information added
        """
        if len(articles) < 2:
            return articles

        # Prepare title/abstract pairs
        pairs = [
            (a.get("title", ""), a.get("abstract", ""))
            for a in articles
        ]

        # Find duplicates
        duplicates = await self.embedding_service.find_duplicates(pairs, threshold)

        # Mark duplicates in articles
        duplicate_map = {}  # Maps duplicate article index to original
        for idx1, idx2, similarity in duplicates:
            if idx1 not in duplicate_map:
                duplicate_map[idx2] = idx1

        for i, article in enumerate(articles):
            if i in duplicate_map:
                article["is_duplicate"] = True
                article["duplicate_of_index"] = duplicate_map[i]
                article["duplicate_similarity"] = next(
                    (sim for i1, i2, sim in duplicates if i2 == i),
                    0.0
                )
            else:
                article["is_duplicate"] = False

        return articles

    def get_screening_summary(
        self,
        screenings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Get summary statistics for screening results.

        Args:
            screenings: List of screening result dicts

        Returns:
            Summary statistics
        """
        total = len(screenings)
        if total == 0:
            return {
                "total": 0,
                "ai_include": 0,
                "ai_exclude": 0,
                "ai_maybe": 0,
                "needs_review": 0,
                "auto_included": 0,
                "auto_excluded": 0,
                "duplicates": 0,
            }

        ai_include = sum(1 for s in screenings if s.get("ai_decision") == "include")
        ai_exclude = sum(1 for s in screenings if s.get("ai_decision") == "exclude")
        ai_maybe = sum(1 for s in screenings if s.get("ai_decision") == "maybe")

        auto_included = sum(1 for s in screenings if s.get("final_decision") == "include")
        auto_excluded = sum(1 for s in screenings if s.get("final_decision") == "exclude")
        needs_review = sum(1 for s in screenings if s.get("final_decision") is None)

        duplicates = sum(1 for s in screenings if s.get("is_duplicate", False))

        avg_confidence = sum(s.get("ai_confidence", 0) for s in screenings) / total

        return {
            "total": total,
            "ai_include": ai_include,
            "ai_exclude": ai_exclude,
            "ai_maybe": ai_maybe,
            "needs_review": needs_review,
            "auto_included": auto_included,
            "auto_excluded": auto_excluded,
            "duplicates": duplicates,
            "average_confidence": round(avg_confidence, 1),
        }
