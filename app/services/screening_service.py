"""
AI-powered title/abstract screening using Claude.
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic
from app.utils.claude_response import get_response_text

from app.config import (
    SCREENING_ARTICLE_ITEM_TEMPLATE,
    SCREENING_ARTICLE_TEMPLATE,
    SCREENING_CRITERIA_TEMPLATE,
    SCREENING_GUIDANCE,
    SCREENING_OUTPUT_BATCH,
    SCREENING_OUTPUT_SINGLE,
    SCREENING_OUTPUT_TERSE,
    SCREENING_SYSTEM_PROMPT,
    get_settings,
)
from app.models.database import Article, Screening
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class ScreeningService:
    """Service for AI-powered article screening.

    Speed/accuracy design:
    - Two-model cascade: a fast model (screening_model) screens every article; only
      uncertain calls ("maybe" or low confidence) are escalated to escalation_model.
    - Articles are batched several-per-call to cut per-call overhead; a malformed batch
      falls back to one-article-at-a-time so nothing is dropped.
    - Extended thinking is disabled for screening (a classification task) for speed.
    - Calls run concurrently, bounded by a semaphore.
    """

    def __init__(self):
        settings = get_settings()
        self.client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        # Fast first-pass model; falls back to the general model if unset.
        self.model = getattr(settings, "screening_model", None) or settings.claude_model
        self.escalation_model = getattr(settings, "escalation_model", None) or settings.claude_model
        self.enable_escalation = getattr(settings, "enable_screening_escalation", True)
        self.escalate_below = getattr(settings, "screening_escalate_below_confidence", 75)
        self.articles_per_call = max(1, getattr(settings, "screening_articles_per_call", 8))
        self.embedding_service = EmbeddingService()

        # Concurrency: run multiple screening calls at once (bounded).
        self.concurrency = getattr(settings, "screening_concurrency", 8)
        self.max_retries = 3
        from app.utils.usage import new_counter
        self.usage = new_counter()

    async def _create(self, model: str, system_blocks, user_text: str, max_tokens: int):
        """One Messages call with extended thinking disabled (screening needs no CoT)."""
        from app.utils.usage import add_usage
        resp = await self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            thinking={"type": "disabled"},
            system=system_blocks,
            messages=[{"role": "user", "content": user_text}],
        )
        add_usage(self.usage, resp)
        return resp

    @staticmethod
    def _parse_json(content: str):
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        return json.loads(content.strip())

    @staticmethod
    def _normalize_decision(result: dict, has_abstract: bool, model: str) -> Dict[str, Any]:
        """Turn a raw decision object into the stored screening-result shape."""
        decision = str(result.get("decision", "maybe")).lower()
        if decision not in ["include", "exclude", "maybe"]:
            decision = "maybe"
        confidence = result.get("confidence", 50)
        if not isinstance(confidence, int):
            try:
                confidence = int(float(confidence))
            except (ValueError, TypeError):
                confidence = 50
        confidence = max(0, min(100, confidence))
        reasoning = result.get("reasoning", "") or ""
        if not has_abstract:
            reasoning = f"(no abstract) {reasoning}".strip()
        return {
            "ai_decision": decision,
            "ai_confidence": confidence,
            "ai_reasoning": reasoning,
            "ai_study_type": result.get("study_type"),
            "ai_relevant_criteria": result.get("relevant_criteria", []),
            "ai_red_flags": result.get("red_flags", []),
            "ai_exclusion_reason": result.get("exclusion_reason") if decision == "exclude" else None,
            "ai_model": model,
            "has_abstract": has_abstract,
            "screening_error": False,
        }

    @staticmethod
    def _build_criteria_text(
        research_question: str,
        inclusion_criteria: List[str],
        exclusion_criteria: List[str],
        review_type: str = "meta_analysis",
    ) -> str:
        """Build the per-project criteria block (identical for every article in a run)."""
        exclusion_criteria = list(exclusion_criteria) if exclusion_criteria else []
        # For meta-analyses, automatically exclude reviews to avoid double-counting patients.
        if review_type == "meta_analysis":
            meta_exclusion = (
                "Meta-analyses, systematic reviews, narrative reviews, and pooled analyses "
                "(to avoid double-counting patients from primary studies)"
            )
            if not any("meta-analy" in c.lower() or "review" in c.lower() for c in exclusion_criteria):
                exclusion_criteria.insert(0, meta_exclusion)

        inclusion_str = "\n".join(f"- {c}" for c in inclusion_criteria) if inclusion_criteria else "- Not specified"
        exclusion_str = "\n".join(f"- {c}" for c in exclusion_criteria) if exclusion_criteria else "- Not specified"
        return SCREENING_CRITERIA_TEMPLATE.format(
            question=research_question,
            inclusion_criteria=inclusion_str,
            exclusion_criteria=exclusion_str,
        )

    @staticmethod
    def _format_authors(authors) -> str:
        authors = authors or []
        if not authors:
            return "Not available"
        authors_str = ", ".join(authors[:5])
        if len(authors) > 5:
            authors_str += f" et al. ({len(authors)} authors)"
        return authors_str

    async def screen_article(
        self,
        article: Dict[str, Any],
        research_question: str,
        inclusion_criteria: List[str],
        exclusion_criteria: List[str],
        review_type: str = "meta_analysis",
        criteria_text: Optional[str] = None,
        model: Optional[str] = None,
        terse: bool = False,
    ) -> Dict[str, Any]:
        """
        Screen a single article using Claude (advisory recommendation only).

        The AI never sets a final decision; a human reviewer has the final say.
        `model` defaults to the fast first-pass model; escalation passes the strong model.
        `terse` uses the reduced output schema (decision/confidence/exclusion_reason only)
        to minimise generated tokens — the dominant screening latency.
        """
        if criteria_text is None:
            criteria_text = self._build_criteria_text(
                research_question, inclusion_criteria, exclusion_criteria, review_type
            )
        model = model or self.model

        abstract = (article.get("abstract") or "").strip()
        has_abstract = bool(abstract)

        article_text = SCREENING_ARTICLE_TEMPLATE.format(
            title=article.get("title") or "No title",
            abstract=abstract if has_abstract else "No abstract available (screen on title only).",
            authors=self._format_authors(article.get("authors")),
            year=article.get("year") or "Unknown",
            journal=article.get("journal") or "Unknown",
        )

        # Static system prefix (guidance + output format + per-project criteria) is
        # marked cacheable so repeated calls in a run reuse it. Terse mode swaps in the
        # reduced output schema and a smaller token budget.
        output_format = SCREENING_OUTPUT_TERSE if terse else SCREENING_OUTPUT_SINGLE
        max_tokens = 256 if terse else 1024
        system_blocks = [
            {"type": "text", "text": SCREENING_GUIDANCE + "\n\n" + output_format,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": criteria_text, "cache_control": {"type": "ephemeral"}},
        ]

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self._create(model, system_blocks, article_text, max_tokens)
                result = self._parse_json(get_response_text(response))
                return self._normalize_decision(result, has_abstract, model)
            except Exception as e:  # includes JSONDecodeError and API errors
                last_error = e
                logger.warning(f"Screening attempt {attempt}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** (attempt - 1))  # 1s, 2s backoff

        # All retries failed: flag for human review, never silently drop.
        logger.error(f"Screening failed after {self.max_retries} attempts: {last_error}")
        reasoning = f"Screening error after {self.max_retries} attempts: {last_error}"
        if not has_abstract:
            reasoning = f"(no abstract) {reasoning}"
        return {
            "ai_decision": "maybe",
            "ai_confidence": 0,
            "ai_reasoning": reasoning,
            "ai_study_type": None,
            "ai_relevant_criteria": [],
            "ai_red_flags": ["Screening error"],
            "ai_exclusion_reason": None,
            "ai_model": model,
            "has_abstract": has_abstract,
            "screening_error": True,
        }

    async def screen_fulltext(
        self,
        article: Dict[str, Any],
        research_question: str,
        inclusion_criteria: List[str],
        exclusion_criteria: List[str],
        review_type: str = "meta_analysis",
        criteria_text: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full-text (second-stage) eligibility screening against the article's full text.

        Uses the strong model by default, since this is the definitive eligibility check.
        Advisory only. Returns ft_* fields.
        """
        from app.config import FULLTEXT_ARTICLE_TEMPLATE, FULLTEXT_SCREENING_SYSTEM_PROMPT

        if criteria_text is None:
            criteria_text = self._build_criteria_text(
                research_question, inclusion_criteria, exclusion_criteria, review_type
            )
        model = model or self.escalation_model  # full text -> use the strong model

        full_text = (article.get("full_text") or "").strip()
        if not full_text:
            return {
                "ft_decision": None,
                "ft_confidence": None,
                "ft_reasoning": "No full text available; upload a PDF to run full-text screening.",
                "ft_exclusion_reason": None,
                "ft_model": None,
                "ft_error": True,
            }

        # Truncate very long texts to stay within context while keeping methods/results.
        max_chars = 120000
        if len(full_text) > max_chars:
            full_text = full_text[:max_chars]

        user_text = FULLTEXT_ARTICLE_TEMPLATE.format(
            title=article.get("title") or "No title",
            year=article.get("year") or "Unknown",
            journal=article.get("journal") or "Unknown",
            full_text=full_text,
        )
        system_blocks = [
            {"type": "text", "text": FULLTEXT_SCREENING_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": criteria_text, "cache_control": {"type": "ephemeral"}},
        ]

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self._create(model, system_blocks, user_text, 1024)
                result = self._parse_json(get_response_text(response))
                decision = str(result.get("decision", "maybe")).lower()
                if decision not in ["include", "exclude", "maybe"]:
                    decision = "maybe"
                conf = result.get("confidence", 50)
                try:
                    conf = max(0, min(100, int(float(conf))))
                except (ValueError, TypeError):
                    conf = 50
                return {
                    "ft_decision": decision,
                    "ft_confidence": conf,
                    "ft_reasoning": result.get("reasoning", "") or "",
                    "ft_exclusion_reason": result.get("exclusion_reason") if decision == "exclude" else None,
                    "ft_model": model,
                    "ft_error": False,
                }
            except Exception as e:
                last_error = e
                logger.warning(f"Full-text screening attempt {attempt}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** (attempt - 1))

        logger.error(f"Full-text screening failed after retries: {last_error}")
        return {
            "ft_decision": "maybe",
            "ft_confidence": 0,
            "ft_reasoning": f"Full-text screening error: {last_error}",
            "ft_exclusion_reason": None,
            "ft_model": model,
            "ft_error": True,
        }

    async def _screen_group(
        self,
        group: List[Dict[str, Any]],
        criteria_text: str,
        model: str,
        terse: bool = False,
    ) -> List[Dict[str, Any]]:
        """Screen several articles in ONE call (#5). On any problem, fall back to
        one-article-at-a-time so nothing is dropped or misaligned."""
        if len(group) == 1:
            r = await self.screen_article(
                group[0], "", [], [], criteria_text=criteria_text, model=model, terse=terse
            )
            return [r]

        # Build a numbered block of articles; only this part is uncached.
        items = []
        for i, a in enumerate(group):
            abstract = (a.get("abstract") or "").strip()
            items.append(SCREENING_ARTICLE_ITEM_TEMPLATE.format(
                index=i,
                title=a.get("title") or "No title",
                abstract=abstract if abstract else "No abstract available (screen on title only).",
                authors=self._format_authors(a.get("authors")),
                year=a.get("year") or "Unknown",
                journal=a.get("journal") or "Unknown",
            ))
        user_text = (
            f"Screen the following {len(group)} articles. Return the JSON array only.\n\n"
            + "\n\n".join(items)
        )
        system_blocks = [
            {"type": "text", "text": SCREENING_GUIDANCE + "\n\n" + SCREENING_OUTPUT_BATCH,
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": criteria_text, "cache_control": {"type": "ephemeral"}},
        ]

        try:
            response = await self._create(model, system_blocks, user_text, 4096)
            parsed = self._parse_json(get_response_text(response))
            if not isinstance(parsed, list) or len(parsed) != len(group):
                raise ValueError(f"batch returned {len(parsed) if isinstance(parsed, list) else 'non-list'} for {len(group)} articles")
            # Align by explicit index when present, else by order.
            by_index = {}
            for obj in parsed:
                idx = obj.get("index")
                if isinstance(idx, int) and 0 <= idx < len(group):
                    by_index[idx] = obj
            results = []
            for i, a in enumerate(group):
                obj = by_index.get(i, parsed[i] if i < len(parsed) else {})
                has_abstract = bool((a.get("abstract") or "").strip())
                results.append(self._normalize_decision(obj, has_abstract, model))
            return results
        except Exception as e:
            logger.warning(f"Batched screening failed ({e}); falling back to per-article for this group of {len(group)}")
            return [
                await self.screen_article(a, "", [], [], criteria_text=criteria_text, model=model)
                for a in group
            ]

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
        Screen a batch of articles concurrently (bounded by self.concurrency).

        All decisions are advisory; final_decision is left None for human review.
        """
        # Pre-rank by embedding similarity (#6): prioritise the most relevant articles
        # so includes surface early. Ranking is used for ordering ONLY — never to
        # auto-exclude, which would risk recall.
        if pre_rank and articles:
            logger.info("Pre-ranking articles by semantic similarity...")
            texts = [f"{a.get('title', '')} {a.get('abstract', '')}" for a in articles]
            rankings = await self.embedding_service.rank_by_similarity(research_question, texts)
            ranked_articles = []
            for idx, score in rankings:
                article = articles[idx].copy()
                article["similarity_score"] = score
                ranked_articles.append(article)
            articles = ranked_articles
            logger.info("Pre-ranking complete")

        criteria_text = self._build_criteria_text(
            research_question, inclusion_criteria, exclusion_criteria, review_type
        )

        total = len(articles)
        semaphore = asyncio.Semaphore(self.concurrency)

        # ---- First pass: fast model, batched several articles per call (#1, #2, #3, #5) ----
        groups = [
            articles[i:i + self.articles_per_call]
            for i in range(0, total, self.articles_per_call)
        ]
        done = 0

        async def _run_group(group):
            nonlocal done
            async with semaphore:
                # Terse output on the fast pass: only decision/confidence/exclusion_reason,
                # which cuts generated tokens (the dominant latency). Full reasoning is
                # produced later for the escalated subset (includes + uncertain cases).
                res = await self._screen_group(group, criteria_text, self.model, terse=True)
            done += len(group)
            logger.info(f"First-pass screened {done}/{total} (fast model, terse)")
            return res

        group_results = await asyncio.gather(*[_run_group(g) for g in groups])
        # Flatten back to article order, attaching each decision to its article.
        results: List[Dict[str, Any]] = []
        for group, res in zip(groups, group_results):
            for article, decision in zip(group, res):
                merged = {**article, **decision, "final_decision": None}
                results.append(merged)

        # ---- Cascade: escalate uncertain calls to the strong model (#1) ----
        if self.enable_escalation and self.escalation_model != self.model:
            # Recall guard: a confident fast-model EXCLUDE of a highly-relevant article
            # (top similarity tier) is the costliest possible error, and it bypasses the
            # confidence trigger — so re-check those with the strong model too.
            sims = [r.get("similarity_score") for r in results if r.get("similarity_score") is not None]
            high_sim = None
            if sims:
                ranked = sorted(sims, reverse=True)
                high_sim = ranked[max(0, int(len(ranked) * 0.15) - 1)]  # ~top 15%

            def _needs_escalation(r):
                if r.get("screening_error"):
                    return False
                # Always confirm INCLUDES with the strong model: they are the few, most
                # important decisions, and the fast pass gave them no reasoning (terse).
                if r["ai_decision"] == "include":
                    return True
                if r["ai_decision"] == "maybe" or r["ai_confidence"] < self.escalate_below:
                    return True
                if (
                    high_sim is not None
                    and r["ai_decision"] == "exclude"
                    and r.get("similarity_score") is not None
                    and r["similarity_score"] >= high_sim
                ):
                    return True
                return False

            to_escalate = [r for r in results if _needs_escalation(r)]
            if to_escalate:
                logger.info(
                    f"Escalating {len(to_escalate)}/{total} uncertain articles to {self.escalation_model}"
                )

                async def _escalate(r):
                    async with semaphore:
                        strong = await self.screen_article(
                            r, "", [], [], criteria_text=criteria_text, model=self.escalation_model
                        )
                    strong["escalated"] = True
                    r.update(strong)
                    return r

                await asyncio.gather(*[_escalate(r) for r in to_escalate])

        return results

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
