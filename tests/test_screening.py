"""
Tests for screening functionality.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np


class TestEmbeddingService:
    """Tests for embedding service."""

    @pytest.fixture
    def service(self):
        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.embedding_model = "text-embedding-3-small"
        mock_settings.embedding_dimensions = 1536
        mock_settings.openai_requests_per_minute = 3000

        with patch('app.services.embedding_service.get_settings', return_value=mock_settings), \
             patch('app.services.embedding_service.OpenAI'):
            from app.services.embedding_service import EmbeddingService
            return EmbeddingService()

    def test_cosine_similarity_identical_vectors(self, service):
        """Test cosine similarity returns 1 for identical vectors."""
        vec = [1.0, 2.0, 3.0]
        similarity = service.cosine_similarity(vec, vec)
        assert abs(similarity - 1.0) < 0.0001

    def test_cosine_similarity_orthogonal_vectors(self, service):
        """Test cosine similarity returns 0 for orthogonal vectors."""
        vec1 = [1.0, 0.0, 0.0]
        vec2 = [0.0, 1.0, 0.0]
        similarity = service.cosine_similarity(vec1, vec2)
        assert abs(similarity) < 0.0001

    def test_cosine_similarity_opposite_vectors(self, service):
        """Test cosine similarity returns -1 for opposite vectors."""
        vec1 = [1.0, 2.0, 3.0]
        vec2 = [-1.0, -2.0, -3.0]
        similarity = service.cosine_similarity(vec1, vec2)
        assert abs(similarity - (-1.0)) < 0.0001

    def test_cosine_similarity_handles_zero_vector(self, service):
        """Test cosine similarity handles zero vectors."""
        vec1 = [1.0, 2.0, 3.0]
        vec2 = [0.0, 0.0, 0.0]
        similarity = service.cosine_similarity(vec1, vec2)
        assert similarity == 0.0

    def test_cosine_similarity_handles_empty_vectors(self, service):
        """Test cosine similarity handles empty vectors."""
        similarity = service.cosine_similarity([], [])
        assert similarity == 0.0


class TestScreeningService:
    """Tests for screening service."""

    @pytest.fixture
    def service(self):
        mock_settings = MagicMock()
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.claude_model = "claude-sonnet-5"
        mock_settings.screening_model = "claude-haiku-4-5-20251001"
        mock_settings.escalation_model = "claude-sonnet-5"
        mock_settings.enable_screening_escalation = True
        mock_settings.screening_escalate_below_confidence = 75
        mock_settings.screening_articles_per_call = 1
        mock_settings.openai_api_key = "test-key"
        mock_settings.embedding_model = "text-embedding-3-small"
        mock_settings.embedding_dimensions = 1536
        mock_settings.openai_requests_per_minute = 3000
        mock_settings.claude_requests_per_minute = 50
        mock_settings.screening_concurrency = 8

        with patch('app.services.screening_service.get_settings', return_value=mock_settings), \
             patch('app.services.screening_service.AsyncAnthropic'), \
             patch('app.services.embedding_service.get_settings', return_value=mock_settings), \
             patch('app.services.embedding_service.OpenAI'):
            from app.services.screening_service import ScreeningService
            return ScreeningService()

    @staticmethod
    def _mock_response(text, include_thinking=True):
        """Build a Messages-API-shaped response, optionally with a leading thinking block."""
        blocks = []
        if include_thinking:
            thinking = MagicMock()
            thinking.type = "thinking"
            thinking.text = None  # thinking blocks have no .text -> must be skipped
            blocks.append(thinking)
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = text
        blocks.append(text_block)
        resp = MagicMock()
        resp.content = blocks
        return resp

    @pytest.mark.asyncio
    async def test_screen_article_parses_response(self, service):
        """Screening parses the text block even when a thinking block comes first."""
        service.client.messages.create = AsyncMock(return_value=self._mock_response('''
        {
            "decision": "include",
            "confidence": 85,
            "reasoning": "RCT comparing SGLT2i to placebo",
            "exclusion_reason": null,
            "study_type": "RCT",
            "relevant_criteria": ["randomized controlled trial"],
            "red_flags": []
        }
        '''))

        article = {
            "title": "Test Article",
            "abstract": "Test abstract",
            "authors": ["Smith J"],
            "year": 2023,
            "journal": "Test Journal",
        }

        result = await service.screen_article(
            article,
            "Effect of SGLT2i on heart failure",
            ["RCT", "Heart failure patients"],
            ["Animal studies"],
        )

        assert result["ai_decision"] == "include"
        assert result["ai_confidence"] == 85
        assert result["ai_study_type"] == "RCT"
        assert result["has_abstract"] is True
        assert result["screening_error"] is False
        # Advisory only: screen_article never sets a final decision.
        assert "final_decision" not in result or result.get("final_decision") is None

    @pytest.mark.asyncio
    async def test_screen_article_flags_missing_abstract(self, service):
        """An article with no abstract is flagged and its reasoning is prefixed."""
        service.client.messages.create = AsyncMock(return_value=self._mock_response('''
        {"decision": "maybe", "confidence": 20, "reasoning": "insufficient info",
         "exclusion_reason": null, "study_type": "unclear", "relevant_criteria": [], "red_flags": []}
        '''))
        article = {"title": "No abstract here", "abstract": None, "authors": [], "year": 2023, "journal": "J"}
        result = await service.screen_article(article, "q", ["inc"], ["exc"])
        assert result["has_abstract"] is False
        assert result["ai_reasoning"].startswith("(no abstract)")

    @pytest.mark.asyncio
    async def test_screen_article_retries_then_flags_error(self, service):
        """After all retries fail, the article is flagged for human review, not dropped."""
        service.max_retries = 2
        service.client.messages.create = AsyncMock(side_effect=RuntimeError("API down"))
        with patch('app.services.screening_service.asyncio.sleep', new=AsyncMock()):
            result = await service.screen_article(
                {"title": "T", "abstract": "A", "authors": [], "year": 2023, "journal": "J"},
                "q", ["inc"], ["exc"],
            )
        assert result["screening_error"] is True
        assert result["ai_decision"] == "maybe"
        assert service.client.messages.create.await_count == 2

    @pytest.mark.asyncio
    async def test_screen_batch_is_advisory_only(self, service):
        """screen_batch leaves final_decision None for every article (human has final say)."""
        service.client.messages.create = AsyncMock(return_value=self._mock_response('''
        {"decision": "exclude", "confidence": 95, "reasoning": "wrong design",
         "exclusion_reason": "design", "study_type": "review", "relevant_criteria": [], "red_flags": []}
        '''))
        articles = [
            {"id": i, "title": f"A{i}", "abstract": "x", "authors": [], "year": 2023, "journal": "J"}
            for i in range(5)
        ]
        results = await service.screen_batch(articles, "q", ["inc"], ["exc"], pre_rank=False)
        assert len(results) == 5
        assert all(r["final_decision"] is None for r in results)
        assert all(r["ai_exclusion_reason"] == "design" for r in results)

    def test_get_screening_summary(self, service):
        """Test screening summary calculation."""
        screenings = [
            {"ai_decision": "include", "ai_confidence": 90, "final_decision": "include"},
            {"ai_decision": "include", "ai_confidence": 60, "final_decision": None},
            {"ai_decision": "exclude", "ai_confidence": 95, "final_decision": "exclude"},
            {"ai_decision": "maybe", "ai_confidence": 50, "final_decision": None},
            {"ai_decision": "exclude", "ai_confidence": 95, "final_decision": "exclude", "is_duplicate": True},
        ]

        summary = service.get_screening_summary(screenings)

        assert summary["total"] == 5
        assert summary["ai_include"] == 2
        assert summary["ai_exclude"] == 2
        assert summary["ai_maybe"] == 1
        assert summary["auto_included"] == 1
        assert summary["auto_excluded"] == 2
        assert summary["needs_review"] == 2
        assert summary["duplicates"] == 1


class TestDuplicateDetection:
    """Tests for duplicate detection."""

    @pytest.mark.asyncio
    async def test_find_duplicates_identifies_similar_articles(self):
        """Test duplicate detection finds similar articles."""
        mock_settings = MagicMock()
        mock_settings.openai_api_key = "test-key"
        mock_settings.embedding_model = "text-embedding-3-small"
        mock_settings.embedding_dimensions = 1536
        mock_settings.openai_requests_per_minute = 3000

        with patch('app.services.embedding_service.get_settings', return_value=mock_settings), \
             patch('app.services.embedding_service.OpenAI'):
            from app.services.embedding_service import EmbeddingService
            service = EmbeddingService()

            # Mock embeddings - articles 0 and 2 are similar
            mock_embeddings = [
                [1.0, 0.0, 0.0],  # Article 0
                [0.0, 1.0, 0.0],  # Article 1 (different)
                [0.99, 0.1, 0.0],  # Article 2 (similar to 0)
            ]

            service.get_embeddings_batch = AsyncMock(return_value=mock_embeddings)

            pairs = [
                ("Title A", "Abstract A"),
                ("Title B", "Abstract B"),
                ("Title A variant", "Abstract A with slight changes"),
            ]

            duplicates = await service.find_duplicates(pairs, threshold=0.95)

            # Articles 0 and 2 should be detected as duplicates
            assert len(duplicates) >= 1
            # First duplicate should be between index 0 and 2
            assert duplicates[0][0] == 0
            assert duplicates[0][1] == 2
