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
        mock_settings.claude_model = "claude-sonnet-4-20250514"
        mock_settings.openai_api_key = "test-key"
        mock_settings.embedding_model = "text-embedding-3-small"
        mock_settings.embedding_dimensions = 1536
        mock_settings.openai_requests_per_minute = 3000
        mock_settings.claude_requests_per_minute = 50
        mock_settings.auto_include_confidence = 70
        mock_settings.auto_exclude_confidence = 90

        with patch('app.services.screening_service.get_settings', return_value=mock_settings), \
             patch('app.services.screening_service.Anthropic'), \
             patch('app.services.embedding_service.get_settings', return_value=mock_settings), \
             patch('app.services.embedding_service.OpenAI'):
            from app.services.screening_service import ScreeningService
            return ScreeningService()

    def test_high_confidence_include_still_requires_human_review(self, service):
        """AI confidence must never become a final eligibility decision."""
        decision = service._determine_final_decision("include", 85)
        assert decision is None

    def test_high_confidence_exclude_still_requires_human_review(self, service):
        """High-confidence exclusions still require human review."""
        decision = service._determine_final_decision("exclude", 95)
        assert decision is None

    def test_determine_final_decision_low_confidence_needs_review(self, service):
        """Test low confidence requires review."""
        decision = service._determine_final_decision("include", 50)
        assert decision is None  # Needs review

    def test_determine_final_decision_maybe_needs_review(self, service):
        """Test maybe decision requires review."""
        decision = service._determine_final_decision("maybe", 60)
        assert decision is None

    def test_determine_final_decision_exclude_below_threshold(self, service):
        """Test exclude below threshold needs review."""
        decision = service._determine_final_decision("exclude", 80)
        assert decision is None  # Needs review (below 90%)

    @pytest.mark.asyncio
    async def test_screen_article_parses_response(self, service):
        """Test screening parses Claude response correctly."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='''
        {
            "decision": "include",
            "confidence": 85,
            "reasoning": "RCT comparing SGLT2i to placebo",
            "study_type": "RCT",
            "relevant_criteria": ["randomized controlled trial"],
            "red_flags": []
        }
        ''')]

        service.client.messages.create = MagicMock(return_value=mock_response)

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
