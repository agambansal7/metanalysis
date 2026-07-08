"""
Tests for data extraction functionality.
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path


class TestPDFProcessor:
    """Tests for PDF processing."""

    @pytest.fixture
    def processor(self):
        # Mock settings to avoid needing env vars
        mock_settings = MagicMock()
        mock_settings.upload_dir = Path("/tmp/uploads")

        with patch('app.services.pdf_processor.get_settings', return_value=mock_settings):
            from app.services.pdf_processor import PDFProcessor
            return PDFProcessor()

    def test_clean_text_removes_multiple_newlines(self, processor):
        """Test text cleaning removes excessive newlines."""
        text = "Line 1\n\n\n\n\nLine 2"
        cleaned = processor._clean_text(text)
        assert "\n\n\n" not in cleaned
        assert "Line 1" in cleaned
        assert "Line 2" in cleaned

    def test_clean_text_removes_multiple_spaces(self, processor):
        """Test text cleaning removes excessive spaces."""
        text = "Word1    Word2     Word3"
        cleaned = processor._clean_text(text)
        assert "    " not in cleaned
        assert "Word1 Word2 Word3" == cleaned

    def test_clean_text_removes_hyphenation(self, processor):
        """Test text cleaning handles hyphenation at line breaks."""
        text = "This is a hyphen-\nated word."
        cleaned = processor._clean_text(text)
        assert "hyphenated" in cleaned

    def test_clean_text_handles_ligatures(self, processor):
        """Test text cleaning handles common ligatures."""
        text = "The \ufb01rst and \ufb02oor"
        cleaned = processor._clean_text(text)
        assert "first" in cleaned
        assert "floor" in cleaned

    def test_extract_sections_identifies_common_sections(self, processor):
        """Test section extraction identifies standard paper sections."""
        text = """
        Abstract
        This is the abstract text.

        Introduction
        This is the introduction.

        Methods
        These are the methods.

        Results
        These are the results.

        Discussion
        This is the discussion.

        References
        1. Reference one
        """

        sections = processor.extract_sections(text)

        assert "abstract" in sections
        assert "introduction" in sections
        assert "methods" in sections
        assert "results" in sections
        assert "discussion" in sections
        assert "references" in sections


class TestDataExtractor:
    """Tests for data extraction."""

    @pytest.fixture
    def extractor(self):
        mock_settings = MagicMock()
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.claude_model = "claude-sonnet-4-20250514"
        mock_settings.upload_dir = Path("/tmp/uploads")

        with patch('app.services.data_extractor.get_settings', return_value=mock_settings), \
             patch('app.services.data_extractor.Anthropic'), \
             patch('app.services.pdf_processor.get_settings', return_value=mock_settings):
            from app.services.data_extractor import DataExtractor
            return DataExtractor()

    def test_validate_extraction_converts_year_to_int(self, extractor):
        """Test validation converts year to integer."""
        data = {
            "metadata": {"year": "2023"},
            "population": {},
            "intervention": {},
            "comparator": {},
            "outcomes": [],
            "risk_of_bias": {},
        }

        validated = extractor._validate_extraction(data)

        assert validated["metadata"]["year"] == 2023

    def test_validate_extraction_handles_invalid_year(self, extractor):
        """Test validation handles invalid year."""
        data = {
            "metadata": {"year": "invalid"},
            "population": {},
            "intervention": {},
            "comparator": {},
            "outcomes": [],
            "risk_of_bias": {},
        }

        validated = extractor._validate_extraction(data)

        assert validated["metadata"]["year"] is None

    def test_validate_extraction_normalizes_rob_values(self, extractor):
        """Test validation normalizes risk of bias values."""
        data = {
            "metadata": {},
            "population": {},
            "intervention": {},
            "comparator": {},
            "outcomes": [],
            "risk_of_bias": {
                "randomization": "Low",
                "deviations": "Some Concerns",
                "missing_data": "HIGH",
                "measurement": "Invalid",
            },
        }

        validated = extractor._validate_extraction(data)

        rob = validated["risk_of_bias"]
        assert rob["randomization"] == "low"
        assert rob["deviations"] == "some_concerns"
        assert rob["missing_data"] == "high"
        assert rob["measurement"] == "unclear"  # Invalid becomes unclear

    def test_empty_extraction_returns_correct_structure(self, extractor):
        """Test empty extraction returns proper structure."""
        result = extractor._empty_extraction("Test error")

        assert "metadata" in result
        assert "population" in result
        assert "intervention" in result
        assert "comparator" in result
        assert "outcomes" in result
        assert "risk_of_bias" in result
        assert "Test error" in result["extraction_notes"]

    def test_map_extraction_to_study(self, extractor):
        """Test mapping extraction to study model fields."""
        extraction = {
            "metadata": {
                "first_author": "Smith",
                "year": 2023,
                "journal": "NEJM",
                "study_design": "RCT",
            },
            "population": {
                "total_n": 1000,
                "intervention_n": 500,
                "control_n": 500,
                "mean_age": 65.5,
            },
            "intervention": {
                "name": "Drug A",
                "dose": "10mg daily",
            },
            "comparator": {
                "type": "placebo",
            },
            "follow_up_duration": "12 months",
            "risk_of_bias": {
                "randomization": "low",
                "overall": "low",
            },
        }

        mapped = extractor.map_extraction_to_study(extraction)

        assert mapped["first_author"] == "Smith"
        assert mapped["year"] == 2023
        assert mapped["total_n"] == 1000
        assert mapped["intervention_name"] == "Drug A"
        assert mapped["comparator_type"] == "placebo"
        assert mapped["rob_randomization"] == "low"

    def test_map_outcomes_to_model_continuous(self, extractor):
        """Test mapping continuous outcomes."""
        outcomes = [
            {
                "name": "Blood pressure",
                "result_type": "continuous",
                "intervention_result": {"mean": 120, "sd": 10, "n": 100},
                "control_result": {"mean": 130, "sd": 12, "n": 100},
                "effect_estimate": {"md": -10, "ci_lower": -15, "ci_upper": -5},
                "p_value": 0.001,
            }
        ]

        mapped = extractor.map_outcomes_to_model(outcomes, study_id=1)

        assert len(mapped) == 1
        outcome = mapped[0]
        assert outcome["study_id"] == 1
        assert outcome["name"] == "Blood pressure"
        assert outcome["result_type"] == "continuous"
        assert outcome["intervention_mean"] == 120
        assert outcome["control_mean"] == 130
        assert outcome["mean_difference"] == -10

    def test_map_outcomes_to_model_binary(self, extractor):
        """Test mapping binary outcomes."""
        outcomes = [
            {
                "name": "Mortality",
                "result_type": "binary",
                "intervention_result": {"events": 10, "total": 100},
                "control_result": {"events": 20, "total": 100},
                "effect_estimate": {"or": 0.44, "ci_lower": 0.20, "ci_upper": 0.98},
            }
        ]

        mapped = extractor.map_outcomes_to_model(outcomes, study_id=1)

        outcome = mapped[0]
        assert outcome["intervention_events"] == 10
        assert outcome["intervention_total"] == 100
        assert outcome["control_events"] == 20
        assert outcome["odds_ratio"] == 0.44

    def test_map_outcomes_to_model_time_to_event(self, extractor):
        """Test mapping time-to-event outcomes."""
        outcomes = [
            {
                "name": "Time to death",
                "result_type": "time_to_event",
                "effect_estimate": {"hr": 0.75, "ci_lower": 0.60, "ci_upper": 0.95},
            }
        ]

        mapped = extractor.map_outcomes_to_model(outcomes, study_id=1)

        outcome = mapped[0]
        assert outcome["hazard_ratio"] == 0.75
        assert outcome["hazard_ratio_ci_lower"] == 0.60
        assert outcome["hazard_ratio_ci_upper"] == 0.95
