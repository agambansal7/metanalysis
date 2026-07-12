"""
Tests for search functionality.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestSearchStrategyGenerator:
    """Tests for search strategy generation."""

    @pytest.fixture
    def generator(self):
        mock_settings = MagicMock()
        mock_settings.anthropic_api_key = "test-key"
        mock_settings.claude_model = "claude-sonnet-4-20250514"

        with patch('app.services.search_strategy.get_settings', return_value=mock_settings), \
             patch('app.services.search_strategy.Anthropic'):
            from app.services.search_strategy import SearchStrategyGenerator
            return SearchStrategyGenerator()

    @pytest.mark.asyncio
    async def test_generate_strategy_returns_required_fields(self, generator):
        """Test that generated strategy contains all required fields."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type='text', text='''
        {
            "pico": {
                "population": "Adults with heart failure",
                "intervention": "SGLT2 inhibitors",
                "comparison": "Placebo",
                "outcomes": ["mortality", "hospitalization"]
            },
            "mesh_terms": {
                "population": ["Heart Failure"],
                "intervention": ["Sodium-Glucose Transporter 2 Inhibitors"],
                "outcome": ["Mortality", "Hospitalization"]
            },
            "keywords": {
                "population": ["heart failure", "HF"],
                "intervention": ["SGLT2", "empagliflozin", "dapagliflozin"],
                "outcome": ["death", "hospitalization"]
            },
            "pubmed_query": "(Heart Failure[MeSH] OR heart failure[tiab]) AND (SGLT2[tiab])",
            "cochrane_query": "(heart failure):ti,ab AND (SGLT2):ti,ab"
        }
        ''')]

        generator.client.messages.create = MagicMock(return_value=mock_response)

        result = await generator.generate_strategy("Effect of SGLT2 inhibitors on heart failure")

        assert "pico" in result
        assert "mesh_terms" in result
        assert "keywords" in result
        assert "pubmed_query" in result
        assert "cochrane_query" in result

    @pytest.mark.asyncio
    async def test_generate_strategy_extracts_pico(self, generator):
        """Test PICO extraction from research question."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(type='text', text='''
        {
            "pico": {
                "population": "Patients with type 2 diabetes",
                "intervention": "Metformin",
                "comparison": "Placebo",
                "outcomes": ["HbA1c reduction"]
            },
            "mesh_terms": {"population": [], "intervention": [], "outcome": []},
            "keywords": {"population": [], "intervention": [], "outcome": []},
            "pubmed_query": "test query",
            "cochrane_query": "test query"
        }
        ''')]

        generator.client.messages.create = MagicMock(return_value=mock_response)

        result = await generator.generate_strategy("Effect of metformin on HbA1c in type 2 diabetes")

        pico = result["pico"]
        assert "population" in pico
        assert "intervention" in pico
        assert "comparison" in pico
        assert "outcomes" in pico


class TestPubMedClient:
    """Tests for PubMed API client."""

    @pytest.fixture
    def client(self):
        mock_settings = MagicMock()
        mock_settings.ncbi_api_key = None
        mock_settings.pubmed_requests_per_second = 3

        with patch('app.services.pubmed_client.get_settings', return_value=mock_settings):
            from app.services.pubmed_client import PubMedClient
            return PubMedClient()

    def test_parse_pubmed_xml_extracts_basic_fields(self, client):
        """Test XML parsing extracts required fields."""
        sample_xml = '''<?xml version="1.0" encoding="UTF-8"?>
        <PubmedArticleSet>
            <PubmedArticle>
                <MedlineCitation>
                    <PMID>12345678</PMID>
                    <Article>
                        <ArticleTitle>Test Article Title</ArticleTitle>
                        <Abstract>
                            <AbstractText>This is the abstract text.</AbstractText>
                        </Abstract>
                        <AuthorList>
                            <Author>
                                <LastName>Smith</LastName>
                                <ForeName>John</ForeName>
                            </Author>
                        </AuthorList>
                        <Journal>
                            <Title>Test Journal</Title>
                        </Journal>
                        <PubDate>
                            <Year>2023</Year>
                            <Month>01</Month>
                        </PubDate>
                    </Article>
                </MedlineCitation>
                <PubmedData>
                    <ArticleIdList>
                        <ArticleId IdType="doi">10.1234/test</ArticleId>
                    </ArticleIdList>
                </PubmedData>
            </PubmedArticle>
        </PubmedArticleSet>
        '''

        articles = client._parse_pubmed_xml(sample_xml)

        assert len(articles) == 1
        article = articles[0]
        assert article["pmid"] == "12345678"
        assert article["title"] == "Test Article Title"
        assert article["abstract"] == "This is the abstract text."
        assert article["year"] == 2023
        assert article["doi"] == "10.1234/test"
        assert "John Smith" in article["authors"]

    def test_parse_pubmed_xml_handles_missing_abstract(self, client):
        """Test XML parsing handles missing abstract."""
        sample_xml = '''<?xml version="1.0" encoding="UTF-8"?>
        <PubmedArticleSet>
            <PubmedArticle>
                <MedlineCitation>
                    <PMID>12345678</PMID>
                    <Article>
                        <ArticleTitle>Test Article Title</ArticleTitle>
                        <Journal>
                            <Title>Test Journal</Title>
                        </Journal>
                    </Article>
                </MedlineCitation>
            </PubmedArticle>
        </PubmedArticleSet>
        '''

        articles = client._parse_pubmed_xml(sample_xml)

        assert len(articles) == 1
        assert articles[0]["abstract"] == ""

    def test_parse_pubmed_xml_handles_structured_abstract(self, client):
        """Test XML parsing handles structured abstracts."""
        sample_xml = '''<?xml version="1.0" encoding="UTF-8"?>
        <PubmedArticleSet>
            <PubmedArticle>
                <MedlineCitation>
                    <PMID>12345678</PMID>
                    <Article>
                        <ArticleTitle>Test Article</ArticleTitle>
                        <Abstract>
                            <AbstractText Label="BACKGROUND">Background text.</AbstractText>
                            <AbstractText Label="METHODS">Methods text.</AbstractText>
                            <AbstractText Label="RESULTS">Results text.</AbstractText>
                            <AbstractText Label="CONCLUSIONS">Conclusions text.</AbstractText>
                        </Abstract>
                        <Journal><Title>Test</Title></Journal>
                    </Article>
                </MedlineCitation>
            </PubmedArticle>
        </PubmedArticleSet>
        '''

        articles = client._parse_pubmed_xml(sample_xml)

        assert len(articles) == 1
        abstract = articles[0]["abstract"]
        assert "BACKGROUND:" in abstract
        assert "METHODS:" in abstract
        assert "RESULTS:" in abstract
        assert "CONCLUSIONS:" in abstract


class TestSearchIntegration:
    """Integration tests for search functionality."""

    @pytest.mark.asyncio
    async def test_search_workflow(self):
        """Test complete search workflow."""
        # This would test the full workflow with mocked APIs
        pass
