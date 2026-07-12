"""
Search strategy generation using Claude AI.
Parses research questions into PICO components and generates search queries.
"""

import json
import logging
from typing import Any, Dict

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import SEARCH_STRATEGY_PROMPT, get_settings

logger = logging.getLogger(__name__)


class SearchStrategyGenerator:
    """Generate systematic review search strategies using Claude AI."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    async def generate_strategy(self, research_question: str) -> Dict[str, Any]:
        """
        Generate a complete search strategy from a research question.

        Args:
            research_question: The systematic review research question

        Returns:
            Dict containing:
                - pico: PICO framework extraction
                - mesh_terms: MeSH terms for each PICO element
                - keywords: Free-text keywords for each PICO element
                - pubmed_query: Boolean search query for PubMed
                - cochrane_query: Search query for Cochrane
        """
        logger.info(f"Generating search strategy for: {research_question[:100]}...")

        prompt = SEARCH_STRATEGY_PROMPT.format(research_question=research_question)

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            # Extract text content
            content = get_response_text(response)

            # Parse JSON from response
            # Handle potential markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            strategy = json.loads(content.strip())

            # Validate required fields
            required_fields = ["pico", "mesh_terms", "keywords", "pubmed_query", "cochrane_query"]
            for field in required_fields:
                if field not in strategy:
                    raise ValueError(f"Missing required field: {field}")

            logger.info("Search strategy generated successfully")
            return strategy

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Claude response as JSON: {e}")
            raise ValueError(f"Invalid JSON response from Claude: {e}")
        except Exception as e:
            logger.error(f"Error generating search strategy: {e}")
            raise

    async def refine_query(
        self,
        original_query: str,
        feedback: str,
        database: str = "pubmed",
    ) -> str:
        """
        Refine a search query based on user feedback.

        Args:
            original_query: The original search query
            feedback: User feedback on how to modify the query
            database: Target database (pubmed or cochrane)

        Returns:
            Refined search query
        """
        prompt = f"""
Refine this {database.upper()} search query based on the user's feedback.

ORIGINAL QUERY:
{original_query}

USER FEEDBACK:
{feedback}

Provide ONLY the refined query, no explanations. Ensure proper Boolean syntax.
"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            refined_query = get_response_text(response).strip()

            # Clean up any markdown formatting
            if refined_query.startswith("```"):
                refined_query = refined_query.split("```")[1]
                if refined_query.startswith("\n"):
                    refined_query = refined_query[1:]

            logger.info("Query refined successfully")
            return refined_query

        except Exception as e:
            logger.error(f"Error refining query: {e}")
            raise

    async def generate_inclusion_exclusion_criteria(
        self, research_question: str, pico: Dict[str, Any]
    ) -> Dict[str, list]:
        """
        Generate suggested inclusion/exclusion criteria.

        Args:
            research_question: The research question
            pico: PICO framework extraction

        Returns:
            Dict with 'inclusion' and 'exclusion' lists
        """
        prompt = f"""
Generate inclusion and exclusion criteria for a systematic review.

RESEARCH QUESTION: {research_question}

PICO FRAMEWORK:
- Population: {pico.get('population', 'Not specified')}
- Intervention: {pico.get('intervention', 'Not specified')}
- Comparison: {pico.get('comparison', 'Not specified')}
- Outcomes: {pico.get('outcomes', 'Not specified')}

Provide comprehensive but specific criteria. Return as JSON:
{{
  "inclusion": [
    "criterion 1",
    "criterion 2"
  ],
  "exclusion": [
    "criterion 1",
    "criterion 2"
  ]
}}
"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            content = get_response_text(response)

            # Parse JSON
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            criteria = json.loads(content.strip())

            return {
                "inclusion": criteria.get("inclusion", []),
                "exclusion": criteria.get("exclusion", []),
            }

        except Exception as e:
            logger.error(f"Error generating criteria: {e}")
            # Return default criteria
            return {
                "inclusion": [
                    "Studies addressing the research question",
                    "Published in peer-reviewed journals",
                    "Full text available",
                ],
                "exclusion": [
                    "Conference abstracts only",
                    "Non-English language",
                    "Animal studies",
                    "Case reports with n < 5",
                ],
            }
