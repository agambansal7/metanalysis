"""
Research Question Validation Service.
Validates research questions using Claude AI and checks for similar existing projects.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import get_settings

logger = logging.getLogger(__name__)


class QuestionValidatorService:
    """Service for validating and improving research questions."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    async def validate_question(self, research_question: str) -> Dict[str, Any]:
        """
        Validate a research question for systematic review suitability.

        Args:
            research_question: The research question to validate

        Returns:
            Dict with validation results, scores, and suggestions
        """
        prompt = f"""Evaluate this systematic review research question:

"{research_question}"

Analyze and provide a detailed assessment:

1. PICO ASSESSMENT (score 1-10 for each):
   - Population clarity: Is the target population clearly defined?
   - Intervention specificity: Is the intervention/exposure clearly specified?
   - Comparator clarity: Is the comparison group defined or implied?
   - Outcome measurability: Are outcomes specific and measurable?

2. QUESTION QUALITY (score 1-10 for each):
   - Answerability: Can this be answered through existing literature?
   - Scope appropriateness: Is scope neither too broad nor too narrow?
   - Clinical relevance: Does this address an important clinical question?
   - Novelty: Does this add to existing systematic reviews?

3. POTENTIAL ISSUES:
   - List any ambiguities or problems
   - Identify missing elements

4. SUGGESTED IMPROVEMENTS:
   - Provide 2-3 specific rewording suggestions that improve clarity
   - Each suggestion should be a complete, improved research question

5. RECOMMENDED SEARCH APPROACH:
   - Suggest whether this is better suited for: meta-analysis, qualitative synthesis, scoping review, or umbrella review

Return ONLY valid JSON:
{{
    "pico_scores": {{
        "population": <1-10>,
        "intervention": <1-10>,
        "comparator": <1-10>,
        "outcome": <1-10>
    }},
    "quality_scores": {{
        "answerability": <1-10>,
        "scope": <1-10>,
        "clinical_relevance": <1-10>,
        "novelty": <1-10>
    }},
    "overall_score": <1-10>,
    "is_valid": <true if overall >= 6>,
    "issues": ["issue1", "issue2"],
    "suggestions": [
        {{
            "improved_question": "Complete reworded question...",
            "improvement_reason": "Why this is better..."
        }}
    ],
    "recommended_review_type": "meta-analysis|qualitative|scoping|umbrella",
    "pico_extracted": {{
        "population": "extracted population",
        "intervention": "extracted intervention",
        "comparator": "extracted comparator",
        "outcomes": ["outcome1", "outcome2"]
    }},
    "feedback_message": "A helpful message for the user summarizing the assessment"
}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )

            result_text = get_response_text(response)

            # Extract JSON from response
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]

            result = json.loads(result_text.strip())

            logger.info(f"Question validation completed. Score: {result.get('overall_score', 'N/A')}")
            return result

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse validation response: {e}")
            return {
                "overall_score": 5,
                "is_valid": True,
                "issues": ["Could not fully analyze question"],
                "suggestions": [],
                "feedback_message": "Question accepted but could not be fully analyzed."
            }
        except Exception as e:
            logger.error(f"Error validating question: {e}")
            raise

    async def check_similarity_with_existing(
        self,
        research_question: str,
        existing_questions: List[str],
        threshold: float = 0.85
    ) -> Dict[str, Any]:
        """
        Check if the research question is similar to existing projects.

        Args:
            research_question: New question to check
            existing_questions: List of existing project questions
            threshold: Similarity threshold (0-1)

        Returns:
            Dict with similarity results
        """
        if not existing_questions:
            return {
                "has_similar": False,
                "similar_projects": [],
                "message": "No existing projects to compare against."
            }

        # Use embeddings for similarity check
        try:
            from app.services.embedding_service import EmbeddingService
            embedding_service = EmbeddingService()

            # Get embedding for new question
            new_embedding = embedding_service.get_embedding(research_question)

            similar_projects = []
            for i, existing_q in enumerate(existing_questions):
                existing_embedding = embedding_service.get_embedding(existing_q)
                similarity = embedding_service.cosine_similarity(new_embedding, existing_embedding)

                if similarity >= threshold:
                    similar_projects.append({
                        "question": existing_q,
                        "similarity": round(similarity, 3),
                        "index": i
                    })

            # Sort by similarity descending
            similar_projects.sort(key=lambda x: x["similarity"], reverse=True)

            return {
                "has_similar": len(similar_projects) > 0,
                "similar_projects": similar_projects[:5],  # Top 5
                "message": f"Found {len(similar_projects)} similar existing project(s)." if similar_projects else "No similar projects found."
            }

        except Exception as e:
            logger.error(f"Error checking similarity: {e}")
            return {
                "has_similar": False,
                "similar_projects": [],
                "message": f"Could not check similarity: {str(e)}"
            }

    async def suggest_improvements(
        self,
        research_question: str,
        specific_issue: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get specific improvement suggestions for a research question.

        Args:
            research_question: The question to improve
            specific_issue: Optional specific issue to address

        Returns:
            Dict with improvement suggestions
        """
        issue_context = f"\nSpecific issue to address: {specific_issue}" if specific_issue else ""

        prompt = f"""Improve this systematic review research question:

"{research_question}"
{issue_context}

Provide 3 progressively improved versions:

1. MINIMAL IMPROVEMENT: Fix only clarity issues while keeping original intent
2. MODERATE IMPROVEMENT: Enhance PICO specificity and scope
3. OPTIMAL VERSION: Publication-ready question following Cochrane guidelines

For each version, explain what was changed and why.

Return ONLY valid JSON:
{{
    "original": "{research_question}",
    "improvements": [
        {{
            "level": "minimal",
            "question": "improved question...",
            "changes": ["change1", "change2"],
            "rationale": "why these changes help"
        }},
        {{
            "level": "moderate",
            "question": "improved question...",
            "changes": ["change1", "change2"],
            "rationale": "why these changes help"
        }},
        {{
            "level": "optimal",
            "question": "improved question...",
            "changes": ["change1", "change2"],
            "rationale": "why these changes help"
        }}
    ],
    "key_recommendations": ["recommendation1", "recommendation2"]
}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )

            result_text = get_response_text(response)

            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]

            return json.loads(result_text.strip())

        except Exception as e:
            logger.error(f"Error generating improvements: {e}")
            raise
