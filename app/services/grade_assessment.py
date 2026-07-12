"""
GRADE Framework Assessment Service.
Implements the Grading of Recommendations, Assessment, Development and Evaluations framework.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import get_settings

logger = logging.getLogger(__name__)


class GRADEAssessment:
    """
    Implements GRADE framework for assessing quality of evidence.
    """

    # GRADE domains and their impact on quality rating
    DOMAINS = [
        "risk_of_bias",
        "inconsistency",
        "indirectness",
        "imprecision",
        "publication_bias"
    ]

    RATING_LEVELS = ["high", "moderate", "low", "very_low"]

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    def assess_outcome(
        self,
        outcome_name: str,
        studies: List[Dict[str, Any]],
        meta_analysis_result: Dict[str, Any],
        is_rct: bool = True,
    ) -> Dict[str, Any]:
        """
        Assess GRADE quality for a specific outcome.

        Args:
            outcome_name: Name of the outcome
            studies: List of study data with RoB assessments
            meta_analysis_result: Results from meta-analysis
            is_rct: Whether studies are RCTs (starts at high) or observational (starts at low)

        Returns:
            GRADE assessment results
        """
        # Starting quality
        starting_level = 4 if is_rct else 2  # 4=high, 3=moderate, 2=low, 1=very_low

        # Assess each domain
        domain_assessments = {}

        # 1. Risk of Bias
        rob_assessment = self._assess_risk_of_bias(studies)
        domain_assessments["risk_of_bias"] = rob_assessment

        # 2. Inconsistency
        inconsistency_assessment = self._assess_inconsistency(meta_analysis_result)
        domain_assessments["inconsistency"] = inconsistency_assessment

        # 3. Indirectness
        indirectness_assessment = self._assess_indirectness(studies, outcome_name)
        domain_assessments["indirectness"] = indirectness_assessment

        # 4. Imprecision
        imprecision_assessment = self._assess_imprecision(meta_analysis_result)
        domain_assessments["imprecision"] = imprecision_assessment

        # 5. Publication Bias
        pub_bias_assessment = self._assess_publication_bias(meta_analysis_result, len(studies))
        domain_assessments["publication_bias"] = pub_bias_assessment

        # Calculate downgrades
        total_downgrades = sum(
            d["downgrade"] for d in domain_assessments.values()
        )

        # Final quality level
        final_level = max(1, starting_level - total_downgrades)
        final_quality = self.RATING_LEVELS[4 - final_level]

        return {
            "outcome": outcome_name,
            "starting_quality": "high" if is_rct else "low",
            "domains": domain_assessments,
            "total_downgrades": total_downgrades,
            "final_quality": final_quality,
            "final_level": final_level,
            "summary": self._generate_summary(outcome_name, domain_assessments, final_quality)
        }

    def _assess_risk_of_bias(self, studies: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assess risk of bias across studies."""
        if not studies:
            return {"rating": "not_serious", "downgrade": 0, "explanation": "No studies to assess"}

        # Count studies with high RoB
        high_rob_count = 0
        some_concerns_count = 0

        for study in studies:
            rob = study.get("risk_of_bias", {})
            overall = rob.get("overall", "unclear")

            if overall == "high":
                high_rob_count += 1
            elif overall in ["some_concerns", "unclear"]:
                some_concerns_count += 1

        total = len(studies)
        high_rob_pct = high_rob_count / total if total > 0 else 0
        concerns_pct = (high_rob_count + some_concerns_count) / total if total > 0 else 0

        if high_rob_pct > 0.5:
            return {
                "rating": "very_serious",
                "downgrade": 2,
                "explanation": f"More than 50% of studies ({high_rob_count}/{total}) have high risk of bias"
            }
        elif high_rob_pct > 0.25 or concerns_pct > 0.5:
            return {
                "rating": "serious",
                "downgrade": 1,
                "explanation": f"{high_rob_count} studies with high RoB, {some_concerns_count} with some concerns"
            }
        else:
            return {
                "rating": "not_serious",
                "downgrade": 0,
                "explanation": "Most studies have low risk of bias"
            }

    def _assess_inconsistency(self, meta_result: Dict[str, Any]) -> Dict[str, Any]:
        """Assess inconsistency/heterogeneity."""
        het = meta_result.get("heterogeneity", {})
        i_squared = het.get("i_squared", 0)
        q_p_value = het.get("q_p_value", 1)

        if i_squared > 75 or q_p_value < 0.01:
            return {
                "rating": "very_serious",
                "downgrade": 2,
                "explanation": f"High heterogeneity: I² = {i_squared:.1f}%, Q p-value = {q_p_value:.4f}"
            }
        elif i_squared > 50 or q_p_value < 0.10:
            return {
                "rating": "serious",
                "downgrade": 1,
                "explanation": f"Moderate heterogeneity: I² = {i_squared:.1f}%"
            }
        else:
            return {
                "rating": "not_serious",
                "downgrade": 0,
                "explanation": f"Low heterogeneity: I² = {i_squared:.1f}%"
            }

    def _assess_indirectness(
        self,
        studies: List[Dict[str, Any]],
        outcome_name: str
    ) -> Dict[str, Any]:
        """Assess indirectness (applicability)."""
        # This would ideally be informed by PICO comparison
        # Simplified version checks for surrogate outcomes

        surrogate_keywords = ["biomarker", "surrogate", "proxy", "marker", "level"]
        is_surrogate = any(kw in outcome_name.lower() for kw in surrogate_keywords)

        if is_surrogate:
            return {
                "rating": "serious",
                "downgrade": 1,
                "explanation": f"'{outcome_name}' appears to be a surrogate outcome"
            }

        return {
            "rating": "not_serious",
            "downgrade": 0,
            "explanation": "Direct outcome measure relevant to clinical question"
        }

    def _assess_imprecision(self, meta_result: Dict[str, Any]) -> Dict[str, Any]:
        """Assess imprecision based on CI width and sample size."""
        ci_lower = meta_result.get("ci_lower", 0)
        ci_upper = meta_result.get("ci_upper", 0)
        effect = meta_result.get("effect", 0)

        # For ratio measures, assess relative to clinical thresholds
        # Assume null effect is 0 for MD/SMD, 1 for ratios
        null_effect = meta_result.get("null_effect", 0)

        ci_crosses_null = (ci_lower <= null_effect <= ci_upper)
        ci_width = ci_upper - ci_lower

        # Check if CI includes clinically important effects on both sides
        # This is simplified - ideally uses minimal important difference

        if ci_crosses_null and ci_width > 1.0:  # Very wide CI
            return {
                "rating": "very_serious",
                "downgrade": 2,
                "explanation": f"Wide CI crossing null: [{ci_lower:.2f}, {ci_upper:.2f}]"
            }
        elif ci_crosses_null:
            return {
                "rating": "serious",
                "downgrade": 1,
                "explanation": f"CI crosses null effect: [{ci_lower:.2f}, {ci_upper:.2f}]"
            }
        else:
            return {
                "rating": "not_serious",
                "downgrade": 0,
                "explanation": f"Precise estimate: [{ci_lower:.2f}, {ci_upper:.2f}]"
            }

    def _assess_publication_bias(
        self,
        meta_result: Dict[str, Any],
        n_studies: int
    ) -> Dict[str, Any]:
        """Assess publication bias."""
        # Check Egger's test if available
        egger = meta_result.get("egger_test", {})
        egger_p = egger.get("p_value", 1.0)

        # Not assessable with < 10 studies
        if n_studies < 10:
            return {
                "rating": "not_assessable",
                "downgrade": 0,
                "explanation": f"Cannot assess with only {n_studies} studies (need ≥10)"
            }

        if egger_p < 0.05:
            return {
                "rating": "serious",
                "downgrade": 1,
                "explanation": f"Egger's test significant (p = {egger_p:.4f}) suggesting asymmetry"
            }
        elif egger_p < 0.10:
            return {
                "rating": "possible",
                "downgrade": 0,
                "explanation": f"Possible funnel plot asymmetry (Egger p = {egger_p:.4f})"
            }
        else:
            return {
                "rating": "not_serious",
                "downgrade": 0,
                "explanation": "No evidence of publication bias detected"
            }

    def _generate_summary(
        self,
        outcome_name: str,
        domains: Dict[str, Any],
        final_quality: str
    ) -> str:
        """Generate plain-language summary of GRADE assessment."""
        quality_descriptions = {
            "high": "We are very confident that the true effect lies close to the estimate",
            "moderate": "We are moderately confident in the effect estimate; the true effect is likely close to the estimate but may be substantially different",
            "low": "Our confidence in the effect estimate is limited; the true effect may be substantially different",
            "very_low": "We have very little confidence in the effect estimate; the true effect is likely substantially different"
        }

        issues = []
        for domain, assessment in domains.items():
            if assessment["downgrade"] > 0:
                issues.append(f"{domain.replace('_', ' ')}: {assessment['explanation']}")

        summary = f"GRADE Quality: {final_quality.upper()}\n\n"
        summary += f"{quality_descriptions[final_quality]}.\n\n"

        if issues:
            summary += "Concerns:\n"
            for issue in issues:
                summary += f"• {issue}\n"

        return summary

    async def generate_grade_table(
        self,
        outcomes: List[Dict[str, Any]],
        assessments: List[Dict[str, Any]]
    ) -> str:
        """Generate GRADE Summary of Findings table."""
        prompt = f"""Generate a GRADE Summary of Findings table based on this data:

OUTCOMES AND ASSESSMENTS:
{json.dumps(assessments, indent=2)}

Create a formatted markdown table with columns:
- Outcome
- № of studies (participants)
- Quality of evidence (GRADE)
- Relative effect (95% CI)
- Absolute effect per 1000
- Comments

Include footnotes explaining downgrades.
Follow standard GRADE table formatting conventions."""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}]
            )

            return get_response_text(response)

        except Exception as e:
            logger.error(f"Error generating GRADE table: {e}")
            raise

    def generate_evidence_profile(
        self,
        outcome_assessments: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate complete GRADE evidence profile."""
        profile = {
            "outcomes": [],
            "overall_summary": "",
            "recommendations": []
        }

        quality_counts = {"high": 0, "moderate": 0, "low": 0, "very_low": 0}

        for assessment in outcome_assessments:
            quality_counts[assessment["final_quality"]] += 1

            profile["outcomes"].append({
                "name": assessment["outcome"],
                "quality": assessment["final_quality"],
                "downgrades": [
                    {"domain": d, "rating": v["rating"], "reason": v["explanation"]}
                    for d, v in assessment["domains"].items()
                    if v["downgrade"] > 0
                ],
                "summary": assessment["summary"]
            })

        # Overall summary
        if quality_counts["high"] + quality_counts["moderate"] > len(outcome_assessments) / 2:
            profile["overall_summary"] = "Overall quality of evidence is moderate to high"
        elif quality_counts["very_low"] > len(outcome_assessments) / 2:
            profile["overall_summary"] = "Overall quality of evidence is very low"
        else:
            profile["overall_summary"] = "Overall quality of evidence is low to moderate"

        return profile
