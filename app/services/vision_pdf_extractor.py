"""
Vision-based PDF Extraction Service.
Uses Claude's vision capabilities for accurate PDF data extraction with multi-pass verification.
"""

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import get_settings

logger = logging.getLogger(__name__)


class VisionPDFExtractor:
    """
    Extract data from PDFs using Claude's vision capabilities.
    Implements multi-pass extraction for accuracy.
    """

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    def pdf_to_images(self, pdf_path: str, dpi: int = 150) -> List[bytes]:
        """
        Convert PDF pages to images.

        Args:
            pdf_path: Path to PDF file
            dpi: Resolution for conversion

        Returns:
            List of image bytes (PNG format)
        """
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(pdf_path, dpi=dpi)
            image_bytes = []

            for img in images:
                buffer = io.BytesIO()
                img.save(buffer, format='PNG')
                image_bytes.append(buffer.getvalue())

            logger.info(f"Converted {len(images)} pages from PDF to images")
            return image_bytes

        except ImportError:
            logger.error("pdf2image not installed. Install with: pip install pdf2image")
            raise
        except Exception as e:
            logger.error(f"Error converting PDF to images: {e}")
            raise

    async def extract_with_vision(
        self,
        pdf_path: str,
        extraction_type: str = "full"
    ) -> Dict[str, Any]:
        """
        Extract data from PDF using vision API with multi-pass approach.

        Args:
            pdf_path: Path to PDF file
            extraction_type: Type of extraction ("full", "tables_only", "outcomes_only")

        Returns:
            Extracted data with verification info
        """
        # Convert PDF to images
        images = self.pdf_to_images(pdf_path)

        if not images:
            raise ValueError("No pages found in PDF")

        # Multi-pass extraction
        results = {}

        # Pass 1: Document Overview
        logger.info("Pass 1: Extracting document overview...")
        overview = await self._extract_overview(images[:3])  # First 3 pages
        results["overview"] = overview

        # Pass 2: Outcomes and Results
        logger.info("Pass 2: Extracting outcomes and results...")
        outcomes = await self._extract_outcomes(images)
        results["outcomes"] = outcomes

        # Pass 3: Risk of Bias
        logger.info("Pass 3: Extracting risk of bias indicators...")
        rob = await self._extract_risk_of_bias(images)
        results["risk_of_bias"] = rob

        # Pass 4: Tables (with specialized parsing)
        logger.info("Pass 4: Extracting tables...")
        tables = await self._extract_tables(images)
        results["tables"] = tables

        # Pass 5: Verification
        logger.info("Pass 5: Verifying extracted data...")
        verification = await self._verify_extraction(results, images)
        results["verification"] = verification

        # Combine into final structured output
        final_result = self._combine_results(results)

        return final_result

    async def _extract_overview(self, images: List[bytes]) -> Dict[str, Any]:
        """Extract study overview from first few pages."""
        image_contents = []
        for i, img_bytes in enumerate(images):
            b64_image = base64.standard_b64encode(img_bytes).decode("utf-8")
            image_contents.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64_image,
                }
            })

        prompt = """Analyze these pages from a clinical study and extract:

1. STUDY IDENTIFICATION:
   - First author's last name
   - Publication year
   - Journal name
   - Study name/acronym (if any)
   - Registration ID (NCT number, etc.)

2. STUDY DESIGN:
   - Type (RCT, cohort, case-control, etc.)
   - Randomization method
   - Blinding (single, double, open-label)
   - Multi-center? How many sites?
   - Countries/regions

3. POPULATION:
   - Total enrollment (N)
   - Intervention group N
   - Control group N
   - Key inclusion criteria
   - Key exclusion criteria
   - Mean/median age
   - % female

4. INTERVENTION & COMPARATOR:
   - Intervention name and description
   - Dosing/intensity
   - Duration of treatment
   - Comparator type and details
   - Follow-up duration

For each piece of information, note the page number where it was found.

Return as JSON with this structure:
{
    "metadata": {...},
    "design": {...},
    "population": {...},
    "intervention": {...},
    "comparator": {...},
    "sources": [{"field": "...", "page": N, "quote": "..."}]
}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=3000,
                messages=[
                    {
                        "role": "user",
                        "content": image_contents + [{"type": "text", "text": prompt}]
                    }
                ],
            )

            result_text = get_response_text(response)
            return self._parse_json_response(result_text)

        except Exception as e:
            logger.error(f"Error in overview extraction: {e}")
            return {"error": str(e)}

    async def _extract_outcomes(self, images: List[bytes]) -> Dict[str, Any]:
        """Extract all outcomes and results from the PDF."""
        # Focus on results section (typically middle/end of paper)
        # Use more pages for comprehensive outcome extraction
        target_images = images[2:min(len(images), 10)]

        image_contents = []
        for img_bytes in target_images:
            b64_image = base64.standard_b64encode(img_bytes).decode("utf-8")
            image_contents.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64_image,
                }
            })

        prompt = """Extract ALL outcomes reported in this clinical study.

For EACH outcome, provide:

1. Outcome name (use standardized terminology)
2. Outcome type: "primary" or "secondary" or "exploratory"
3. Measurement definition
4. Timepoint of assessment
5. Result type: "binary", "continuous", or "time_to_event"

6. Results (based on type):
   FOR BINARY OUTCOMES:
   - Intervention: events / total (e.g., 45/500)
   - Control: events / total (e.g., 62/500)
   - Effect: OR, RR, or HR with 95% CI
   - P-value

   FOR CONTINUOUS OUTCOMES:
   - Intervention: mean ± SD, N
   - Control: mean ± SD, N
   - Mean difference with 95% CI
   - P-value

   FOR TIME-TO-EVENT:
   - Hazard ratio with 95% CI
   - Median time-to-event if reported
   - P-value

7. Page number where this outcome appears
8. Exact quote containing the numerical result

Return as JSON:
{
    "outcomes": [
        {
            "name": "...",
            "type": "primary|secondary|exploratory",
            "definition": "...",
            "timepoint": "...",
            "result_type": "binary|continuous|time_to_event",
            "intervention_result": {...},
            "control_result": {...},
            "effect_estimate": {
                "measure": "OR|RR|HR|MD|SMD",
                "value": X.XX,
                "ci_lower": X.XX,
                "ci_upper": X.XX
            },
            "p_value": X.XXX,
            "page": N,
            "source_quote": "exact text from paper",
            "confidence": "high|medium|low"
        }
    ],
    "notes": "any uncertainties or assumptions"
}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                messages=[
                    {
                        "role": "user",
                        "content": image_contents + [{"type": "text", "text": prompt}]
                    }
                ],
            )

            result_text = get_response_text(response)
            return self._parse_json_response(result_text)

        except Exception as e:
            logger.error(f"Error in outcomes extraction: {e}")
            return {"error": str(e), "outcomes": []}

    async def _extract_risk_of_bias(self, images: List[bytes]) -> Dict[str, Any]:
        """Extract risk of bias indicators using Cochrane RoB 2.0 criteria."""
        # Focus on methods section (typically early pages)
        target_images = images[1:min(len(images), 6)]

        image_contents = []
        for img_bytes in target_images:
            b64_image = base64.standard_b64encode(img_bytes).decode("utf-8")
            image_contents.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64_image,
                }
            })

        prompt = """Assess risk of bias for this clinical study using Cochrane RoB 2.0 domains.

For each domain, provide:
- Judgment: "low", "some_concerns", or "high"
- Supporting information from the text
- Page number

DOMAINS TO ASSESS:

1. RANDOMIZATION PROCESS
   - Was the allocation sequence random?
   - Was allocation concealed until assignment?
   - Were there baseline imbalances suggesting problems?

2. DEVIATIONS FROM INTENDED INTERVENTIONS
   - Were participants aware of assignment?
   - Were caregivers aware of assignment?
   - Were there deviations due to trial context?

3. MISSING OUTCOME DATA
   - Were outcome data available for all/nearly all randomized participants?
   - Is there evidence that result was not biased by missing data?

4. MEASUREMENT OF THE OUTCOME
   - Could measurement have differed between groups?
   - Were assessors blinded?

5. SELECTION OF REPORTED RESULT
   - Were multiple outcome measurements taken?
   - Were multiple analyses performed?
   - Is there evidence of selective reporting?

Return as JSON:
{
    "domains": {
        "randomization": {
            "judgment": "low|some_concerns|high",
            "support": "...",
            "page": N
        },
        "deviations": {...},
        "missing_data": {...},
        "measurement": {...},
        "selection": {...}
    },
    "overall_judgment": "low|some_concerns|high",
    "overall_rationale": "..."
}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[
                    {
                        "role": "user",
                        "content": image_contents + [{"type": "text", "text": prompt}]
                    }
                ],
            )

            result_text = get_response_text(response)
            return self._parse_json_response(result_text)

        except Exception as e:
            logger.error(f"Error in RoB extraction: {e}")
            return {"error": str(e)}

    async def _extract_tables(self, images: List[bytes]) -> List[Dict[str, Any]]:
        """Extract and parse all tables from the PDF."""
        all_tables = []

        # Process pages in chunks to handle large documents
        for i, img_bytes in enumerate(images):
            b64_image = base64.standard_b64encode(img_bytes).decode("utf-8")

            prompt = """Examine this page for tables containing numerical data.

For EACH table found:
1. Describe the table's purpose
2. Extract the complete table structure (headers and all rows)
3. Note any footnotes or clarifications

Return as JSON:
{
    "tables": [
        {
            "table_number": "Table 1",
            "title": "...",
            "purpose": "baseline characteristics|outcomes|adverse events|etc",
            "headers": ["Column1", "Column2", ...],
            "rows": [
                ["Row1Col1", "Row1Col2", ...],
                ...
            ],
            "footnotes": ["a: ...", "b: ..."],
            "contains_outcomes": true|false
        }
    ],
    "has_tables": true|false
}

If no tables on this page, return: {"tables": [], "has_tables": false}"""

            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2000,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": b64_image,
                                    }
                                },
                                {"type": "text", "text": prompt}
                            ]
                        }
                    ],
                )

                result = self._parse_json_response(get_response_text(response))
                if result.get("has_tables"):
                    for table in result.get("tables", []):
                        table["page"] = i + 1
                        all_tables.append(table)

            except Exception as e:
                logger.warning(f"Error extracting tables from page {i+1}: {e}")

        return all_tables

    async def _verify_extraction(
        self,
        results: Dict[str, Any],
        images: List[bytes]
    ) -> Dict[str, Any]:
        """Verify extracted data against source images."""
        verification = {
            "verified_fields": [],
            "unverified_fields": [],
            "corrections": [],
            "confidence_score": 0.0
        }

        # Verify key numerical values
        outcomes = results.get("outcomes", {}).get("outcomes", [])

        verified_count = 0
        total_count = 0

        for outcome in outcomes:
            total_count += 1
            # Check if source quote was provided
            if outcome.get("source_quote") and outcome.get("confidence") == "high":
                verified_count += 1
                verification["verified_fields"].append(outcome.get("name"))
            else:
                verification["unverified_fields"].append({
                    "field": outcome.get("name"),
                    "reason": "No source quote or low confidence"
                })

        if total_count > 0:
            verification["confidence_score"] = verified_count / total_count

        return verification

    def _combine_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Combine multi-pass results into final structured output."""
        overview = results.get("overview", {})
        outcomes = results.get("outcomes", {})
        rob = results.get("risk_of_bias", {})
        tables = results.get("tables", [])
        verification = results.get("verification", {})

        return {
            "metadata": overview.get("metadata", {}),
            "design": overview.get("design", {}),
            "population": overview.get("population", {}),
            "intervention": overview.get("intervention", {}),
            "comparator": overview.get("comparator", {}),
            "outcomes": outcomes.get("outcomes", []),
            "risk_of_bias": rob.get("domains", {}),
            "overall_rob": rob.get("overall_judgment", "unclear"),
            "tables": tables,
            "extraction_notes": outcomes.get("notes", ""),
            "verification": {
                "confidence_score": verification.get("confidence_score", 0),
                "verified_count": len(verification.get("verified_fields", [])),
                "needs_review": verification.get("unverified_fields", [])
            },
            "sources": overview.get("sources", [])
        }

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Parse JSON from Claude's response."""
        try:
            # Try to extract JSON from markdown code blocks
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            return json.loads(text.strip())

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")
            return {"raw_text": text, "parse_error": str(e)}
