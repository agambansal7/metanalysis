"""
Full-text data extraction using Claude AI.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from anthropic import Anthropic

from app.config import EXTRACTION_PROMPT, get_settings
from app.services.pdf_processor import PDFProcessor

logger = logging.getLogger(__name__)


class DataExtractor:
    """Service for extracting structured data from study PDFs using Claude."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model
        self.pdf_processor = PDFProcessor()

    async def extract_from_text(self, study_text: str) -> Dict[str, Any]:
        """
        Extract structured data from study text.

        Args:
            study_text: Full text of the study

        Returns:
            Extracted data dictionary
        """
        # Truncate if too long (Claude context limit)
        max_chars = 100000
        if len(study_text) > max_chars:
            logger.warning(f"Truncating study text from {len(study_text)} to {max_chars} chars")
            study_text = study_text[:max_chars]

        prompt = EXTRACTION_PROMPT.format(study_text=study_text)

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=8192,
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

            data = json.loads(content.strip())

            # Validate and clean the response
            data = self._validate_extraction(data)

            logger.info("Successfully extracted study data")
            return data

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse extraction response: {e}")
            return self._empty_extraction(f"JSON parse error: {e}")
        except Exception as e:
            logger.error(f"Error extracting data: {e}")
            return self._empty_extraction(str(e))

    async def extract_from_pdf(
        self,
        pdf_path: str,
        use_ocr: bool = False,
    ) -> Dict[str, Any]:
        """
        Extract structured data from a PDF file.

        Args:
            pdf_path: Path to the PDF file
            use_ocr: Whether to use OCR for image-based pages

        Returns:
            Extracted data dictionary
        """
        # Extract text from PDF
        pdf_data = await self.pdf_processor.process_pdf(pdf_path, use_ocr)
        study_text = pdf_data['full_text']

        # Extract structured data
        extracted = await self.extract_from_text(study_text)

        # Add PDF metadata
        extracted['pdf_info'] = {
            'character_count': pdf_data['character_count'],
            'has_abstract': pdf_data['has_abstract'],
            'has_methods': pdf_data['has_methods'],
            'has_results': pdf_data['has_results'],
            'tables_found': len(pdf_data['tables']),
        }

        return extracted

    def _validate_extraction(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and clean extracted data.

        Args:
            data: Raw extracted data

        Returns:
            Validated data
        """
        # Ensure required top-level keys exist
        required_keys = ['metadata', 'population', 'intervention', 'comparator', 'outcomes', 'risk_of_bias']
        for key in required_keys:
            if key not in data:
                data[key] = {}

        # Validate metadata
        metadata = data.get('metadata', {})
        if 'year' in metadata and metadata['year']:
            try:
                metadata['year'] = int(metadata['year'])
            except (ValueError, TypeError):
                metadata['year'] = None

        # Validate population numbers
        population = data.get('population', {})
        for key in ['total_n', 'intervention_n', 'control_n']:
            if key in population and population[key]:
                try:
                    population[key] = int(population[key])
                except (ValueError, TypeError):
                    population[key] = None

        for key in ['mean_age', 'percent_female']:
            if key in population and population[key]:
                try:
                    population[key] = float(population[key])
                except (ValueError, TypeError):
                    population[key] = None

        # Validate outcomes
        outcomes = data.get('outcomes', [])
        validated_outcomes = []
        for outcome in outcomes:
            if isinstance(outcome, dict) and outcome.get('name'):
                # Convert numeric fields
                for field in ['p_value']:
                    if field in outcome and outcome[field]:
                        try:
                            outcome[field] = float(outcome[field])
                        except (ValueError, TypeError):
                            outcome[field] = None
                validated_outcomes.append(outcome)
        data['outcomes'] = validated_outcomes

        # Validate risk of bias
        rob = data.get('risk_of_bias', {})
        valid_rob_values = ['low', 'some_concerns', 'high', 'unclear']
        for key in ['randomization', 'deviations', 'missing_data', 'measurement', 'selection', 'overall']:
            if key in rob and rob[key]:
                rob[key] = rob[key].lower().replace(' ', '_')
                if rob[key] not in valid_rob_values:
                    rob[key] = 'unclear'

        return data

    def _empty_extraction(self, error_msg: str) -> Dict[str, Any]:
        """Return empty extraction structure with error message."""
        return {
            'metadata': {
                'first_author': None,
                'year': None,
                'journal': None,
                'pmid': None,
                'study_design': None,
                'country': None,
                'setting': None,
                'registration_id': None,
            },
            'population': {
                'total_n': None,
                'intervention_n': None,
                'control_n': None,
                'inclusion_criteria': [],
                'exclusion_criteria': [],
                'mean_age': None,
                'percent_female': None,
                'baseline_characteristics': {},
            },
            'intervention': {
                'name': None,
                'dose': None,
                'duration': None,
                'delivery': None,
            },
            'comparator': {
                'type': None,
                'details': None,
            },
            'follow_up_duration': None,
            'outcomes': [],
            'risk_of_bias': {
                'randomization': 'unclear',
                'deviations': 'unclear',
                'missing_data': 'unclear',
                'measurement': 'unclear',
                'selection': 'unclear',
                'overall': 'unclear',
                'notes': None,
            },
            'extraction_notes': f"Extraction failed: {error_msg}",
        }

    async def extract_specific_outcome(
        self,
        study_text: str,
        outcome_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Extract a specific outcome from study text.

        Args:
            study_text: Full text of the study
            outcome_name: Name of the outcome to extract

        Returns:
            Outcome data dictionary or None
        """
        prompt = f"""
Extract data for the outcome "{outcome_name}" from this study.

STUDY TEXT:
{study_text[:50000]}

Find and extract:
1. Exact outcome name and definition
2. Measurement timepoint
3. Results:
   - For continuous: mean ± SD for intervention and control groups
   - For binary: events/total for each group
   - For time-to-event: hazard ratio with 95% CI
4. Effect estimate with 95% CI
5. P-value if reported

Return ONLY valid JSON:
{{
  "name": "outcome name",
  "definition": "how it was measured",
  "timepoint": "when measured",
  "result_type": "continuous" | "binary" | "time_to_event",
  "intervention_result": {{}},
  "control_result": {{}},
  "effect_estimate": {{}},
  "p_value": number or null,
  "found": true | false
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

            content = response.content[0].text

            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            result = json.loads(content.strip())

            if result.get('found', False):
                return result
            else:
                return None

        except Exception as e:
            logger.error(f"Error extracting outcome: {e}")
            return None

    def map_extraction_to_study(self, extraction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Map extraction data to Study model fields.

        Args:
            extraction: Extracted data from Claude

        Returns:
            Dict matching Study model fields
        """
        metadata = extraction.get('metadata', {})
        population = extraction.get('population', {})
        intervention = extraction.get('intervention', {})
        comparator = extraction.get('comparator', {})
        rob = extraction.get('risk_of_bias', {})

        return {
            'first_author': metadata.get('first_author'),
            'year': metadata.get('year'),
            'journal': metadata.get('journal'),
            'study_design': metadata.get('study_design'),
            'country': metadata.get('country'),
            'setting': metadata.get('setting'),
            'registration_id': metadata.get('registration_id'),

            'total_n': population.get('total_n'),
            'intervention_n': population.get('intervention_n'),
            'control_n': population.get('control_n'),
            'inclusion_criteria': population.get('inclusion_criteria'),
            'exclusion_criteria': population.get('exclusion_criteria'),
            'mean_age': population.get('mean_age'),
            'percent_female': population.get('percent_female'),
            'baseline_characteristics': population.get('baseline_characteristics'),

            'intervention_name': intervention.get('name'),
            'intervention_dose': intervention.get('dose'),
            'intervention_duration': intervention.get('duration'),
            'intervention_delivery': intervention.get('delivery'),

            'comparator_type': comparator.get('type'),
            'comparator_details': comparator.get('details'),

            'follow_up_duration': extraction.get('follow_up_duration'),

            'rob_randomization': rob.get('randomization'),
            'rob_deviations': rob.get('deviations'),
            'rob_missing_data': rob.get('missing_data'),
            'rob_measurement': rob.get('measurement'),
            'rob_selection': rob.get('selection'),
            'rob_overall': rob.get('overall'),
            'rob_notes': rob.get('notes'),

            'extraction_notes': extraction.get('extraction_notes'),
        }

    def map_outcomes_to_model(
        self,
        outcomes: List[Dict[str, Any]],
        study_id: int,
    ) -> List[Dict[str, Any]]:
        """
        Map extracted outcomes to Outcome model fields.

        Args:
            outcomes: List of extracted outcome dicts
            study_id: ID of the parent study

        Returns:
            List of dicts matching Outcome model fields
        """
        mapped_outcomes = []

        for outcome in outcomes:
            intervention_result = outcome.get('intervention_result', {})
            control_result = outcome.get('control_result', {})
            effect_estimate = outcome.get('effect_estimate', {})

            mapped = {
                'study_id': study_id,
                'name': outcome.get('name'),
                'definition': outcome.get('definition'),
                'timepoint': outcome.get('timepoint'),
                'result_type': outcome.get('result_type'),
                'p_value': outcome.get('p_value'),
            }

            result_type = outcome.get('result_type', '')

            if result_type == 'continuous':
                mapped.update({
                    'intervention_mean': intervention_result.get('mean'),
                    'intervention_sd': intervention_result.get('sd'),
                    'intervention_n': intervention_result.get('n'),
                    'control_mean': control_result.get('mean'),
                    'control_sd': control_result.get('sd'),
                    'control_n': control_result.get('n'),
                    'mean_difference': effect_estimate.get('md') or effect_estimate.get('mean_difference'),
                    'mean_difference_ci_lower': effect_estimate.get('ci_lower'),
                    'mean_difference_ci_upper': effect_estimate.get('ci_upper'),
                })
            elif result_type == 'binary':
                mapped.update({
                    'intervention_events': intervention_result.get('events'),
                    'intervention_total': intervention_result.get('total') or intervention_result.get('n'),
                    'control_events': control_result.get('events'),
                    'control_total': control_result.get('total') or control_result.get('n'),
                    'odds_ratio': effect_estimate.get('or') or effect_estimate.get('odds_ratio'),
                    'odds_ratio_ci_lower': effect_estimate.get('or_ci_lower') or effect_estimate.get('ci_lower'),
                    'odds_ratio_ci_upper': effect_estimate.get('or_ci_upper') or effect_estimate.get('ci_upper'),
                    'risk_ratio': effect_estimate.get('rr') or effect_estimate.get('risk_ratio'),
                    'risk_ratio_ci_lower': effect_estimate.get('rr_ci_lower'),
                    'risk_ratio_ci_upper': effect_estimate.get('rr_ci_upper'),
                })
            elif result_type == 'time_to_event':
                mapped.update({
                    'hazard_ratio': effect_estimate.get('hr') or effect_estimate.get('hazard_ratio'),
                    'hazard_ratio_ci_lower': effect_estimate.get('hr_ci_lower') or effect_estimate.get('ci_lower'),
                    'hazard_ratio_ci_upper': effect_estimate.get('hr_ci_upper') or effect_estimate.get('ci_upper'),
                })

            mapped_outcomes.append(mapped)

        return mapped_outcomes
