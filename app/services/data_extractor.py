"""
Full-text data extraction using Claude AI.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import EXTRACTION_PROMPT, get_settings
from app.services.pdf_processor import PDFProcessor
from app.utils.conversions import median_iqr_to_mean_sd, median_range_to_mean_sd

logger = logging.getLogger(__name__)


class DataExtractor:
    """Service for extracting structured data from study PDFs using Claude."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model
        self.pdf_processor = PDFProcessor()
        from app.utils.usage import new_counter
        self.usage = new_counter()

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
            from app.utils.usage import add_usage
            add_usage(self.usage, response)

            content = get_response_text(response)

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

            content = get_response_text(response)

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

    async def extract_reconciled(self, study_text: str) -> Dict[str, Any]:
        """
        Dual independent extraction: run extraction TWICE and reconcile the numeric
        outcome fields. Outcomes whose numbers disagree between the two passes are flagged
        (needs_verification=True) so a human can check them — extraction errors are the
        highest-impact errors in a meta-analysis.
        """
        first = await self.extract_from_text(study_text)
        second = await self.extract_from_text(study_text)

        def index(extracted):
            idx = {}
            for o in extracted.get("outcomes", []):
                key = (o.get("name_standardized") or o.get("name", "")).lower().strip()
                if key:
                    idx[key] = o
            return idx

        second_idx = index(second)
        num_fields = ["events", "total", "n", "mean", "sd"]

        for o in first.get("outcomes", []):
            key = (o.get("name_standardized") or o.get("name", "")).lower().strip()
            other = second_idx.get(key)
            if not other:
                o["needs_verification"] = True
                o["discrepancy_note"] = "Second extraction pass did not find this outcome."
                continue
            diffs = []
            for arm in ("intervention_result", "control_result"):
                a1, a2 = o.get(arm, {}) or {}, other.get(arm, {}) or {}
                for f in num_fields:
                    v1, v2 = a1.get(f), a2.get(f)
                    if v1 is None and v2 is None:
                        continue
                    if v1 is None or v2 is None:
                        diffs.append(f"{arm}.{f}: pass1={v1} vs pass2={v2}")
                    elif isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                        tol = max(1e-6, abs(v2) * 0.02)  # 2% tolerance for continuous
                        if abs(v1 - v2) > tol:
                            diffs.append(f"{arm}.{f}: pass1={v1} vs pass2={v2}")
            if diffs:
                o["needs_verification"] = True
                o["discrepancy_note"] = "Two extraction passes disagreed on: " + "; ".join(diffs[:6])
            else:
                o["needs_verification"] = False
        return first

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
            intervention_result = outcome.get('intervention_result', {}) or {}
            control_result = outcome.get('control_result', {}) or {}
            effect_estimate = outcome.get('effect_estimate', {}) or {}

            # name_standardized should carry the timepoint so different timepoints of the
            # same outcome pool separately and are never conflated.
            timepoint = outcome.get('timepoint')
            name_std = outcome.get('name_standardized')
            if not name_std:
                base = outcome.get('name') or 'outcome'
                name_std = f"{base} at {timepoint}" if timepoint and str(timepoint).lower() not in str(base).lower() else base

            mapped = {
                'study_id': study_id,
                'name': outcome.get('name'),
                'name_standardized': name_std,
                'definition': outcome.get('definition'),
                'timepoint': timepoint,
                'result_type': outcome.get('result_type'),
                'p_value': outcome.get('p_value'),
                'source_type': outcome.get('source_type'),
                'source_location': outcome.get('source_location'),
                'source_quote': outcome.get('source_quote'),
                'events_derived': bool(outcome.get('events_derived', False)),
                'needs_verification': bool(outcome.get('needs_verification', False)),
                'discrepancy_note': outcome.get('discrepancy_note'),
            }

            result_type = outcome.get('result_type', '')

            if result_type == 'continuous':
                # Convert median/IQR or median/range -> mean/SD (Wan et al.) when the
                # study did not report mean/SD directly, so it can still be pooled.
                def _mean_sd(arm):
                    m, sd = arm.get('mean'), arm.get('sd')
                    if m is not None and sd is not None:
                        return m, sd, False
                    n = arm.get('n')
                    if arm.get('median') is not None and arm.get('q1') is not None and arm.get('q3') is not None and n:
                        cm, csd = median_iqr_to_mean_sd(arm['median'], arm['q1'], arm['q3'], int(n))
                        if cm is not None:
                            return cm, csd, True
                    if arm.get('median') is not None and arm.get('min') is not None and arm.get('max') is not None and n:
                        cm, csd = median_range_to_mean_sd(arm['median'], arm['min'], arm['max'], int(n))
                        if cm is not None:
                            return cm, csd, True
                    return m, sd, False

                i_mean, i_sd, i_conv = _mean_sd(intervention_result)
                c_mean, c_sd, c_conv = _mean_sd(control_result)
                if i_conv or c_conv:
                    mapped['events_derived'] = True  # flag that values were derived
                mapped.update({
                    'intervention_mean': i_mean, 'intervention_sd': i_sd,
                    'intervention_n': intervention_result.get('n'),
                    'control_mean': c_mean, 'control_sd': c_sd,
                    'control_n': control_result.get('n'),
                    'mean_difference': effect_estimate.get('md') or effect_estimate.get('mean_difference'),
                    'mean_difference_ci_lower': effect_estimate.get('ci_lower'),
                    'mean_difference_ci_upper': effect_estimate.get('ci_upper'),
                })
            elif result_type == 'binary':
                i_total = intervention_result.get('total') or intervention_result.get('n')
                c_total = control_result.get('total') or control_result.get('n')
                i_events = intervention_result.get('events')
                c_events = control_result.get('events')

                # Safety net: back-calculate events from a reported percentage when the
                # model didn't (events = round(percent/100 * total)).
                def _derive(events, total, arm):
                    nonlocal derived
                    if events is None and total:
                        pct = arm.get('percent') if isinstance(arm.get('percent'), (int, float)) else None
                        if pct is None and isinstance(arm.get('rate'), (int, float)):
                            pct = arm['rate'] * 100 if arm['rate'] <= 1 else arm['rate']
                        if pct is not None:
                            derived = True
                            return round(pct / 100.0 * total)
                    return events

                derived = bool(outcome.get('events_derived', False))
                i_events = _derive(i_events, i_total, intervention_result)
                c_events = _derive(c_events, c_total, control_result)
                mapped['events_derived'] = derived

                mapped.update({
                    'intervention_events': i_events,
                    'intervention_total': i_total,
                    'control_events': c_events,
                    'control_total': c_total,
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
