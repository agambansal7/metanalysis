"""
Report generation service for PRISMA-compliant systematic review reports.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from anthropic import Anthropic
from app.utils.claude_response import get_response_text
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

from app.config import REPORT_METHODS_PROMPT, REPORT_RESULTS_PROMPT, get_settings
from app.utils.visualizations import create_prisma_diagram

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Service for generating systematic review reports."""

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model
        self.output_dir = settings.output_dir

    async def generate_methods_section(
        self,
        project_data: Dict[str, Any],
    ) -> str:
        """
        Generate Methods section using Claude.

        Args:
            project_data: Dict containing project information

        Returns:
            Methods section text
        """
        # Format search strategy
        searches = project_data.get('searches', [])
        search_strategy = ""
        databases = []
        search_date = None

        for search in searches:
            db = search.get('database', 'Unknown')
            databases.append(db)
            search_strategy += f"\n{db.upper()}:\n{search.get('query', '')}\n"
            if not search_date:
                search_date = search.get('search_date', datetime.now().strftime('%Y-%m-%d'))

        # Format PRISMA numbers
        prisma = project_data.get('prisma', {})

        prompt = REPORT_METHODS_PROMPT.format(
            research_question=project_data.get('research_question', ''),
            search_strategy=search_strategy,
            databases=", ".join(databases) if databases else "PubMed, Cochrane Library",
            search_date=search_date or datetime.now().strftime('%B %Y'),
            inclusion_criteria="\n".join(f"- {c}" for c in project_data.get('inclusion_criteria', [])),
            exclusion_criteria="\n".join(f"- {c}" for c in project_data.get('exclusion_criteria', [])),
            total_identified=prisma.get('total_identified', 0),
            duplicates_removed=prisma.get('duplicates_removed', 0),
            screened=prisma.get('screened', 0),
            excluded_abstract=prisma.get('excluded_screening', 0),
            full_text_assessed=prisma.get('full_text_assessed', 0),
            excluded_full_text=prisma.get('excluded_full_text', 0),
            included=prisma.get('included', 0),
            extraction_details=project_data.get('extraction_details', 'Data extraction was performed using a standardized form.'),
            statistical_methods=project_data.get('statistical_methods', 'Random-effects meta-analysis was performed using the DerSimonian-Laird method.'),
        )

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

            return get_response_text(response)

        except Exception as e:
            logger.error(f"Error generating methods section: {e}")
            return f"Error generating methods section: {e}"

    async def generate_results_section(
        self,
        project_data: Dict[str, Any],
        analysis_results: List[Dict[str, Any]],
    ) -> str:
        """
        Generate Results section using Claude.

        Args:
            project_data: Project information
            analysis_results: List of meta-analysis results

        Returns:
            Results section text
        """
        # Format study characteristics
        studies = project_data.get('studies', [])
        study_chars = self._format_study_characteristics(studies)

        # Format risk of bias summary
        rob_summary = self._format_rob_summary(studies)

        # Format meta-analysis results
        ma_results = self._format_ma_results(analysis_results)

        # Format heterogeneity
        heterogeneity = self._format_heterogeneity(analysis_results)

        # Format subgroup analyses
        subgroups = self._format_subgroups(analysis_results)

        # Format sensitivity analyses
        sensitivity = self._format_sensitivity(analysis_results)

        # Format publication bias
        pub_bias = self._format_publication_bias(analysis_results)

        prompt = REPORT_RESULTS_PROMPT.format(
            prisma_numbers=self._format_prisma_numbers(project_data.get('prisma', {})),
            study_characteristics=study_chars,
            risk_of_bias_summary=rob_summary,
            meta_analysis_results=ma_results,
            heterogeneity=heterogeneity,
            subgroup_analyses=subgroups,
            sensitivity_analyses=sensitivity,
            publication_bias=pub_bias,
        )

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

            return get_response_text(response)

        except Exception as e:
            logger.error(f"Error generating results section: {e}")
            return f"Error generating results section: {e}"

    def _format_study_characteristics(self, studies: List[Dict]) -> str:
        """Format study characteristics for the prompt."""
        if not studies:
            return "No studies included."

        lines = []
        for study in studies:
            line = f"- {study.get('first_author', 'Unknown')} {study.get('year', '')}: "
            line += f"{study.get('study_design', 'Unknown design')}, "
            line += f"N={study.get('total_n', 'NR')}, "
            line += f"{study.get('country', 'Unknown country')}"
            lines.append(line)

        return "\n".join(lines)

    def _format_rob_summary(self, studies: List[Dict]) -> str:
        """Format risk of bias summary."""
        if not studies:
            return "No risk of bias assessment available."

        domains = ['randomization', 'deviations', 'missing_data', 'measurement', 'selection', 'overall']
        summary = {}

        for domain in domains:
            summary[domain] = {'low': 0, 'some_concerns': 0, 'high': 0, 'unclear': 0}

        for study in studies:
            for domain in domains:
                value = study.get(f'rob_{domain}', 'unclear')
                if value in summary[domain]:
                    summary[domain][value] += 1

        lines = []
        for domain, counts in summary.items():
            line = f"{domain.replace('_', ' ').title()}: "
            line += f"Low={counts['low']}, Some concerns={counts['some_concerns']}, High={counts['high']}"
            lines.append(line)

        return "\n".join(lines)

    def _format_ma_results(self, results: List[Dict]) -> str:
        """Format meta-analysis results."""
        if not results:
            return "No meta-analyses performed."

        lines = []
        for result in results:
            if 'error' in result:
                continue

            effect = result.get('pooled_effect', 0)
            ci_lower = result.get('pooled_effect_ci_lower', 0)
            ci_upper = result.get('pooled_effect_ci_upper', 0)
            measure = result.get('effect_measure', 'Effect')

            line = f"{result.get('outcome_name', 'Outcome')}: "
            line += f"{measure} = {effect:.2f} (95% CI: {ci_lower:.2f} to {ci_upper:.2f}), "
            line += f"p = {result.get('pooled_effect_p_value', 'NS'):.3f}, "
            line += f"I² = {result.get('i_squared', 0):.1f}%"
            lines.append(line)

        return "\n".join(lines) if lines else "No valid meta-analyses."

    def _format_heterogeneity(self, results: List[Dict]) -> str:
        """Format heterogeneity results."""
        lines = []
        for result in results:
            if 'error' in result:
                continue

            line = f"{result.get('outcome_name', 'Outcome')}: "
            line += f"Q = {result.get('q_statistic', 0):.2f}, "
            line += f"p = {result.get('q_p_value', 1):.3f}, "
            line += f"I² = {result.get('i_squared', 0):.1f}%, "
            line += f"τ² = {result.get('tau_squared', 0):.3f}"
            lines.append(line)

        return "\n".join(lines) if lines else "Not applicable."

    def _format_subgroups(self, results: List[Dict]) -> str:
        """Format subgroup analysis results."""
        subgroup_results = []
        for result in results:
            if result.get('subgroup_results'):
                subgroup_results.append(str(result['subgroup_results']))

        return "\n".join(subgroup_results) if subgroup_results else "No subgroup analyses performed."

    def _format_sensitivity(self, results: List[Dict]) -> str:
        """Format sensitivity analysis results."""
        for result in results:
            sensitivity = result.get('sensitivity_results', [])
            if sensitivity:
                lines = ["Leave-one-out sensitivity analysis:"]
                for item in sensitivity[:5]:  # Show first 5
                    lines.append(
                        f"  Excluding {item.get('excluded_study_label', 'study')}: "
                        f"Effect = {item.get('pooled_effect', 0):.2f}"
                    )
                return "\n".join(lines)

        return "No sensitivity analyses performed."

    def _format_publication_bias(self, results: List[Dict]) -> str:
        """Format publication bias results."""
        lines = []
        for result in results:
            if result.get('egger_p_value') is not None:
                line = f"{result.get('outcome_name', 'Outcome')}: "
                line += f"Egger's test p = {result.get('egger_p_value', 1):.3f}"
                if result.get('trim_fill_studies_imputed'):
                    line += f", {result['trim_fill_studies_imputed']} studies imputed by trim-and-fill"
                lines.append(line)

        return "\n".join(lines) if lines else "Insufficient studies for publication bias assessment."

    def _format_prisma_numbers(self, prisma: Dict) -> str:
        """Format PRISMA flow numbers."""
        return f"""
Total identified: {prisma.get('total_identified', 0)}
Duplicates removed: {prisma.get('duplicates_removed', 0)}
Screened: {prisma.get('screened', 0)}
Excluded at screening: {prisma.get('excluded_screening', 0)}
Full-text assessed: {prisma.get('full_text_assessed', 0)}
Excluded at full-text: {prisma.get('excluded_full_text', 0)}
Included: {prisma.get('included', 0)}
"""

    async def generate_full_report(
        self,
        project_data: Dict[str, Any],
        analysis_results: List[Dict[str, Any]],
        output_format: str = "docx",
    ) -> str:
        """
        Generate a complete systematic review report.

        Args:
            project_data: Project information
            analysis_results: Meta-analysis results
            output_format: Output format (docx, pdf, html)

        Returns:
            Path to generated report
        """
        # Generate sections
        methods = await self.generate_methods_section(project_data)
        results = await self.generate_results_section(project_data, analysis_results)

        # Create output directory
        project_id = project_data.get('id', 'unknown')
        output_path = self.output_dir / str(project_id)
        output_path.mkdir(parents=True, exist_ok=True)

        # Generate document
        if output_format == "docx":
            report_path = self._create_docx_report(
                output_path,
                project_data,
                methods,
                results,
            )
        else:
            # Default to docx
            report_path = self._create_docx_report(
                output_path,
                project_data,
                methods,
                results,
            )

        return str(report_path)

    def _create_docx_report(
        self,
        output_path: Path,
        project_data: Dict,
        methods: str,
        results: str,
    ) -> Path:
        """Create a Word document report."""
        doc = Document()

        # Title
        title = doc.add_heading(project_data.get('name', 'Systematic Review'), 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Subtitle
        subtitle = doc.add_paragraph()
        subtitle.add_run("A Systematic Review and Meta-Analysis").italic = True
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Research Question
        doc.add_heading("Research Question", level=1)
        doc.add_paragraph(project_data.get('research_question', ''))

        # Methods
        doc.add_heading("Methods", level=1)
        for para in methods.split('\n\n'):
            if para.strip():
                doc.add_paragraph(para.strip())

        # Results
        doc.add_heading("Results", level=1)
        for para in results.split('\n\n'):
            if para.strip():
                doc.add_paragraph(para.strip())

        # Save
        filename = f"systematic_review_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
        report_path = output_path / filename
        doc.save(report_path)

        logger.info(f"Report saved to {report_path}")
        return report_path

    def generate_prisma_diagram(
        self,
        prisma_data: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate PRISMA flow diagram.

        Args:
            prisma_data: PRISMA flow data
            output_path: Optional output path

        Returns:
            Path to generated diagram
        """
        if output_path is None:
            output_path = str(self.output_dir / "prisma_diagram.png")

        return create_prisma_diagram(prisma_data, output_path)

    def generate_study_table(
        self,
        studies: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Generate study characteristics table data.

        Args:
            studies: List of study dicts

        Returns:
            Table data as list of row dicts
        """
        rows = []
        for study in studies:
            rows.append({
                'Author': f"{study.get('first_author', '')} {study.get('year', '')}",
                'Design': study.get('study_design', ''),
                'Country': study.get('country', ''),
                'N': study.get('total_n', ''),
                'Intervention': study.get('intervention_name', ''),
                'Comparator': study.get('comparator_type', ''),
                'Follow-up': study.get('follow_up_duration', ''),
                'Outcomes': ', '.join([o.get('name', '') for o in study.get('outcomes', [])]),
            })
        return rows

    def generate_rob_table(
        self,
        studies: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Generate risk of bias table data.

        Args:
            studies: List of study dicts

        Returns:
            Table data as list of row dicts
        """
        rows = []
        for study in studies:
            rows.append({
                'Study': f"{study.get('first_author', '')} {study.get('year', '')}",
                'Randomization': study.get('rob_randomization', 'unclear'),
                'Deviations': study.get('rob_deviations', 'unclear'),
                'Missing Data': study.get('rob_missing_data', 'unclear'),
                'Measurement': study.get('rob_measurement', 'unclear'),
                'Selection': study.get('rob_selection', 'unclear'),
                'Overall': study.get('rob_overall', 'unclear'),
            })
        return rows
