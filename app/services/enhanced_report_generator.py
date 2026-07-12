"""
Enhanced Report Generation Service.
Generates structured abstracts, bibliographies, PRISMA checklists, and full manuscripts.
"""

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from anthropic import Anthropic
from app.utils.claude_response import get_response_text

from app.config import get_settings

logger = logging.getLogger(__name__)


class EnhancedReportGenerator:
    """
    Generates publication-ready systematic review reports with all required components.
    """

    def __init__(self):
        settings = get_settings()
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.claude_model

    async def generate_structured_abstract(
        self,
        project_data: Dict[str, Any],
        meta_analysis_results: Dict[str, Any],
        word_limit: int = 350,
    ) -> Dict[str, Any]:
        """
        Generate a structured abstract following PRISMA guidelines.

        Args:
            project_data: Project information including research question
            meta_analysis_results: Results from meta-analysis
            word_limit: Maximum word count

        Returns:
            Structured abstract with all sections
        """
        prompt = f"""Generate a structured abstract for this systematic review and meta-analysis.

RESEARCH QUESTION:
{project_data.get('research_question', '')}

KEY FINDINGS:
- Number of studies included: {meta_analysis_results.get('n_studies', 'N/A')}
- Pooled effect: {meta_analysis_results.get('pooled_effect', 'N/A')}
- 95% CI: [{meta_analysis_results.get('ci_lower', 'N/A')}, {meta_analysis_results.get('ci_upper', 'N/A')}]
- Heterogeneity I²: {meta_analysis_results.get('i_squared', 'N/A')}%
- P-value: {meta_analysis_results.get('p_value', 'N/A')}

PRISMA FLOW:
- Records identified: {project_data.get('prisma', {}).get('identified', 'N/A')}
- Studies included: {project_data.get('prisma', {}).get('included', 'N/A')}

GRADE QUALITY: {meta_analysis_results.get('grade_quality', 'Not assessed')}

Generate a structured abstract with these sections (total ≤{word_limit} words):

1. BACKGROUND: Why is this review important? (2-3 sentences)
2. OBJECTIVES: What was the research question? (1-2 sentences)
3. METHODS: Search strategy, databases, eligibility criteria, analysis methods (3-4 sentences)
4. RESULTS: Key findings with numbers (3-4 sentences)
5. CONCLUSIONS: Clinical implications and limitations (2-3 sentences)
6. SYSTEMATIC REVIEW REGISTRATION: [Placeholder for PROSPERO ID]

Return as JSON:
{{
    "background": "...",
    "objectives": "...",
    "methods": "...",
    "results": "...",
    "conclusions": "...",
    "registration": "PROSPERO [ID pending]",
    "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
    "word_count": <number>
}}"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                messages=[{"role": "user", "content": prompt}]
            )

            result_text = get_response_text(response)

            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]

            abstract = json.loads(result_text.strip())

            # Format as plain text version
            plain_text = f"""Background: {abstract['background']}

Objectives: {abstract['objectives']}

Methods: {abstract['methods']}

Results: {abstract['results']}

Conclusions: {abstract['conclusions']}

Systematic Review Registration: {abstract['registration']}

Keywords: {', '.join(abstract['keywords'])}"""

            abstract['plain_text'] = plain_text

            return abstract

        except Exception as e:
            logger.error(f"Error generating abstract: {e}")
            raise

    async def generate_bibliography(
        self,
        studies: List[Dict[str, Any]],
        format: str = "vancouver",
        include_dois: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate formatted bibliography/references list.

        Args:
            studies: List of study data with metadata
            format: Citation format (vancouver, apa, harvard, nature)
            include_dois: Whether to include DOI links

        Returns:
            Formatted bibliography
        """
        # Build reference list
        references = []

        for i, study in enumerate(studies, 1):
            ref = self._format_reference(study, format, i, include_dois)
            references.append(ref)

        return {
            "format": format,
            "count": len(references),
            "references": references,
            "formatted_text": "\n\n".join(references)
        }

    def _format_reference(
        self,
        study: Dict[str, Any],
        format: str,
        number: int,
        include_doi: bool
    ) -> str:
        """Format a single reference."""
        authors = study.get('authors', [])
        title = study.get('title', 'Untitled')
        journal = study.get('journal', 'Unknown Journal')
        year = study.get('year', 'n.d.')
        volume = study.get('volume', '')
        pages = study.get('pages', '')
        doi = study.get('doi', '')
        pmid = study.get('pmid', '')

        # Format authors
        if len(authors) > 6:
            author_str = ', '.join(authors[:6]) + ', et al'
        else:
            author_str = ', '.join(authors)

        if format == "vancouver":
            ref = f"{number}. {author_str}. {title}. {journal}. {year}"
            if volume:
                ref += f";{volume}"
            if pages:
                ref += f":{pages}"
            ref += "."
            if include_doi and doi:
                ref += f" doi:{doi}"

        elif format == "apa":
            ref = f"{author_str} ({year}). {title}. *{journal}*"
            if volume:
                ref += f", *{volume}*"
            if pages:
                ref += f", {pages}"
            ref += "."
            if include_doi and doi:
                ref += f" https://doi.org/{doi}"

        elif format == "harvard":
            ref = f"{author_str} ({year}) '{title}', *{journal}*"
            if volume:
                ref += f", vol. {volume}"
            if pages:
                ref += f", pp. {pages}"
            ref += "."
            if include_doi and doi:
                ref += f" Available at: https://doi.org/{doi}"

        else:  # nature/default
            ref = f"{author_str}. {title}. *{journal}*"
            if volume:
                ref += f" **{volume}**"
            if pages:
                ref += f", {pages}"
            ref += f" ({year})."
            if include_doi and doi:
                ref += f" https://doi.org/{doi}"

        return ref

    async def generate_prisma_checklist(
        self,
        report_content: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate PRISMA 2020 checklist with page/section references.

        Args:
            report_content: Full report content

        Returns:
            Completed PRISMA checklist
        """
        checklist_items = [
            # Title
            {"number": 1, "section": "TITLE", "item": "Title", "description": "Identify the report as a systematic review."},

            # Abstract
            {"number": 2, "section": "ABSTRACT", "item": "Abstract", "description": "See the PRISMA 2020 for Abstracts checklist."},

            # Introduction
            {"number": 3, "section": "INTRODUCTION", "item": "Rationale", "description": "Describe the rationale for the review in the context of existing knowledge."},
            {"number": 4, "section": "INTRODUCTION", "item": "Objectives", "description": "Provide an explicit statement of the objective(s) or question(s) the review addresses."},

            # Methods
            {"number": 5, "section": "METHODS", "item": "Eligibility criteria", "description": "Specify the inclusion and exclusion criteria for the review and how studies were grouped for the syntheses."},
            {"number": 6, "section": "METHODS", "item": "Information sources", "description": "Specify all databases, registers, websites, organisations, reference lists and other sources searched or consulted to identify studies."},
            {"number": 7, "section": "METHODS", "item": "Search strategy", "description": "Present the full search strategies for all databases, registers and websites, including any filters and limits used."},
            {"number": 8, "section": "METHODS", "item": "Selection process", "description": "Specify the methods used to decide whether a study met the inclusion criteria of the review."},
            {"number": 9, "section": "METHODS", "item": "Data collection process", "description": "Specify the methods used to collect data from reports, including how many reviewers collected data."},
            {"number": 10, "section": "METHODS", "item": "Data items", "description": "List and define all outcomes for which data were sought. List and define all other variables for which data were sought."},
            {"number": 11, "section": "METHODS", "item": "Study risk of bias assessment", "description": "Specify the methods used to assess risk of bias in the included studies."},
            {"number": 12, "section": "METHODS", "item": "Effect measures", "description": "Specify for each outcome the effect measure(s) used in the synthesis or presentation of results."},
            {"number": 13, "section": "METHODS", "item": "Synthesis methods", "description": "Describe the processes used to decide which studies were eligible for each synthesis."},
            {"number": 14, "section": "METHODS", "item": "Reporting bias assessment", "description": "Describe any methods used to assess risk of bias due to missing results in a synthesis."},
            {"number": 15, "section": "METHODS", "item": "Certainty assessment", "description": "Describe any methods used to assess certainty (or confidence) in the body of evidence for an outcome."},

            # Results
            {"number": 16, "section": "RESULTS", "item": "Study selection", "description": "Describe the results of the search and selection process, ideally using a flow diagram."},
            {"number": 17, "section": "RESULTS", "item": "Study characteristics", "description": "Cite each included study and present its characteristics."},
            {"number": 18, "section": "RESULTS", "item": "Risk of bias in studies", "description": "Present assessments of risk of bias for each included study."},
            {"number": 19, "section": "RESULTS", "item": "Results of individual studies", "description": "For all outcomes, present for each study data needed to calculate effect estimates and confidence intervals."},
            {"number": 20, "section": "RESULTS", "item": "Results of syntheses", "description": "For each synthesis, briefly summarise the characteristics and risk of bias among contributing studies."},
            {"number": 21, "section": "RESULTS", "item": "Reporting biases", "description": "Present assessments of risk of bias due to missing results for each synthesis assessed."},
            {"number": 22, "section": "RESULTS", "item": "Certainty of evidence", "description": "Present assessments of certainty (or confidence) in the body of evidence for each outcome assessed."},

            # Discussion
            {"number": 23, "section": "DISCUSSION", "item": "Discussion", "description": "Provide a general interpretation of the results in the context of other evidence."},
            {"number": 24, "section": "DISCUSSION", "item": "Limitations", "description": "Discuss any limitations of the evidence included in the review."},
            {"number": 25, "section": "DISCUSSION", "item": "Conclusions", "description": "Provide a general interpretation of the results in the context of other evidence."},

            # Other
            {"number": 26, "section": "OTHER INFORMATION", "item": "Registration and protocol", "description": "Provide registration information for the review, including register name and registration number."},
            {"number": 27, "section": "OTHER INFORMATION", "item": "Support", "description": "Describe sources of financial or non-financial support for the review."},
            {"number": 28, "section": "OTHER INFORMATION", "item": "Competing interests", "description": "Declare any competing interests of review authors."},
        ]

        # Use AI to locate items in the report
        prompt = f"""Review this systematic review content and identify where each PRISMA checklist item is addressed.

REPORT CONTENT:
{json.dumps(report_content, indent=2)[:10000]}  # Truncate for context

PRISMA CHECKLIST ITEMS:
{json.dumps(checklist_items, indent=2)}

For each item, indicate:
- "addressed": true/false
- "location": section name or "Not found"
- "quote": brief quote showing where it's addressed (if found)

Return as JSON array with same structure plus these fields."""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}]
            )

            result_text = get_response_text(response)

            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]

            completed_checklist = json.loads(result_text.strip())

            # Calculate completion statistics
            addressed = sum(1 for item in completed_checklist if item.get('addressed', False))
            total = len(completed_checklist)

            return {
                "checklist": completed_checklist,
                "completion": {
                    "addressed": addressed,
                    "total": total,
                    "percentage": round(addressed / total * 100, 1)
                },
                "missing_items": [
                    item for item in completed_checklist
                    if not item.get('addressed', False)
                ]
            }

        except Exception as e:
            logger.error(f"Error generating PRISMA checklist: {e}")
            # Return template checklist without locations
            return {
                "checklist": checklist_items,
                "completion": {"addressed": 0, "total": len(checklist_items), "percentage": 0},
                "error": str(e)
            }

    async def generate_full_manuscript(
        self,
        project_data: Dict[str, Any],
        studies: List[Dict[str, Any]],
        meta_analysis_results: Dict[str, Any],
        grade_assessments: List[Dict[str, Any]],
        target_journal: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate complete manuscript with all sections.

        Args:
            project_data: Project information
            studies: Included studies data
            meta_analysis_results: Meta-analysis results
            grade_assessments: GRADE assessments for outcomes
            target_journal: Optional target journal for formatting

        Returns:
            Complete manuscript
        """
        manuscript = {}

        # Generate abstract
        abstract = await self.generate_structured_abstract(
            project_data, meta_analysis_results
        )
        manuscript["abstract"] = abstract

        # Generate each section
        manuscript["introduction"] = await self._generate_introduction(project_data)
        manuscript["methods"] = await self._generate_methods(project_data, studies)
        manuscript["results"] = await self._generate_results(
            studies, meta_analysis_results, grade_assessments
        )
        manuscript["discussion"] = await self._generate_discussion(
            project_data, meta_analysis_results, grade_assessments
        )

        # Generate references
        bibliography = await self.generate_bibliography(studies)
        manuscript["references"] = bibliography

        # Generate PRISMA checklist
        prisma_checklist = await self.generate_prisma_checklist(manuscript)
        manuscript["prisma_checklist"] = prisma_checklist

        # Compile full text
        manuscript["full_text"] = self._compile_full_text(manuscript)

        # Word count
        manuscript["word_count"] = len(manuscript["full_text"].split())

        return manuscript

    async def _generate_introduction(self, project_data: Dict[str, Any]) -> str:
        """Generate introduction section."""
        prompt = f"""Write an Introduction section for a systematic review manuscript.

RESEARCH QUESTION: {project_data.get('research_question', '')}

The introduction should:
1. Establish the clinical/scientific importance of the topic (1-2 paragraphs)
2. Summarize what is already known and identify knowledge gaps (1 paragraph)
3. State the rationale for this systematic review (1 paragraph)
4. Clearly state the objectives using PICO framework (1 paragraph)

Write in academic style, third person, passive voice where appropriate.
Include citations as [Author, Year] - these will be replaced with numbered references.

Return the complete Introduction section (approximately 500-700 words)."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )

        return get_response_text(response)

    async def _generate_methods(
        self,
        project_data: Dict[str, Any],
        studies: List[Dict[str, Any]]
    ) -> str:
        """Generate methods section."""
        prompt = f"""Write a Methods section for a systematic review manuscript following PRISMA guidelines.

RESEARCH QUESTION: {project_data.get('research_question', '')}

SEARCH DETAILS:
- Databases searched: PubMed, Cochrane Library
- Search date: {project_data.get('search_date', datetime.now().strftime('%B %Y'))}
- Number of studies included: {len(studies)}

ELIGIBILITY CRITERIA:
Inclusion: {project_data.get('inclusion_criteria', ['Not specified'])}
Exclusion: {project_data.get('exclusion_criteria', ['Not specified'])}

Include these subsections:
1. Protocol and registration
2. Eligibility criteria
3. Information sources
4. Search strategy
5. Selection process
6. Data collection process
7. Data items
8. Study risk of bias assessment
9. Effect measures
10. Synthesis methods
11. Certainty assessment (GRADE)

Write in academic style with sufficient detail for reproducibility.
Approximately 1000-1500 words."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}]
        )

        return get_response_text(response)

    async def _generate_results(
        self,
        studies: List[Dict[str, Any]],
        meta_analysis_results: Dict[str, Any],
        grade_assessments: List[Dict[str, Any]]
    ) -> str:
        """Generate results section."""
        prompt = f"""Write a Results section for a systematic review manuscript.

INCLUDED STUDIES: {len(studies)} studies

META-ANALYSIS RESULTS:
{json.dumps(meta_analysis_results, indent=2)}

GRADE ASSESSMENTS:
{json.dumps(grade_assessments, indent=2)}

Include these subsections:
1. Study selection (reference PRISMA flow diagram as Figure 1)
2. Study characteristics (reference Table 1)
3. Risk of bias within studies (reference Figure 2)
4. Results of individual studies
5. Synthesis of results (reference forest plot as Figure 3)
6. Risk of bias across studies (publication bias)
7. Certainty of evidence (GRADE)

Report statistics precisely with effect estimates, 95% CIs, p-values, and I².
Approximately 1000-1500 words."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=3000,
            messages=[{"role": "user", "content": prompt}]
        )

        return get_response_text(response)

    async def _generate_discussion(
        self,
        project_data: Dict[str, Any],
        meta_analysis_results: Dict[str, Any],
        grade_assessments: List[Dict[str, Any]]
    ) -> str:
        """Generate discussion section."""
        prompt = f"""Write a Discussion section for a systematic review manuscript.

RESEARCH QUESTION: {project_data.get('research_question', '')}

KEY FINDINGS:
{json.dumps(meta_analysis_results, indent=2)}

GRADE QUALITY: {grade_assessments[0].get('final_quality', 'not assessed') if grade_assessments else 'not assessed'}

Include:
1. Summary of main findings (1-2 paragraphs)
2. Interpretation in context of existing evidence (2-3 paragraphs)
3. Strengths and limitations of the review (1-2 paragraphs)
4. Implications for practice (1 paragraph)
5. Implications for research (1 paragraph)
6. Conclusions (1 paragraph)

Be balanced, acknowledge limitations, and avoid overstatement.
Approximately 1500-2000 words."""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}]
        )

        return get_response_text(response)

    def _compile_full_text(self, manuscript: Dict[str, Any]) -> str:
        """Compile all sections into full manuscript text."""
        sections = []

        # Title
        sections.append("# [TITLE]\n")

        # Abstract
        sections.append("## Abstract\n")
        sections.append(manuscript.get("abstract", {}).get("plain_text", ""))

        # Main text
        sections.append("\n## Introduction\n")
        sections.append(manuscript.get("introduction", ""))

        sections.append("\n## Methods\n")
        sections.append(manuscript.get("methods", ""))

        sections.append("\n## Results\n")
        sections.append(manuscript.get("results", ""))

        sections.append("\n## Discussion\n")
        sections.append(manuscript.get("discussion", ""))

        # References
        sections.append("\n## References\n")
        sections.append(manuscript.get("references", {}).get("formatted_text", ""))

        return "\n".join(sections)

    async def generate_full_report(
        self,
        project_data: Dict[str, Any],
        analysis_results: List[Dict[str, Any]],
        format: str = "docx",
    ) -> str:
        """
        Generate a full systematic review report.

        Args:
            project_data: Project information
            analysis_results: Meta-analysis results
            format: Output format (docx, pdf, html)

        Returns:
            Path to generated report file
        """
        from pathlib import Path
        from app.config import get_settings

        settings = get_settings()
        output_dir = settings.output_dir / str(project_data.get("id", "unknown"))
        output_dir.mkdir(parents=True, exist_ok=True)

        # Combine analysis results for summary
        meta_summary = {}
        if analysis_results:
            primary = analysis_results[0]
            meta_summary = {
                "n_studies": primary.get("n_studies", 0),
                "pooled_effect": primary.get("pooled_effect"),
                "ci_lower": primary.get("pooled_effect_ci_lower"),
                "ci_upper": primary.get("pooled_effect_ci_upper"),
                "i_squared": primary.get("i_squared"),
                "p_value": primary.get("pooled_effect_p_value"),
            }

        # Generate abstract
        abstract = await self.generate_structured_abstract(project_data, meta_summary)

        # Generate methods section
        methods = await self._generate_methods(
            project_data,
            project_data.get("studies", [])
        )

        # Generate results section
        results = await self._generate_results(
            project_data.get("studies", []),
            meta_summary,
            []  # GRADE assessments
        )

        # Compile report content
        report_content = f"""# Systematic Review Report

## {project_data.get('name', 'Untitled Review')}

### Research Question
{project_data.get('research_question', '')}

---

## Abstract

{abstract.get('plain_text', '')}

---

## Methods

{methods}

---

## Results

{results}

---

## PRISMA Summary

- Records identified: {project_data.get('prisma', {}).get('total_identified', 0)}
- Duplicates removed: {project_data.get('prisma', {}).get('duplicates_removed', 0)}
- Records screened: {project_data.get('prisma', {}).get('screened', 0)}
- Full-text assessed: {project_data.get('prisma', {}).get('full_text_assessed', 0)}
- Studies included: {project_data.get('prisma', {}).get('included', 0)}

---

## Analysis Results

"""
        for i, analysis in enumerate(analysis_results, 1):
            report_content += f"""
### Analysis {i}: {analysis.get('outcome_name', 'Unknown')}

- Effect measure: {analysis.get('effect_measure', 'N/A')}
- Model: {analysis.get('model', 'N/A')}
- Studies included: {analysis.get('n_studies', 0)}
- Pooled effect: {analysis.get('pooled_effect', 'N/A'):.3f} (95% CI: {analysis.get('pooled_effect_ci_lower', 'N/A'):.3f} to {analysis.get('pooled_effect_ci_upper', 'N/A'):.3f})
- Heterogeneity: I² = {analysis.get('i_squared', 0):.1f}%
- P-value: {analysis.get('pooled_effect_p_value', 'N/A')}

"""

        # Write output file
        if format == "html":
            output_path = output_dir / "report.html"
            import markdown
            html_content = markdown.markdown(report_content)
            output_path.write_text(f"<!DOCTYPE html><html><body>{html_content}</body></html>")
        elif format == "docx":
            output_path = output_dir / "report.docx"
            try:
                from docx import Document
                doc = Document()
                doc.add_heading("Systematic Review Report", 0)

                for line in report_content.split('\n'):
                    if line.startswith('# '):
                        doc.add_heading(line[2:], 1)
                    elif line.startswith('## '):
                        doc.add_heading(line[3:], 2)
                    elif line.startswith('### '):
                        doc.add_heading(line[4:], 3)
                    elif line.strip():
                        doc.add_paragraph(line)

                doc.save(str(output_path))
            except ImportError:
                # Fallback to markdown if docx not available
                output_path = output_dir / "report.md"
                output_path.write_text(report_content)
        else:  # markdown/default
            output_path = output_dir / "report.md"
            output_path.write_text(report_content)

        logger.info(f"Report generated: {output_path}")
        return str(output_path)

    async def generate_bibliography(
        self,
        studies: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        format: str = "vancouver",
        include_dois: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate formatted bibliography/references list.

        Args:
            studies: List of study data with metadata
            output_path: Optional path to write file
            format: Citation format (vancouver, apa, harvard, nature)
            include_dois: Whether to include DOI links

        Returns:
            Formatted bibliography dict
        """
        # Build reference list
        references = []

        for i, study in enumerate(studies, 1):
            ref = self._format_reference(study, format, i, include_dois)
            references.append(ref)

        result = {
            "format": format,
            "count": len(references),
            "references": references,
            "formatted_text": "\n\n".join(references)
        }

        # Write to file if path provided
        if output_path:
            from pathlib import Path
            Path(output_path).write_text(result["formatted_text"])
            logger.info(f"Bibliography written to: {output_path}")

        return result
