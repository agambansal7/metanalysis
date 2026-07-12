"""
Generate a publication-style Methods and Results section from a project's real data
(PICO, search strategy, PRISMA counts, included studies, and meta-analysis results).
"""
import logging
from typing import Any, Dict

from anthropic import AsyncAnthropic

from app.config import get_settings
from app.utils.claude_response import get_response_text

logger = logging.getLogger(__name__)

REPORT_SYSTEM = """You are a medical writer producing the Methods and Results of a systematic review and meta-analysis manuscript following PRISMA 2020. Write formal, precise academic prose for a peer-reviewed journal. Use ONLY the data provided — never invent studies, numbers, effect sizes, or citations. Report numbers exactly as given. Where data are missing, state that it was not available; do not fabricate.

Write two sections as GitHub-flavored Markdown:

## Methods
Subheadings: eligibility criteria (PICO); information sources and search strategy (databases, the query concept, no outcome filter); study selection (two-stage AI-assisted screening — fast model then strong-model escalation — advisory with human confirmation; recall safeguards: seed-check and random-sample exclude audit); data extraction (timepoint-specific outcomes with source provenance; AI-assisted with human oversight); effect measures and synthesis (random-effects, REML tau² with Hartung-Knapp CI adjustment; Mantel-Haenszel/Peto noted for rare events); assessment of heterogeneity (I², tau², prediction interval), small-study effects, and leave-one-out sensitivity; certainty of evidence (GRADE) and risk of bias (framework as provided). Be transparent about AI assistance with human oversight.

## Results
Study selection with PRISMA flow numbers (identified, deduplicated, screened, excluded with reasons, included); characteristics of included studies (reference the baseline table); synthesis for EACH outcome — pooled effect with 95% CI, p-value, studies and participants, heterogeneity (I², tau²), prediction interval if available, and the GRADE certainty. Keep each estimate tied to its exact timepoint. Note outcomes that could not be pooled.

Do not write an abstract, introduction, discussion, or conclusion. Output only the Methods and Results markdown."""


def _fmt_analyses(analyses):
    if not analyses:
        return "No outcomes could be pooled."
    lines = []
    for a in analyses:
        grade = (a.get("grade") or {}).get("certainty", "not assessed")
        pi = a.get("prediction_interval")
        pi_txt = f" | 95% prediction interval {pi[0]}–{pi[1]}" if pi else ""
        lines.append(
            f"- Outcome: {a['outcome']} | measure: {a['effect_measure']} | studies: {a['n_studies']} | "
            f"pooled {a['effect_measure']} = {a['pooled_effect_display']} "
            f"(95% CI {a['ci_display'][0]}–{a['ci_display'][1]}), p={a['p_value']:.4f} | "
            f"I²={a['i_squared']:.0f}%, tau²={a.get('tau_squared')}{pi_txt} | "
            f"method: {a.get('pooling_method')} | GRADE certainty: {grade}"
        )
    return "\n".join(lines)


def _fmt_baseline(baseline):
    rows = baseline.get("rows", [])
    t = baseline.get("totals", {})
    lines = [f"- {r['study']}: design={r.get('design')}, N={r.get('total_n')} "
             f"(intervention {r.get('intervention_n')}, control {r.get('control_n')}), "
             f"mean age={r.get('mean_age')}, follow-up={r.get('follow_up')}" for r in rows]
    lines.append(f"- TOTAL: {t.get('studies')} studies, {t.get('total_n')} participants "
                 f"(intervention {t.get('intervention_n')}, control {t.get('control_n')})")
    return "\n".join(lines)


async def write_methods_results(project, analysis: Dict[str, Any], prisma: Dict[str, Any],
                                search: Dict[str, Any]) -> Dict[str, str]:
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    pico = project.pico or {}

    data = f"""RESEARCH QUESTION: {project.research_question}

PICO:
- Population: {pico.get('population')}
- Intervention: {pico.get('intervention')}
- Comparison: {pico.get('comparison')}
- Outcomes: {pico.get('outcomes')}

INCLUSION CRITERIA:
{chr(10).join('- '+c for c in (project.inclusion_criteria or []))}
EXCLUSION CRITERIA:
{chr(10).join('- '+c for c in (project.exclusion_criteria or []))}

SEARCH:
- Databases: {search.get('databases')}
- Query concept (Population AND Intervention, no outcome filter): {search.get('query','')[:600]}
- Total records identified: {search.get('total_identified')}

PRISMA FLOW:
- Records identified: {prisma.get('identified')}
- Duplicates removed: {prisma.get('duplicates')}
- Records screened (title/abstract): {prisma.get('screened')}
- Excluded at screening: {prisma.get('excluded')}
- Exclusion reasons (PICOS): {prisma.get('exclusion_reasons')}
- Confirmed for full-text / included in analysis: {prisma.get('included')}
- Screening: two-model AI cascade (fast first pass, strong-model escalation), advisory only, human-confirmed. Recall safeguards: seed-check and random-sample exclude audit.

INCLUDED STUDY CHARACTERISTICS:
{_fmt_baseline(analysis.get('baseline_table', {}))}

META-ANALYSIS RESULTS (random-effects, DerSimonian-Laird):
{_fmt_analyses(analysis.get('analyses', []))}
"""

    resp = await client.messages.create(
        model=settings.claude_model, max_tokens=6144,
        system=REPORT_SYSTEM,
        messages=[{"role": "user", "content": f"Write the Methods and Results from this data:\n\n{data}"}],
    )
    md = get_response_text(resp).strip()
    return {"markdown": md}


def build_docx(markdown: str, path: str, figures=None) -> str:
    """Render the manuscript markdown to a .docx (headings, bold, bullet lists), then
    append any figures (PRISMA diagram, forest/funnel/RoB plots) as images."""
    import re as _re
    from docx import Document
    from docx.shared import Pt, Inches

    doc = Document()
    styles = doc.styles["Normal"]
    styles.font.name = "Calibri"
    styles.font.size = Pt(11)

    def add_runs(par, text):
        # bold via **...**
        for i, part in enumerate(_re.split(r"\*\*(.+?)\*\*", text)):
            run = par.add_run(part)
            if i % 2 == 1:
                run.bold = True

    for raw in markdown.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif _re.match(r"^[-*] ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, line[2:].strip())
        else:
            add_runs(doc.add_paragraph(), line)

    for title, fig in (figures or []):
        import os
        if fig and os.path.exists(fig):
            doc.add_heading(title, level=2)
            try:
                doc.add_picture(fig, width=Inches(6.0))
            except Exception:
                pass
    doc.save(path)
    return path
