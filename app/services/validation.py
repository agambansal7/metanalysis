"""
Validation / benchmark harness.

Measures how well the pipeline reproduces a KNOWN answer:
  - screening agreement: given a gold-standard list of included PMIDs for a review, how
    many did the search retrieve and how many survived screening (recall), and how tight
    were the AI's includes (precision, F1).
  - pooled-estimate agreement: compare a computed pooled effect to the published value.

This turns "we think it works" into a measured number, and guards against regressions.
"""
import math
from typing import Any, Dict, List, Optional

from app.models.database import Article, Screening


def screening_agreement(project_id: int, gold_pmids: List[str], db) -> Dict[str, Any]:
    """Recall/precision of search + screening against a gold-standard included set."""
    gold = {str(p).strip() for p in gold_pmids if str(p).strip()}
    if not gold:
        return {"error": "no gold PMIDs provided"}

    articles = db.query(Article).filter(Article.project_id == project_id).all()
    by_pmid = {a.pmid: a for a in articles if a.pmid}

    retrieved, missed_by_search = [], []
    kept, dropped_by_screening = [], []
    for pmid in sorted(gold):
        art = by_pmid.get(pmid)
        if not art:
            missed_by_search.append(pmid)
            continue
        retrieved.append(pmid)
        scr = db.query(Screening).filter(Screening.article_id == art.id).first()
        survived = scr and (scr.ai_decision in ("include", "maybe")
                            or scr.final_decision == "include")
        (kept if survived else dropped_by_screening).append(
            {"pmid": pmid, "title": art.title, "ai_decision": scr.ai_decision if scr else None}
        )

    # Precision proxy: of the AI's include recommendations, how many are in the gold set.
    ai_includes = [a for a in articles if a.screening and a.screening.ai_decision == "include"]
    ai_include_pmids = {a.pmid for a in ai_includes if a.pmid}
    tp = len(ai_include_pmids & gold)
    precision = tp / len(ai_include_pmids) if ai_include_pmids else 0.0

    n_gold = len(gold)
    n_retrieved = len(retrieved)
    n_kept = len(kept)
    recall_search = n_retrieved / n_gold
    recall_screen = n_kept / n_retrieved if n_retrieved else 0.0
    overall_recall = n_kept / n_gold
    f1 = (2 * precision * overall_recall / (precision + overall_recall)
          if (precision + overall_recall) else 0.0)

    return {
        "gold_total": n_gold,
        "search_recall": {"retrieved": n_retrieved, "missed": len(missed_by_search),
                          "rate": round(recall_search, 3), "missed_pmids": missed_by_search},
        "screening_recall": {"kept": n_kept, "of_retrieved": n_retrieved,
                             "rate": round(recall_screen, 3),
                             "dropped": dropped_by_screening},
        "overall_recall": round(overall_recall, 3),
        "precision_vs_gold": round(precision, 3),
        "f1": round(f1, 3),
        "note": ("Precision is a lower bound: the AI may correctly include studies absent "
                 "from an incomplete gold list."),
    }


def pooled_agreement(observed: Dict[str, Any], published: Dict[str, Any]) -> Dict[str, Any]:
    """Compare a computed pooled estimate to a published one (ratio measures on ratio scale).

    observed/published: {effect, ci_lower, ci_upper}. Returns absolute/relative difference
    and whether the confidence intervals overlap.
    """
    oe, pe = observed.get("effect"), published.get("effect")
    if oe is None or pe is None:
        return {"error": "missing effect"}
    ratio = pe / oe if oe else None
    ol, ou = observed.get("ci_lower"), observed.get("ci_upper")
    pl, pu = published.get("ci_lower"), published.get("ci_upper")
    ci_overlap = None
    if None not in (ol, ou, pl, pu):
        ci_overlap = not (ou < pl or pu < ol)
    return {
        "observed": oe, "published": pe,
        "absolute_difference": round(abs(oe - pe), 3),
        "relative_ratio": round(ratio, 3) if ratio else None,
        "ci_overlap": ci_overlap,
        "agreement": "good" if (ci_overlap and abs(oe - pe) / abs(pe) < 0.15) else "check",
    }


async def run_benchmark_spec(spec: Dict[str, Any], db) -> Dict[str, Any]:
    """
    Run a benchmark spec END-TO-END: create a project, generate the search strategy,
    execute the PubMed search, screen, then measure screening agreement against the
    spec's gold-standard included PMIDs.

    Spec: {name, research_question, inclusion_criteria, exclusion_criteria,
           gold_included_pmids: [...], max_results?}
    """
    from app.models.database import Project
    from app.services.search_strategy import SearchStrategyGenerator
    from app.services.pubmed_client import PubMedClient
    from app.services.screening_service import ScreeningService

    project = Project(
        name=f"[BENCHMARK] {spec['name']}",
        research_question=spec["research_question"],
        review_type="meta_analysis",
        inclusion_criteria=spec.get("inclusion_criteria", []),
        exclusion_criteria=spec.get("exclusion_criteria", []),
        status="benchmark",
    )
    db.add(project)
    db.commit()
    db.refresh(project)

    strategy = await SearchStrategyGenerator().generate_strategy(spec["research_question"])
    project.pico = strategy.get("pico")
    db.commit()

    client = PubMedClient()
    articles = await client.search_and_fetch(strategy["pubmed_query"], spec.get("max_results", 2000))
    for ad in articles:
        if not db.query(Article).filter(Article.project_id == project.id,
                                        Article.pmid == ad.get("pmid")).first():
            db.add(Article(project_id=project.id, pmid=ad.get("pmid"), doi=ad.get("doi"),
                           title=ad.get("title"), abstract=ad.get("abstract"),
                           authors=ad.get("authors"), journal=ad.get("journal"),
                           year=ad.get("year"), source_database="pubmed"))
    db.commit()

    arts = db.query(Article).filter(Article.project_id == project.id).all()
    svc = ScreeningService()
    results = await svc.screen_batch(
        [{"id": a.id, "title": a.title, "abstract": a.abstract, "authors": a.authors,
          "year": a.year, "journal": a.journal} for a in arts],
        spec["research_question"], spec.get("inclusion_criteria", []),
        spec.get("exclusion_criteria", []), pre_rank=False,
    )
    for r in results:
        db.add(Screening(article_id=r["id"], ai_decision=r["ai_decision"],
                         ai_confidence=r["ai_confidence"], ai_reasoning=r.get("ai_reasoning"),
                         ai_exclusion_reason=r.get("ai_exclusion_reason"), ai_model=r.get("ai_model")))
    db.commit()

    agreement = screening_agreement(project.id, spec.get("gold_included_pmids", []), db)
    return {
        "project_id": project.id, "name": spec["name"],
        "articles_retrieved": len(arts),
        "true_pubmed_count": articles[0].get("search_count") if articles else None,
        "agreement": agreement,
    }
