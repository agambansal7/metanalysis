#!/usr/bin/env python3
"""
Complete Meta-Analysis Demonstration
Demonstrates the full workflow from research question to analysis results.
"""

import json
import time
import httpx

BASE_URL = "http://localhost:8000"


def run_demo():
    print("\n" + "="*70)
    print("  COMPLETE META-ANALYSIS DEMONSTRATION")
    print("  Research Topic: GLP-1 Receptor Agonists and Cardiovascular Outcomes")
    print("="*70)

    client = httpx.Client(base_url=BASE_URL, timeout=120.0)

    # Step 1: Create Project
    print("\n[1/7] Creating systematic review project...")
    project = client.post("/api/projects/", json={
        "name": "GLP-1 RA Cardiovascular Meta-Analysis",
        "description": "Systematic review and meta-analysis of GLP-1 receptor agonists on MACE in type 2 diabetes",
        "research_question": "What is the effect of GLP-1 receptor agonists compared to placebo on major adverse cardiovascular events (MACE) in patients with type 2 diabetes?"
    }).json()
    project_id = project["id"]
    print(f"      Created project: {project['name']} (ID: {project_id})")

    # Step 2: Generate Search Strategy
    print("\n[2/7] Generating AI-powered search strategy...")
    start = time.time()
    strategy = client.post("/api/search/strategy", json={
        "project_id": project_id,
        "research_question": project["research_question"]
    }).json()
    elapsed = time.time() - start

    print(f"      Strategy generated in {elapsed:.1f}s")
    print(f"      PICO Framework:")
    pico = strategy["pico"]
    print(f"        Population: {pico['population'][:70]}...")
    print(f"        Intervention: {pico['intervention'][:70]}...")
    print(f"        Comparison: {pico['comparison'][:70]}...")
    print(f"        Outcomes: {', '.join(pico['outcomes'][:3])}...")

    # Step 3: Execute PubMed Search
    print("\n[3/7] Executing PubMed literature search...")
    search_query = "(GLP-1[tiab] OR glucagon-like peptide-1[tiab] OR liraglutide[tiab] OR semaglutide[tiab] OR dulaglutide[tiab]) AND (cardiovascular[tiab] OR MACE[tiab] OR myocardial infarction[tiab] OR stroke[tiab]) AND (type 2 diabetes[tiab]) AND (randomized controlled trial[pt])"

    search_result = client.post("/api/search/execute", json={
        "project_id": project_id,
        "database": "pubmed",
        "query": search_query,
        "max_results": 15
    }).json()

    total_found = search_result["searches"][0]["total_found"]
    print(f"      Found {total_found} articles matching criteria")

    # Get articles
    articles = client.get(f"/api/search/{project_id}/articles").json()
    print(f"      Retrieved {len(articles)} articles with full metadata")

    # Show top 3 by relevance
    print("\n      Top 3 Most Relevant Articles:")
    for i, article in enumerate(articles[:3], 1):
        score = article.get("similarity_score", 0)
        print(f"        {i}. [{score:.2f}] {article['title'][:60]}...")
        print(f"           Authors: {', '.join(article['authors'][:2])} | Year: {article['year']}")

    # Step 4: AI Screening
    print("\n[4/7] Running AI-powered title/abstract screening...")
    screened_count = 0
    include_count = 0

    for article in articles[:5]:  # Screen first 5
        result = client.post(f"/api/screening/article/{article['id']}", json={
            "inclusion_criteria": [
                "Randomized controlled trial",
                "Adult patients with type 2 diabetes",
                "GLP-1 receptor agonist intervention",
                "Reports MACE or cardiovascular outcomes"
            ],
            "exclusion_criteria": [
                "Animal studies",
                "Pediatric population",
                "Review articles or meta-analyses",
                "Non-cardiovascular outcomes only"
            ],
            "research_question": project["research_question"]
        }).json()

        screened_count += 1
        decision = result.get("ai_decision", "unknown")
        confidence = result.get("ai_confidence", 0)

        if decision == "include":
            include_count += 1

        print(f"      Article {screened_count}: {decision.upper()} ({confidence}% confidence)")

    print(f"\n      Screening Summary: {include_count}/{screened_count} articles included")

    # Step 5: Statistical Calculations Demo
    print("\n[5/7] Demonstrating meta-analysis calculations...")

    # Simulate extracted data from major GLP-1 CVOTs
    mock_studies = [
        {"name": "LEADER (2016)", "events_intervention": 608, "total_intervention": 4668,
         "events_control": 694, "total_control": 4672},
        {"name": "SUSTAIN-6 (2016)", "events_intervention": 108, "total_intervention": 1648,
         "events_control": 146, "total_control": 1649},
        {"name": "REWIND (2019)", "events_intervention": 594, "total_intervention": 4949,
         "events_control": 663, "total_control": 4952},
        {"name": "PIONEER 6 (2019)", "events_intervention": 61, "total_intervention": 1591,
         "events_control": 76, "total_control": 1592},
    ]

    # Calculate effect sizes using our statistics module
    import sys
    sys.path.insert(0, "/Users/agam/ai-systematic-review")
    from app.utils.statistics import (
        calculate_risk_ratio,
        calculate_pooled_effect,
        calculate_heterogeneity,
        egger_test,
    )
    import numpy as np

    effects = []
    ses = []

    print("\n      Individual Study Results (Risk Ratios):")
    for study in mock_studies:
        result = calculate_risk_ratio(
            study["events_intervention"], study["total_intervention"],
            study["events_control"], study["total_control"]
        )
        rr = result["rr"]
        ci_lower = result["ci_lower"]
        ci_upper = result["ci_upper"]

        effects.append(result["effect"])  # log RR
        ses.append(result["se"])

        print(f"        {study['name']}: RR = {rr:.2f} [{ci_lower:.2f}, {ci_upper:.2f}]")

    # Pool effects
    effects = np.array(effects)
    ses = np.array(ses)

    pooled = calculate_pooled_effect(effects, ses, model="random")
    heterogeneity = calculate_heterogeneity(effects, ses)

    print("\n      Pooled Effect (Random Effects):")
    pooled_rr = np.exp(pooled["effect"])
    pooled_ci_lower = np.exp(pooled["ci_lower"])
    pooled_ci_upper = np.exp(pooled["ci_upper"])
    print(f"        RR = {pooled_rr:.2f} [{pooled_ci_lower:.2f}, {pooled_ci_upper:.2f}]")
    print(f"        P-value: {pooled['p_value']:.4f}")

    print("\n      Heterogeneity:")
    print(f"        I² = {heterogeneity['i_squared']:.1f}%")
    print(f"        τ² = {heterogeneity['tau_squared']:.4f}")
    print(f"        Q = {heterogeneity['q']:.2f}, df = {heterogeneity['df']}, p = {heterogeneity['q_p_value']:.4f}")

    # Egger's test
    egger = egger_test(effects, ses)
    print("\n      Publication Bias (Egger's Test):")
    print(f"        Intercept = {egger['intercept']:.3f}")
    print(f"        P-value = {egger['p_value']:.4f}")

    # Step 6: Generate Visualizations
    print("\n[6/7] Generating visualizations...")
    from app.utils.visualizations import create_forest_plot, create_funnel_plot
    import tempfile
    import os

    # Prepare data for forest plot
    forest_data = []
    for i, study in enumerate(mock_studies):
        result = calculate_risk_ratio(
            study["events_intervention"], study["total_intervention"],
            study["events_control"], study["total_control"]
        )
        forest_data.append({
            "label": study["name"],
            "effect": result["effect"],
            "ci_lower": result["effect"] - 1.96 * result["se"],
            "ci_upper": result["effect"] + 1.96 * result["se"],
            "weight": pooled["weights"][i],
        })

    output_dir = "/Users/agam/ai-systematic-review/data/outputs"
    os.makedirs(output_dir, exist_ok=True)

    forest_path = create_forest_plot(
        forest_data,
        pooled_effect=pooled["effect"],
        pooled_ci_lower=pooled["ci_lower"],
        pooled_ci_upper=pooled["ci_upper"],
        effect_measure="Log Risk Ratio",
        title="GLP-1 RA vs Placebo: Major Adverse Cardiovascular Events",
        output_path=f"{output_dir}/forest_plot.png",
    )
    print(f"      Forest plot saved: {forest_path}")

    funnel_path = create_funnel_plot(
        effects.tolist(),
        ses.tolist(),
        pooled_effect=pooled["effect"],
        effect_measure="Log Risk Ratio",
        title="Funnel Plot: GLP-1 RA MACE Meta-Analysis",
        output_path=f"{output_dir}/funnel_plot.png",
    )
    print(f"      Funnel plot saved: {funnel_path}")

    # Step 7: Summary
    print("\n[7/7] Meta-Analysis Summary")
    print("="*70)
    print(f"""
    Research Question: Effect of GLP-1 receptor agonists on MACE in T2DM

    Search Results:
      - Database: PubMed
      - Articles found: {total_found}
      - Articles screened: {screened_count}
      - Articles included: {include_count}

    Meta-Analysis Results (4 CVOTs):
      - Pooled Risk Ratio: {pooled_rr:.2f} (95% CI: {pooled_ci_lower:.2f}-{pooled_ci_upper:.2f})
      - P-value: {pooled['p_value']:.4f}
      - Heterogeneity: I² = {heterogeneity['i_squared']:.1f}%

    Interpretation:
      GLP-1 receptor agonists significantly reduce the risk of MACE
      compared to placebo ({"RR < 1, statistically significant" if pooled['p_value'] < 0.05 else "not significant"}).

    Outputs generated:
      - Forest plot: {output_dir}/forest_plot.png
      - Funnel plot: {output_dir}/funnel_plot.png
    """)
    print("="*70)
    print("\n  ✓ META-ANALYSIS DEMONSTRATION COMPLETE")
    print("="*70)

    client.close()


if __name__ == "__main__":
    run_demo()
