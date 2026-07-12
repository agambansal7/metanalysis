"""
Complete statistical-analysis orchestration for a confirmed project.

Takes the confirmed, extracted studies and produces:
  - a baseline characteristics table (cumulative "Table 1")
  - per-outcome study tables + a summary-of-findings table
  - a full meta-analysis for every poolable outcome (>=2 studies), with forest and
    funnel plots
  - a reproducible dataset (CSV) and standalone R + Python scripts, so the analysis
    can be re-run independently for transparency.
"""
import logging
from pathlib import Path
from typing import Any, Dict, List

from app.services.code_generator import generate_r_script, generate_python_script, write_dataset_csv
from app.services.grade_assessment import GRADEAssessment
from app.services.meta_analyzer import MetaAnalyzer
from app.utils.visualizations import create_forest_plot, create_funnel_plot, create_risk_of_bias_plot

logger = logging.getLogger(__name__)

# Default effect measure per outcome type.
MEASURE_BY_TYPE = {"binary": "OR", "continuous": "SMD", "time_to_event": "HR"}
NULL_BY_MEASURE = {"OR": 1, "RR": 1, "HR": 1, "SMD": 0, "MD": 0}


class AnalysisOrchestrator:
    def __init__(self):
        self.analyzer = MetaAnalyzer()

    @staticmethod
    def _study_dicts(studies) -> List[Dict[str, Any]]:
        """Convert ORM studies to the dict shape run_meta_analysis expects."""
        out = []
        for s in studies:
            out.append({
                "id": s.id,
                "first_author": s.first_author,
                "year": s.year,
                "study_design": s.study_design,
                "outcomes": [
                    {
                        "name": o.name, "name_standardized": o.name_standardized,
                        "timepoint": o.timepoint, "result_type": o.result_type,
                        "intervention_mean": o.intervention_mean, "intervention_sd": o.intervention_sd,
                        "intervention_n": o.intervention_n, "control_mean": o.control_mean,
                        "control_sd": o.control_sd, "control_n": o.control_n,
                        "intervention_events": o.intervention_events, "intervention_total": o.intervention_total,
                        "control_events": o.control_events, "control_total": o.control_total,
                        "odds_ratio": o.odds_ratio, "odds_ratio_ci_lower": o.odds_ratio_ci_lower,
                        "odds_ratio_ci_upper": o.odds_ratio_ci_upper,
                        "risk_ratio": o.risk_ratio, "hazard_ratio": o.hazard_ratio,
                        "hazard_ratio_ci_lower": o.hazard_ratio_ci_lower,
                        "hazard_ratio_ci_upper": o.hazard_ratio_ci_upper,
                        "p_value": o.p_value,
                    }
                    for o in s.outcomes
                ],
            })
        return out

    @staticmethod
    def baseline_table(studies) -> Dict[str, Any]:
        """Cumulative baseline characteristics ('Table 1')."""
        rows = []
        tot_n = tot_i = tot_c = 0
        age_wsum = age_w = fem_wsum = fem_w = 0.0
        for s in studies:
            n = s.total_n or 0
            rows.append({
                "study": f"{s.first_author or '?'} {s.year or ''}".strip(),
                "design": s.study_design,
                "country": s.country,
                "total_n": s.total_n, "intervention_n": s.intervention_n, "control_n": s.control_n,
                "mean_age": s.mean_age, "percent_female": s.percent_female,
                "follow_up": s.follow_up_duration,
                "intervention": s.intervention_name, "comparator": s.comparator_details,
            })
            tot_n += n
            tot_i += s.intervention_n or 0
            tot_c += s.control_n or 0
            if s.mean_age is not None and n:
                age_wsum += s.mean_age * n; age_w += n
            if s.percent_female is not None and n:
                fem_wsum += s.percent_female * n; fem_w += n
        totals = {
            "studies": len(rows), "total_n": tot_n,
            "intervention_n": tot_i, "control_n": tot_c,
            "pooled_mean_age": round(age_wsum / age_w, 1) if age_w else None,
            "pooled_percent_female": round(fem_wsum / fem_w, 1) if fem_w else None,
        }
        return {"rows": rows, "totals": totals}

    def run_complete(self, project, studies, output_dir: Path) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        study_data = self._study_dicts(studies)

        # Study dicts carrying risk-of-bias domains + design (for GRADE and the RoB plot).
        grade_studies = [{
            "first_author": s.first_author, "year": s.year, "study_design": s.study_design,
            "rob_randomization": s.rob_randomization, "rob_deviations": s.rob_deviations,
            "rob_missing_data": s.rob_missing_data, "rob_measurement": s.rob_measurement,
            "rob_selection": s.rob_selection, "rob_overall": s.rob_overall,
        } for s in studies]
        # RCT vs observational start level for GRADE.
        designs = " ".join((s.study_design or "").lower() for s in studies)
        is_rct = "random" in designs and "cohort" not in designs and "observational" not in designs
        grader = GRADEAssessment()

        # 1. Poolable outcomes: shared standardized name + type across >=2 studies.
        summary = self.analyzer.get_outcome_summary(study_data)
        poolable = [o for o in summary if o["count"] >= 2]

        analyses = []
        for oc in poolable:
            name, rtype = oc["name"], oc["result_type"]
            measure = MEASURE_BY_TYPE.get(rtype, "SMD")
            result = self.analyzer.run_meta_analysis(study_data, name, measure, "random")
            if "error" in result or not result.get("study_results"):
                logger.warning(f"Skipping '{name}': {result.get('error', 'no usable data')}")
                continue

            slug = "".join(c if c.isalnum() else "_" for c in name)[:60]
            null = NULL_BY_MEASURE.get(measure, 0)
            forest_path = str(output_dir / f"forest_{slug}.png")
            funnel_path = str(output_dir / f"funnel_{slug}.png")
            try:
                create_forest_plot(
                    result["study_results"], result["pooled_effect"],
                    result["pooled_effect_ci_lower"], result["pooled_effect_ci_upper"],
                    effect_measure=measure, title=f"Forest plot — {name}",
                    output_path=forest_path, null_effect=null,
                )
            except Exception as e:
                logger.warning(f"forest plot failed for {name}: {e}"); forest_path = None
            try:
                effects = [s["effect"] for s in result["study_results"]]
                ses = [s["se"] for s in result["study_results"]]
                labels = [s["label"] for s in result["study_results"]]
                create_funnel_plot(effects, ses, result["pooled_effect"], labels, measure,
                                   f"Funnel plot — {name}", funnel_path)
            except Exception as e:
                logger.warning(f"funnel plot failed for {name}: {e}"); funnel_path = None

            import math as _m
            pi_lo, pi_hi = result.get("prediction_interval_lower"), result.get("prediction_interval_upper")
            ratio = measure in ("OR", "RR", "HR")
            pi_display = None
            if pi_lo is not None and pi_hi is not None:
                pi_display = [round(_m.exp(pi_lo), 2), round(_m.exp(pi_hi), 2)] if ratio else [round(pi_lo, 2), round(pi_hi, 2)]

            # Shape the meta result for the GRADE assessors (effects are on the analysis
            # scale — log for ratio measures — so the null is 0 for every measure).
            grade_result = {
                "heterogeneity": {"i_squared": result["i_squared"], "q_p_value": result["q_p_value"]},
                "ci_lower": result["pooled_effect_ci_lower"],
                "ci_upper": result["pooled_effect_ci_upper"],
                "effect": result["pooled_effect"], "null_effect": 0,
                "egger_test": {"p_value": result.get("egger_p_value", 1.0)},
            }
            try:
                grade = grader.assess_outcome(name, grade_studies, grade_result, is_rct=is_rct)
            except Exception as e:
                logger.warning(f"GRADE failed for {name}: {e}")
                grade = None

            analyses.append({
                "outcome": name, "result_type": rtype, "effect_measure": measure,
                "n_studies": result["n_studies"],
                "pooling_method": result.get("pooling_method"),
                "grade": {"certainty": grade["final_quality"], "downgrades": grade["total_downgrades"],
                          "summary": grade["summary"],
                          "domains": {k: v.get("rating") or v.get("assessment") for k, v in grade["domains"].items()}} if grade else None,
                "pooled_effect": result["pooled_effect"],
                "pooled_effect_display": self._display_effect(measure, result),
                "ci": [result["pooled_effect_ci_lower"], result["pooled_effect_ci_upper"]],
                "ci_display": self._display_ci(measure, result),
                "prediction_interval": pi_display,
                "p_value": result["pooled_effect_p_value"],
                "i_squared": result["i_squared"], "tau_squared": result.get("tau_squared"),
                "q_p_value": result["q_p_value"],
                "egger_p": result.get("egger_p_value") or result.get("egger_p"),
                "leave_one_out": result.get("leave_one_out"),
                "study_rows": self._outcome_rows(study_data, name, result),
                "forest_plot": forest_path, "funnel_plot": funnel_path,
            })

        baseline = self.baseline_table(studies)

        # Risk-of-bias traffic-light plot (RoB 2 for RCTs / ROBINS-I for observational).
        rob_plot = None
        if any(s.rob_overall for s in studies):
            try:
                rob_plot = str(output_dir / "risk_of_bias.png")
                create_risk_of_bias_plot(grade_studies, rob_plot)
            except Exception as e:
                logger.warning(f"RoB plot failed: {e}"); rob_plot = None

        # 2. Reproducible artefacts.
        csv_path = str(output_dir / "analysis_data.csv")
        write_dataset_csv(study_data, poolable, csv_path)
        r_path = str(output_dir / "reproduce_analysis.R")
        py_path = str(output_dir / "reproduce_analysis.py")
        Path(r_path).write_text(generate_r_script(poolable))
        Path(py_path).write_text(generate_python_script(poolable))

        return {
            "project_id": project.id,
            "n_confirmed_studies": len(studies),
            "rob_framework": "RoB 2 (randomized)" if is_rct else "ROBINS-I (non-randomized)",
            "rob_plot": rob_plot,
            "baseline_table": baseline,
            "poolable_outcomes": [o["name"] for o in poolable],
            "analyses": analyses,
            "reproducible_code": {"dataset_csv": csv_path, "r_script": r_path, "python_script": py_path},
        }

    @staticmethod
    def _display_effect(measure, result):
        import math
        e = result["pooled_effect"]
        return round(math.exp(e), 2) if measure in ("OR", "RR", "HR") else round(e, 2)

    @staticmethod
    def _display_ci(measure, result):
        import math
        lo, hi = result["pooled_effect_ci_lower"], result["pooled_effect_ci_upper"]
        if measure in ("OR", "RR", "HR"):
            return [round(math.exp(lo), 2), round(math.exp(hi), 2)]
        return [round(lo, 2), round(hi, 2)]

    @staticmethod
    def _outcome_rows(study_data, name, result):
        """One row per contributing study for the outcome table."""
        by_label = {s["label"]: s for s in result["study_results"]}
        rows = []
        for st in study_data:
            label = f"{st.get('first_author', 'Unknown')} {st.get('year', '')}".strip()
            match = next((o for o in st.get("outcomes", [])
                          if (o.get("name_standardized") or o.get("name", "")).lower() == name.lower()), None)
            if not match:
                continue
            row = {"study": label, "timepoint": match.get("timepoint")}
            if match.get("result_type") == "binary":
                row.update({
                    "intervention": f"{match.get('intervention_events')}/{match.get('intervention_total')}",
                    "control": f"{match.get('control_events')}/{match.get('control_total')}",
                })
            elif match.get("result_type") == "continuous":
                row.update({
                    "intervention": f"{match.get('intervention_mean')}±{match.get('intervention_sd')}",
                    "control": f"{match.get('control_mean')}±{match.get('control_sd')}",
                })
            if label in by_label:
                row["weight_pct"] = round(by_label[label].get("weight", 0), 1)
            rows.append(row)
        return rows
