"""
Statistical meta-analysis engine.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from app.utils.statistics import (
    calculate_effect_size,
    calculate_pooled_effect,
    calculate_heterogeneity,
    egger_test,
    leave_one_out,
    trim_and_fill,
)

logger = logging.getLogger(__name__)


class MetaAnalyzer:
    """Service for performing statistical meta-analyses."""

    def __init__(self):
        pass

    def run_meta_analysis(
        self,
        studies: List[Dict[str, Any]],
        outcome_name: str,
        effect_measure: str = "SMD",
        model: str = "random",
    ) -> Dict[str, Any]:
        """
        Run a meta-analysis on extracted study data.

        Args:
            studies: List of study dicts with outcome data
            outcome_name: Name of the outcome to analyze
            effect_measure: Type of effect measure (SMD, OR, RR, HR, MD)
            model: Statistical model (fixed or random)

        Returns:
            Complete meta-analysis results
        """
        # Extract effect sizes and standard errors for the outcome
        effect_data = self._extract_effect_data(studies, outcome_name, effect_measure)

        if len(effect_data) < 2:
            logger.warning(f"Insufficient studies ({len(effect_data)}) for meta-analysis")
            return {
                "error": "Insufficient studies for meta-analysis (need at least 2)",
                "n_studies": len(effect_data),
            }

        effects = np.array([d['effect'] for d in effect_data])
        ses = np.array([d['se'] for d in effect_data])
        study_ids = [d['study_id'] for d in effect_data]
        study_labels = [d['label'] for d in effect_data]

        # Calculate pooled effect
        pooled_result = calculate_pooled_effect(effects, ses, model)

        # Calculate heterogeneity
        heterogeneity = calculate_heterogeneity(effects, ses)

        # Individual study weights and confidence intervals
        study_results = []
        weights = pooled_result.get('weights', [])

        for i, data in enumerate(effect_data):
            ci_lower = data['effect'] - 1.96 * data['se']
            ci_upper = data['effect'] + 1.96 * data['se']

            study_results.append({
                'study_id': data['study_id'],
                'label': data['label'],
                'effect': data['effect'],
                'se': data['se'],
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'weight': weights[i] if i < len(weights) else 0,
                'n': data.get('n'),
            })

        # Publication bias tests (need at least 10 studies for reliable results)
        pub_bias = {}
        if len(effects) >= 10:
            egger = egger_test(effects, ses)
            pub_bias['egger_intercept'] = egger['intercept']
            pub_bias['egger_p_value'] = egger['p_value']

            # Trim and fill
            tf_result = trim_and_fill(effects, ses)
            pub_bias['trim_fill_adjusted_effect'] = tf_result['adjusted_effect']
            pub_bias['trim_fill_studies_imputed'] = tf_result['imputed_count']
        else:
            pub_bias['note'] = "Insufficient studies for publication bias tests (need 10+)"

        # Leave-one-out sensitivity analysis (>= 3 studies)
        loo = None
        if len(effects) >= 3:
            try:
                loo_raw = leave_one_out(effects, ses, model=model)
                for i, r in enumerate(loo_raw):
                    if i < len(study_labels):
                        r['omitted'] = study_labels[i]
                loo = loo_raw
            except Exception as e:
                logger.warning(f"leave-one-out failed: {e}")

        # Leave-one-out sensitivity analysis
        sensitivity = leave_one_out(effects, ses, model)
        sensitivity_results = []
        for i, result in enumerate(sensitivity):
            sensitivity_results.append({
                'excluded_study_id': study_ids[i],
                'excluded_study_label': study_labels[i],
                'pooled_effect': result['pooled_effect'],
                'ci_lower': result['ci_lower'],
                'ci_upper': result['ci_upper'],
            })

        # Prediction interval (for random effects)
        prediction_interval = None
        if model == "random" and heterogeneity.get('tau_squared', 0) > 0:
            k = len(effects)
            if k > 2:
                tau_sq = heterogeneity['tau_squared']
                se_pooled = pooled_result['se']
                t_crit = stats.t.ppf(0.975, k - 2)
                pi_width = t_crit * np.sqrt(tau_sq + se_pooled ** 2)
                prediction_interval = {
                    'lower': pooled_result['effect'] - pi_width,
                    'upper': pooled_result['effect'] + pi_width,
                }

        return {
            'outcome_name': outcome_name,
            'effect_measure': effect_measure,
            'model': model,
            'pooling_method': pooled_result.get('method'),
            'n_studies': len(effects),

            # Pooled effect
            'pooled_effect': pooled_result['effect'],
            'pooled_effect_se': pooled_result['se'],
            'pooled_effect_ci_lower': pooled_result['ci_lower'],
            'pooled_effect_ci_upper': pooled_result['ci_upper'],
            'pooled_effect_p_value': pooled_result['p_value'],
            'pooled_effect_z': pooled_result.get('z'),

            # Heterogeneity
            'q_statistic': heterogeneity['q'],
            'q_p_value': heterogeneity['q_p_value'],
            'i_squared': heterogeneity['i_squared'],
            'tau_squared': heterogeneity.get('tau_squared'),

            # Prediction interval
            'prediction_interval_lower': prediction_interval['lower'] if prediction_interval else None,
            'prediction_interval_upper': prediction_interval['upper'] if prediction_interval else None,

            # Publication bias
            **pub_bias,

            # Individual study results
            'study_results': study_results,

            # Sensitivity analysis
            'sensitivity_results': sensitivity_results,
            'leave_one_out': loo,
        }

    def _extract_effect_data(
        self,
        studies: List[Dict[str, Any]],
        outcome_name: str,
        effect_measure: str,
    ) -> List[Dict[str, Any]]:
        """
        Extract effect sizes and standard errors for a specific outcome.

        Args:
            studies: List of study dicts
            outcome_name: Outcome to analyze
            effect_measure: Type of effect measure

        Returns:
            List of dicts with effect, se, study_id, label
        """
        effect_data = []

        for study in studies:
            study_id = study.get('id')
            label = f"{study.get('first_author', 'Unknown')} {study.get('year', '')}"

            outcomes = study.get('outcomes', [])

            # Find matching outcome
            matching_outcome = None
            for outcome in outcomes:
                # Match by exact name or standardized name
                if (outcome.get('name', '').lower() == outcome_name.lower() or
                    outcome.get('name_standardized', '').lower() == outcome_name.lower()):
                    matching_outcome = outcome
                    break

            if not matching_outcome:
                continue

            # Calculate effect size based on measure type
            result = self._calculate_study_effect(matching_outcome, effect_measure)

            if result:
                effect_data.append({
                    'study_id': study_id,
                    'label': label,
                    'effect': result['effect'],
                    'se': result['se'],
                    'n': result.get('n'),
                })

        return effect_data

    def _calculate_study_effect(
        self,
        outcome: Dict[str, Any],
        effect_measure: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Calculate effect size for a single outcome.

        Args:
            outcome: Outcome data dict
            effect_measure: Desired effect measure

        Returns:
            Dict with effect, se, n or None if calculation fails
        """
        result_type = outcome.get('result_type', '')

        try:
            if effect_measure == "SMD":
                # Standardized mean difference
                if result_type == 'continuous':
                    return calculate_effect_size(
                        'smd',
                        mean1=outcome.get('intervention_mean'),
                        sd1=outcome.get('intervention_sd'),
                        n1=outcome.get('intervention_n'),
                        mean2=outcome.get('control_mean'),
                        sd2=outcome.get('control_sd'),
                        n2=outcome.get('control_n'),
                    )

            elif effect_measure == "MD":
                # Mean difference
                if result_type == 'continuous':
                    return calculate_effect_size(
                        'md',
                        mean1=outcome.get('intervention_mean'),
                        sd1=outcome.get('intervention_sd'),
                        n1=outcome.get('intervention_n'),
                        mean2=outcome.get('control_mean'),
                        sd2=outcome.get('control_sd'),
                        n2=outcome.get('control_n'),
                    )

            elif effect_measure == "OR":
                # Odds ratio (log scale)
                if result_type == 'binary':
                    # Check if we have OR directly
                    if outcome.get('odds_ratio') and outcome.get('odds_ratio_ci_lower'):
                        return calculate_effect_size(
                            'or_direct',
                            or_value=outcome['odds_ratio'],
                            ci_lower=outcome['odds_ratio_ci_lower'],
                            ci_upper=outcome['odds_ratio_ci_upper'],
                        )
                    # Calculate from events
                    return calculate_effect_size(
                        'or',
                        events1=outcome.get('intervention_events'),
                        total1=outcome.get('intervention_total'),
                        events2=outcome.get('control_events'),
                        total2=outcome.get('control_total'),
                    )

            elif effect_measure == "RR":
                # Risk ratio (log scale)
                if result_type == 'binary':
                    if outcome.get('risk_ratio') and outcome.get('risk_ratio_ci_lower'):
                        return calculate_effect_size(
                            'rr_direct',
                            rr_value=outcome['risk_ratio'],
                            ci_lower=outcome['risk_ratio_ci_lower'],
                            ci_upper=outcome['risk_ratio_ci_upper'],
                        )
                    return calculate_effect_size(
                        'rr',
                        events1=outcome.get('intervention_events'),
                        total1=outcome.get('intervention_total'),
                        events2=outcome.get('control_events'),
                        total2=outcome.get('control_total'),
                    )

            elif effect_measure == "HR":
                # Hazard ratio (log scale)
                if outcome.get('hazard_ratio') and outcome.get('hazard_ratio_ci_lower'):
                    return calculate_effect_size(
                        'hr',
                        hr_value=outcome['hazard_ratio'],
                        ci_lower=outcome['hazard_ratio_ci_lower'],
                        ci_upper=outcome['hazard_ratio_ci_upper'],
                    )

        except Exception as e:
            logger.warning(f"Error calculating effect size: {e}")

        return None

    def run_subgroup_analysis(
        self,
        studies: List[Dict[str, Any]],
        outcome_name: str,
        effect_measure: str,
        subgroup_variable: str,
        model: str = "random",
    ) -> Dict[str, Any]:
        """
        Run subgroup analysis.

        Args:
            studies: List of study dicts
            outcome_name: Outcome to analyze
            effect_measure: Effect measure type
            subgroup_variable: Variable to subgroup by (e.g., 'study_design', 'country')
            model: Statistical model

        Returns:
            Subgroup analysis results
        """
        # Group studies by subgroup variable
        subgroups = {}
        for study in studies:
            value = study.get(subgroup_variable, 'Unknown')
            if value not in subgroups:
                subgroups[value] = []
            subgroups[value].append(study)

        # Run meta-analysis for each subgroup
        results = {}
        for subgroup_name, subgroup_studies in subgroups.items():
            if len(subgroup_studies) >= 2:
                subgroup_result = self.run_meta_analysis(
                    subgroup_studies,
                    outcome_name,
                    effect_measure,
                    model,
                )
                results[subgroup_name] = {
                    'n_studies': subgroup_result.get('n_studies', 0),
                    'pooled_effect': subgroup_result.get('pooled_effect'),
                    'ci_lower': subgroup_result.get('pooled_effect_ci_lower'),
                    'ci_upper': subgroup_result.get('pooled_effect_ci_upper'),
                    'i_squared': subgroup_result.get('i_squared'),
                }
            else:
                results[subgroup_name] = {
                    'n_studies': len(subgroup_studies),
                    'note': 'Insufficient studies for analysis',
                }

        # Test for subgroup differences
        subgroup_effects = []
        subgroup_ses = []
        for name, result in results.items():
            if result.get('pooled_effect') is not None:
                subgroup_effects.append(result['pooled_effect'])
                # Estimate SE from CI
                if result.get('ci_lower') and result.get('ci_upper'):
                    se = (result['ci_upper'] - result['ci_lower']) / (2 * 1.96)
                    subgroup_ses.append(se)

        subgroup_difference_p = None
        if len(subgroup_effects) >= 2:
            # Chi-square test for heterogeneity between subgroups
            effects = np.array(subgroup_effects)
            ses = np.array(subgroup_ses)
            weights = 1 / (ses ** 2)

            weighted_mean = np.sum(weights * effects) / np.sum(weights)
            q_between = np.sum(weights * (effects - weighted_mean) ** 2)
            df = len(effects) - 1

            subgroup_difference_p = 1 - stats.chi2.cdf(q_between, df)

        return {
            'subgroup_variable': subgroup_variable,
            'subgroups': results,
            'subgroup_difference_p_value': subgroup_difference_p,
        }

    def get_outcome_summary(self, studies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Get summary of all outcomes across studies.

        Args:
            studies: List of study dicts

        Returns:
            List of outcome summaries
        """
        outcome_counts = {}

        for study in studies:
            for outcome in study.get('outcomes', []):
                name = outcome.get('name_standardized') or outcome.get('name', 'Unknown')
                result_type = outcome.get('result_type', 'unknown')

                key = (name, result_type)
                if key not in outcome_counts:
                    outcome_counts[key] = {
                        'name': name,
                        'result_type': result_type,
                        'count': 0,
                        'studies': [],
                    }
                outcome_counts[key]['count'] += 1
                outcome_counts[key]['studies'].append(study.get('id'))

        return list(outcome_counts.values())
