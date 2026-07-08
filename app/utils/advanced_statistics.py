"""
Advanced Statistical Methods for Meta-Analysis.
Includes Bayesian meta-analysis, outlier detection, multi-arm trials, and AI-guided effect measure selection.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.special import gammaln

logger = logging.getLogger(__name__)


# ==================== CONTINUITY CORRECTIONS ====================


def apply_continuity_correction(
    events: int,
    total: int,
    method: str = "constant",
    constant: float = 0.5
) -> Tuple[float, float]:
    """
    Apply continuity correction for zero cells.

    Args:
        events: Number of events
        total: Total sample size
        method: Correction method ("constant", "reciprocal", "treatment_arm")
        constant: Value for constant method

    Returns:
        Tuple of (corrected_events, corrected_total)
    """
    if events > 0 and events < total:
        return float(events), float(total)

    if method == "constant":
        # Add constant to all cells
        return events + constant, total + 2 * constant

    elif method == "reciprocal":
        # Sweeting's reciprocal of the opposite arm
        correction = 1.0 / (total + 1)
        return events + correction, total + 2 * correction

    elif method == "treatment_arm":
        # Proportional to sample size ratio
        correction = 0.5  # Simplified
        return events + correction, total + 2 * correction

    return float(events), float(total)


def calculate_effect_with_correction(
    events1: int,
    total1: int,
    events2: int,
    total2: int,
    measure: str = "or",
    correction_method: str = "constant"
) -> Dict[str, Any]:
    """
    Calculate effect size with automatic continuity correction for zero cells.
    """
    needs_correction = (events1 == 0 or events1 == total1 or
                        events2 == 0 or events2 == total2)

    if needs_correction:
        e1, t1 = apply_continuity_correction(events1, total1, correction_method)
        e2, t2 = apply_continuity_correction(events2, total2, correction_method)
    else:
        e1, t1, e2, t2 = events1, total1, events2, total2

    if measure == "or":
        # Odds Ratio
        a, b = e1, t1 - e1
        c, d = e2, t2 - e2

        log_or = np.log((a * d) / (b * c))
        se = np.sqrt(1/a + 1/b + 1/c + 1/d)

        return {
            "effect": log_or,
            "se": se,
            "measure": "log_or",
            "or": np.exp(log_or),
            "ci_lower": np.exp(log_or - 1.96 * se),
            "ci_upper": np.exp(log_or + 1.96 * se),
            "correction_applied": needs_correction,
            "correction_method": correction_method if needs_correction else None
        }

    elif measure == "rr":
        # Risk Ratio
        r1 = e1 / t1
        r2 = e2 / t2

        log_rr = np.log(r1 / r2)
        se = np.sqrt((1/e1) - (1/t1) + (1/e2) - (1/t2))

        return {
            "effect": log_rr,
            "se": se,
            "measure": "log_rr",
            "rr": np.exp(log_rr),
            "ci_lower": np.exp(log_rr - 1.96 * se),
            "ci_upper": np.exp(log_rr + 1.96 * se),
            "correction_applied": needs_correction,
            "correction_method": correction_method if needs_correction else None
        }

    elif measure == "rd":
        # Risk Difference
        r1 = e1 / t1
        r2 = e2 / t2

        rd = r1 - r2
        se = np.sqrt((r1 * (1 - r1) / t1) + (r2 * (1 - r2) / t2))

        return {
            "effect": rd,
            "se": se,
            "measure": "rd",
            "ci_lower": rd - 1.96 * se,
            "ci_upper": rd + 1.96 * se,
            "correction_applied": needs_correction
        }

    raise ValueError(f"Unknown measure: {measure}")


# ==================== BAYESIAN META-ANALYSIS ====================


class BayesianMetaAnalysis:
    """
    Bayesian random-effects meta-analysis using conjugate priors.
    """

    def __init__(
        self,
        prior_mean: float = 0.0,
        prior_variance: float = 10.0,
        prior_tau_shape: float = 1.0,
        prior_tau_scale: float = 0.5
    ):
        """
        Initialize with prior distributions.

        Args:
            prior_mean: Prior mean for pooled effect (weakly informative)
            prior_variance: Prior variance for pooled effect
            prior_tau_shape: Shape parameter for tau² (inverse-gamma prior)
            prior_tau_scale: Scale parameter for tau²
        """
        self.prior_mean = prior_mean
        self.prior_variance = prior_variance
        self.prior_tau_shape = prior_tau_shape
        self.prior_tau_scale = prior_tau_scale

    def fit(
        self,
        effects: np.ndarray,
        ses: np.ndarray,
        n_samples: int = 10000,
        warmup: int = 2000
    ) -> Dict[str, Any]:
        """
        Fit Bayesian meta-analysis using Gibbs sampling.

        Args:
            effects: Array of effect sizes
            ses: Array of standard errors
            n_samples: Number of MCMC samples
            warmup: Number of warmup samples to discard

        Returns:
            Dict with posterior estimates and credible intervals
        """
        effects = np.asarray(effects, dtype=float)
        ses = np.asarray(ses, dtype=float)
        variances = ses ** 2
        k = len(effects)

        # Initialize
        tau_sq = 0.1
        mu = np.mean(effects)

        # Storage for samples
        mu_samples = []
        tau_sq_samples = []

        # Gibbs sampling
        total_iterations = n_samples + warmup

        for i in range(total_iterations):
            # Sample mu given tau²
            weights = 1 / (variances + tau_sq)
            precision_prior = 1 / self.prior_variance
            precision_data = np.sum(weights)

            posterior_precision = precision_prior + precision_data
            posterior_mean = (
                precision_prior * self.prior_mean + np.sum(weights * effects)
            ) / posterior_precision

            mu = np.random.normal(
                posterior_mean,
                np.sqrt(1 / posterior_precision)
            )

            # Sample tau² given mu (using Metropolis-Hastings)
            # Propose new tau²
            tau_sq_proposal = np.abs(tau_sq + np.random.normal(0, 0.1))

            # Calculate log-likelihood ratio
            ll_current = self._log_likelihood(effects, variances, mu, tau_sq)
            ll_proposal = self._log_likelihood(effects, variances, mu, tau_sq_proposal)

            # Prior ratio (inverse-gamma)
            prior_current = self._log_inv_gamma(tau_sq, self.prior_tau_shape, self.prior_tau_scale)
            prior_proposal = self._log_inv_gamma(tau_sq_proposal, self.prior_tau_shape, self.prior_tau_scale)

            # Acceptance probability
            log_accept = (ll_proposal + prior_proposal) - (ll_current + prior_current)

            if np.log(np.random.random()) < log_accept:
                tau_sq = tau_sq_proposal

            # Store samples after warmup
            if i >= warmup:
                mu_samples.append(mu)
                tau_sq_samples.append(tau_sq)

        mu_samples = np.array(mu_samples)
        tau_sq_samples = np.array(tau_sq_samples)

        # Calculate posterior summaries
        return {
            "pooled_effect": {
                "mean": float(np.mean(mu_samples)),
                "median": float(np.median(mu_samples)),
                "sd": float(np.std(mu_samples)),
                "ci_lower": float(np.percentile(mu_samples, 2.5)),
                "ci_upper": float(np.percentile(mu_samples, 97.5)),
                "hdi_lower": float(self._hdi(mu_samples, 0.95)[0]),
                "hdi_upper": float(self._hdi(mu_samples, 0.95)[1]),
            },
            "tau_squared": {
                "mean": float(np.mean(tau_sq_samples)),
                "median": float(np.median(tau_sq_samples)),
                "ci_lower": float(np.percentile(tau_sq_samples, 2.5)),
                "ci_upper": float(np.percentile(tau_sq_samples, 97.5)),
            },
            "i_squared": {
                "mean": float(self._compute_i_squared(np.mean(tau_sq_samples), variances)),
                "ci_lower": float(self._compute_i_squared(np.percentile(tau_sq_samples, 2.5), variances)),
                "ci_upper": float(self._compute_i_squared(np.percentile(tau_sq_samples, 97.5), variances)),
            },
            "prediction_interval": {
                "lower": float(np.mean(mu_samples) - 1.96 * np.sqrt(np.mean(tau_sq_samples) + np.var(mu_samples))),
                "upper": float(np.mean(mu_samples) + 1.96 * np.sqrt(np.mean(tau_sq_samples) + np.var(mu_samples))),
            },
            "n_samples": len(mu_samples),
            "convergence": {
                "mu_rhat": self._compute_rhat(mu_samples),
                "tau_sq_rhat": self._compute_rhat(tau_sq_samples),
            }
        }

    def _log_likelihood(
        self,
        effects: np.ndarray,
        variances: np.ndarray,
        mu: float,
        tau_sq: float
    ) -> float:
        """Calculate log-likelihood."""
        total_var = variances + tau_sq
        ll = -0.5 * np.sum(np.log(total_var) + (effects - mu)**2 / total_var)
        return ll

    def _log_inv_gamma(self, x: float, shape: float, scale: float) -> float:
        """Log density of inverse-gamma distribution."""
        if x <= 0:
            return -np.inf
        return (shape * np.log(scale) - gammaln(shape) -
                (shape + 1) * np.log(x) - scale / x)

    def _hdi(self, samples: np.ndarray, credible_mass: float = 0.95) -> Tuple[float, float]:
        """Compute Highest Density Interval."""
        sorted_samples = np.sort(samples)
        n = len(sorted_samples)
        interval_size = int(np.ceil(credible_mass * n))

        widths = sorted_samples[interval_size:] - sorted_samples[:n - interval_size]
        min_idx = np.argmin(widths)

        return sorted_samples[min_idx], sorted_samples[min_idx + interval_size]

    def _compute_i_squared(self, tau_sq: float, variances: np.ndarray) -> float:
        """Compute I² from tau² and within-study variances."""
        typical_var = np.mean(variances)
        i_sq = tau_sq / (tau_sq + typical_var) * 100
        return max(0, min(100, i_sq))

    def _compute_rhat(self, samples: np.ndarray) -> float:
        """Compute R-hat convergence diagnostic (simplified)."""
        n = len(samples)
        half = n // 2
        chain1 = samples[:half]
        chain2 = samples[half:2*half]

        var1 = np.var(chain1, ddof=1)
        var2 = np.var(chain2, ddof=1)
        mean1 = np.mean(chain1)
        mean2 = np.mean(chain2)

        W = (var1 + var2) / 2
        B = half * np.var([mean1, mean2], ddof=1)

        var_hat = ((half - 1) / half) * W + (1 / half) * B
        rhat = np.sqrt(var_hat / W)

        return float(rhat)


# ==================== OUTLIER DETECTION ====================


class OutlierDetector:
    """Detect influential studies and outliers in meta-analysis."""

    @staticmethod
    def cook_distance(
        effects: np.ndarray,
        ses: np.ndarray,
        model: str = "random"
    ) -> List[Dict[str, Any]]:
        """
        Calculate Cook's distance for each study.

        Studies with Cook's D > 4/k (where k is number of studies) are potentially influential.
        """
        from app.utils.statistics import calculate_pooled_effect

        effects = np.asarray(effects, dtype=float)
        ses = np.asarray(ses, dtype=float)
        k = len(effects)

        # Full model estimate
        full_result = calculate_pooled_effect(effects, ses, model)
        full_effect = full_result["effect"]
        full_se = full_result["se"]

        results = []
        threshold = 4 / k

        for i in range(k):
            # Exclude study i
            mask = np.ones(k, dtype=bool)
            mask[i] = False

            reduced_result = calculate_pooled_effect(effects[mask], ses[mask], model)
            reduced_effect = reduced_result["effect"]

            # Cook's distance
            diff = full_effect - reduced_effect
            cooks_d = (diff ** 2) / (full_se ** 2)

            results.append({
                "study_index": i,
                "cooks_distance": float(cooks_d),
                "is_influential": cooks_d > threshold,
                "threshold": threshold,
                "effect_without": float(reduced_effect),
                "effect_change": float(diff)
            })

        return results

    @staticmethod
    def dfbetas(
        effects: np.ndarray,
        ses: np.ndarray,
        model: str = "random"
    ) -> List[Dict[str, Any]]:
        """
        Calculate DFBETAS for each study.

        DFBETAS measures how much each study influences the pooled effect estimate.
        Values > 2/sqrt(k) are considered influential.
        """
        from app.utils.statistics import calculate_pooled_effect

        effects = np.asarray(effects, dtype=float)
        ses = np.asarray(ses, dtype=float)
        k = len(effects)

        # Full model
        full_result = calculate_pooled_effect(effects, ses, model)
        full_effect = full_result["effect"]

        results = []
        threshold = 2 / np.sqrt(k)

        for i in range(k):
            mask = np.ones(k, dtype=bool)
            mask[i] = False

            reduced_result = calculate_pooled_effect(effects[mask], ses[mask], model)
            reduced_effect = reduced_result["effect"]
            reduced_se = reduced_result["se"]

            dfbeta = (full_effect - reduced_effect) / reduced_se

            results.append({
                "study_index": i,
                "dfbetas": float(dfbeta),
                "is_influential": abs(dfbeta) > threshold,
                "threshold": threshold
            })

        return results

    @staticmethod
    def studentized_residuals(
        effects: np.ndarray,
        ses: np.ndarray,
        model: str = "random"
    ) -> List[Dict[str, Any]]:
        """
        Calculate studentized residuals.

        Studies with |residual| > 2 may be outliers.
        """
        from app.utils.statistics import calculate_pooled_effect, calculate_heterogeneity

        effects = np.asarray(effects, dtype=float)
        ses = np.asarray(ses, dtype=float)
        variances = ses ** 2

        full_result = calculate_pooled_effect(effects, ses, model)
        pooled = full_result["effect"]

        het = calculate_heterogeneity(effects, ses)
        tau_sq = het["tau_squared"]

        results = []

        for i, (effect, var) in enumerate(zip(effects, variances)):
            residual = effect - pooled
            expected_var = var + tau_sq
            studentized = residual / np.sqrt(expected_var)

            results.append({
                "study_index": i,
                "residual": float(residual),
                "studentized_residual": float(studentized),
                "is_outlier": abs(studentized) > 2,
                "p_value": float(2 * (1 - stats.norm.cdf(abs(studentized))))
            })

        return results


# ==================== MULTI-ARM TRIAL HANDLING ====================


class MultiArmTrialHandler:
    """Handle multi-arm trials in meta-analysis."""

    @staticmethod
    def adjust_for_correlation(
        effects: List[float],
        ses: List[float],
        shared_arm_n: int,
        correlation: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Adjust standard errors for correlated comparisons from multi-arm trials.

        Args:
            effects: List of effect sizes from same trial (vs common comparator)
            ses: List of standard errors
            shared_arm_n: Sample size in shared comparator arm
            correlation: Assumed correlation between comparisons

        Returns:
            Adjusted effects and covariance matrix
        """
        k = len(effects)
        effects = np.array(effects)
        ses = np.array(ses)

        # Create covariance matrix
        cov_matrix = np.zeros((k, k))

        for i in range(k):
            for j in range(k):
                if i == j:
                    cov_matrix[i, j] = ses[i] ** 2
                else:
                    # Covariance due to shared control arm
                    cov_matrix[i, j] = correlation * ses[i] * ses[j]

        return effects, cov_matrix

    @staticmethod
    def contrast_based_analysis(
        arm_data: List[Dict[str, Any]],
        reference_arm: str = "placebo"
    ) -> List[Dict[str, Any]]:
        """
        Calculate all pairwise contrasts from multi-arm trial data.

        Args:
            arm_data: List of dicts with arm info (name, events, total, mean, sd, n)
            reference_arm: Name of reference arm for primary contrasts

        Returns:
            List of contrast results
        """
        contrasts = []

        # Find reference arm
        ref_data = None
        for arm in arm_data:
            if arm["name"].lower() == reference_arm.lower():
                ref_data = arm
                break

        if not ref_data:
            ref_data = arm_data[0]  # Use first arm as reference

        # Calculate contrasts vs reference
        for arm in arm_data:
            if arm["name"] == ref_data["name"]:
                continue

            if "events" in arm and "total" in arm:
                # Binary outcome
                result = calculate_effect_with_correction(
                    arm["events"], arm["total"],
                    ref_data["events"], ref_data["total"],
                    measure="rr"
                )
                contrasts.append({
                    "comparison": f"{arm['name']} vs {ref_data['name']}",
                    "type": "binary",
                    **result
                })

            elif "mean" in arm and "sd" in arm:
                # Continuous outcome
                md = arm["mean"] - ref_data["mean"]
                se = np.sqrt(
                    (arm["sd"]**2 / arm["n"]) +
                    (ref_data["sd"]**2 / ref_data["n"])
                )
                contrasts.append({
                    "comparison": f"{arm['name']} vs {ref_data['name']}",
                    "type": "continuous",
                    "effect": md,
                    "se": se,
                    "ci_lower": md - 1.96 * se,
                    "ci_upper": md + 1.96 * se
                })

        return contrasts


# ==================== AI-GUIDED EFFECT MEASURE SELECTION ====================


class EffectMeasureAdvisor:
    """AI-guided selection of appropriate effect measure."""

    @staticmethod
    def recommend_measure(
        outcomes: List[Dict[str, Any]],
        research_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Recommend appropriate effect measure based on outcome characteristics.

        Args:
            outcomes: List of outcome data from studies
            research_context: Optional context about the research question

        Returns:
            Recommendation with rationale
        """
        if not outcomes:
            return {"recommendation": None, "rationale": "No outcomes provided"}

        outcome_types = [o.get("type", "unknown") for o in outcomes]
        unique_types = set(outcome_types)

        # Check for time-to-event outcomes
        if "time_to_event" in unique_types or "survival" in unique_types:
            return {
                "recommendation": "hazard_ratio",
                "rationale": "Time-to-event outcomes are best summarized with hazard ratios",
                "alternative": None,
                "pooling_method": "generic_inverse_variance"
            }

        # Check for binary outcomes
        if "binary" in unique_types:
            # Analyze baseline risks
            baseline_risks = []
            for o in outcomes:
                if o.get("type") == "binary":
                    control = o.get("control_result", {})
                    if control.get("events") and control.get("total"):
                        risk = control["events"] / control["total"]
                        baseline_risks.append(risk)

            if baseline_risks:
                risk_variability = np.std(baseline_risks) if len(baseline_risks) > 1 else 0
                mean_risk = np.mean(baseline_risks)

                # If baseline risk is very low (<5%) or very high (>50%), OR may be problematic
                if mean_risk < 0.05 or mean_risk > 0.5:
                    return {
                        "recommendation": "risk_ratio",
                        "rationale": f"With baseline risk ~{mean_risk:.1%}, RR is more interpretable than OR",
                        "alternative": "risk_difference",
                        "pooling_method": "mantel_haenszel"
                    }

                # If baseline risk varies substantially
                if risk_variability > 0.15:
                    return {
                        "recommendation": "risk_ratio",
                        "rationale": f"High variability in baseline risk ({risk_variability:.2f}); RR is more stable",
                        "alternative": "odds_ratio",
                        "pooling_method": "mantel_haenszel"
                    }

                # Default for binary with moderate risk
                return {
                    "recommendation": "odds_ratio",
                    "rationale": "Moderate baseline risk with low variability; OR is appropriate",
                    "alternative": "risk_ratio",
                    "pooling_method": "mantel_haenszel"
                }

        # Check for continuous outcomes
        if "continuous" in unique_types:
            # Check if scales are comparable
            scales = [o.get("scale", "unknown") for o in outcomes if o.get("type") == "continuous"]
            unique_scales = set(scales)

            if len(unique_scales) == 1 and "unknown" not in unique_scales:
                return {
                    "recommendation": "mean_difference",
                    "rationale": "All studies use same measurement scale; MD preserves clinical interpretability",
                    "alternative": None,
                    "pooling_method": "inverse_variance"
                }
            else:
                return {
                    "recommendation": "standardized_mean_difference",
                    "rationale": "Different measurement scales require standardization",
                    "alternative": None,
                    "pooling_method": "inverse_variance",
                    "note": "Consider subgroup analysis by scale"
                }

        return {
            "recommendation": "generic_inverse_variance",
            "rationale": "Mixed or unclear outcome types; use generic method with pre-calculated effects",
            "alternative": None
        }
