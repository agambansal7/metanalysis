"""
Statistical functions for meta-analysis calculations.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def calculate_effect_size(
    effect_type: str,
    **kwargs,
) -> Optional[Dict[str, Any]]:
    """
    Calculate effect size and standard error.

    Args:
        effect_type: Type of effect ('smd', 'md', 'or', 'rr', 'hr', 'or_direct', 'rr_direct')
        **kwargs: Parameters specific to effect type

    Returns:
        Dict with 'effect', 'se', 'n' or None if calculation fails
    """
    try:
        if effect_type == 'smd':
            return _calculate_smd(
                kwargs.get('mean1'),
                kwargs.get('sd1'),
                kwargs.get('n1'),
                kwargs.get('mean2'),
                kwargs.get('sd2'),
                kwargs.get('n2'),
            )
        elif effect_type == 'md':
            return _calculate_md(
                kwargs.get('mean1'),
                kwargs.get('sd1'),
                kwargs.get('n1'),
                kwargs.get('mean2'),
                kwargs.get('sd2'),
                kwargs.get('n2'),
            )
        elif effect_type == 'or':
            return _calculate_or(
                kwargs.get('events1'),
                kwargs.get('total1'),
                kwargs.get('events2'),
                kwargs.get('total2'),
            )
        elif effect_type == 'or_direct':
            return _calculate_from_ratio(
                kwargs.get('or_value'),
                kwargs.get('ci_lower'),
                kwargs.get('ci_upper'),
            )
        elif effect_type == 'rr':
            return _calculate_rr(
                kwargs.get('events1'),
                kwargs.get('total1'),
                kwargs.get('events2'),
                kwargs.get('total2'),
            )
        elif effect_type == 'rr_direct':
            return _calculate_from_ratio(
                kwargs.get('rr_value'),
                kwargs.get('ci_lower'),
                kwargs.get('ci_upper'),
            )
        elif effect_type == 'hr':
            return _calculate_from_ratio(
                kwargs.get('hr_value'),
                kwargs.get('ci_lower'),
                kwargs.get('ci_upper'),
            )
        else:
            logger.warning(f"Unknown effect type: {effect_type}")
            return None

    except Exception as e:
        logger.error(f"Error calculating effect size: {e}")
        return None


def _calculate_smd(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
) -> Optional[Dict[str, Any]]:
    """Calculate standardized mean difference (Hedges' g)."""
    if any(v is None for v in [mean1, sd1, n1, mean2, sd2, n2]):
        return None

    n1, n2 = int(n1), int(n2)
    if n1 <= 1 or n2 <= 1:
        return None

    # Pooled standard deviation
    pooled_sd = np.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2))

    if pooled_sd == 0:
        return None

    # Cohen's d
    d = (mean1 - mean2) / pooled_sd

    # Hedges' correction factor
    df = n1 + n2 - 2
    j = 1 - (3 / (4 * df - 1))

    # Hedges' g
    g = d * j

    # Sampling variance of Hedges' g. Apply the small-sample correction
    # to the full variance of Cohen's d rather than only to the estimate.
    variance_d = (n1 + n2) / (n1 * n2) + (d**2) / (2 * df)
    se = np.sqrt((j**2) * variance_d)

    return {
        'effect': float(g),
        'se': float(se),
        'n': n1 + n2,
    }


def _calculate_md(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
) -> Optional[Dict[str, Any]]:
    """Calculate mean difference."""
    if any(v is None for v in [mean1, sd1, n1, mean2, sd2, n2]):
        return None

    n1, n2 = int(n1), int(n2)
    if n1 <= 0 or n2 <= 0:
        return None

    md = mean1 - mean2
    se = np.sqrt((sd1**2 / n1) + (sd2**2 / n2))

    return {
        'effect': float(md),
        'se': float(se),
        'n': n1 + n2,
    }


def _calculate_or(
    events1: int,
    total1: int,
    events2: int,
    total2: int,
) -> Optional[Dict[str, Any]]:
    """Calculate log odds ratio."""
    if any(v is None for v in [events1, total1, events2, total2]):
        return None

    events1, total1 = int(events1), int(total1)
    events2, total2 = int(events2), int(total2)
    if total1 <= 0 or total2 <= 0 or not (0 <= events1 <= total1) or not (0 <= events2 <= total2):
        return None

    # Double-zero and double-all-event studies do not identify a relative
    # treatment effect and must not acquire artificial information.
    if (events1 == 0 and events2 == 0) or (events1 == total1 and events2 == total2):
        return None

    a, b = float(events1), float(total1 - events1)
    c, d = float(events2), float(total2 - events2)
    if min(a, b, c, d) == 0:
        # Conventional constant correction applied symmetrically to the
        # complete 2x2 table. Analysis specifications should expose other
        # rare-event methods as explicit sensitivity analyses.
        a += 0.5
        b += 0.5
        c += 0.5
        d += 0.5

    log_or = np.log((a * d) / (b * c))
    se = np.sqrt(1/a + 1/b + 1/c + 1/d)

    return {
        'effect': float(log_or),
        'se': float(se),
        'n': total1 + total2,
    }


def _calculate_rr(
    events1: int,
    total1: int,
    events2: int,
    total2: int,
) -> Optional[Dict[str, Any]]:
    """Calculate log risk ratio."""
    if any(v is None for v in [events1, total1, events2, total2]):
        return None

    events1, total1 = int(events1), int(total1)
    events2, total2 = int(events2), int(total2)
    if total1 <= 0 or total2 <= 0 or not (0 <= events1 <= total1) or not (0 <= events2 <= total2):
        return None
    if events1 == 0 and events2 == 0:
        return None

    a, b = float(events1), float(total1)
    c, d = float(events2), float(total2)
    if events1 == 0 or events2 == 0:
        a += 0.5
        b += 1.0
        c += 0.5
        d += 1.0

    log_rr = np.log((a / b) / (c / d))
    se = np.sqrt((1/a) - (1/b) + (1/c) - (1/d))

    return {
        'effect': float(log_rr),
        'se': float(se),
        'n': total1 + total2,
    }


def _calculate_from_ratio(
    ratio: float,
    ci_lower: float,
    ci_upper: float,
) -> Optional[Dict[str, Any]]:
    """Calculate log ratio and SE from ratio and CI."""
    if any(v is None or v <= 0 for v in [ratio, ci_lower, ci_upper]):
        return None

    log_ratio = np.log(ratio)
    log_ci_lower = np.log(ci_lower)
    log_ci_upper = np.log(ci_upper)

    # SE from CI width
    se = (log_ci_upper - log_ci_lower) / (2 * 1.96)

    return {
        'effect': float(log_ratio),
        'se': float(se),
        'n': None,  # Unknown from ratio alone
    }


def calculate_pooled_effect(
    effects: np.ndarray,
    ses: np.ndarray,
    model: str = "random",
) -> Dict[str, Any]:
    """
    Calculate pooled effect using fixed or random effects model.

    Args:
        effects: Array of effect sizes
        ses: Array of standard errors
        model: 'fixed' or 'random'

    Returns:
        Dict with pooled effect, SE, CI, p-value, weights
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    if effects.ndim != 1 or ses.ndim != 1 or len(effects) != len(ses) or len(effects) == 0:
        raise ValueError("effects and ses must be non-empty one-dimensional arrays of equal length")
    if not np.all(np.isfinite(effects)) or not np.all(np.isfinite(ses)) or np.any(ses <= 0):
        raise ValueError("effects must be finite and standard errors must be finite and positive")
    if model not in {"fixed", "random"}:
        raise ValueError("model must be 'fixed' or 'random'")

    # Inverse variance weights
    variances = ses ** 2
    weights_fixed = 1 / variances

    tau_sq = 0.0
    inference_method = "inverse_variance_normal"
    critical_value = 1.96
    if model == "fixed":
        weights = weights_fixed
    else:
        # Random effects: REML is less biased than the legacy
        # DerSimonian-Laird moment estimator in many common settings.
        tau_sq = _estimate_tau_squared(effects, ses)
        weights = 1 / (variances + tau_sq)

    # Pooled effect
    pooled = np.sum(weights * effects) / np.sum(weights)

    # Standard error and critical value. For random effects with at least
    # two studies, use a modified HKSJ variance (never narrower than the
    # conventional Wald variance) and t inference.
    conventional_variance = 1 / np.sum(weights)
    se_pooled = np.sqrt(conventional_variance)
    if model == "random" and len(effects) >= 2:
        q_e = np.sum(weights * (effects - pooled) ** 2)
        hksj_variance = (q_e / (len(effects) - 1)) / np.sum(weights)
        se_pooled = np.sqrt(max(conventional_variance, hksj_variance))
        critical_value = stats.t.ppf(0.975, len(effects) - 1)
        inference_method = "reml_modified_hksj"

    # Confidence interval
    ci_lower = pooled - critical_value * se_pooled
    ci_upper = pooled + critical_value * se_pooled

    # Z-test and p-value
    statistic = pooled / se_pooled
    if model == "random" and len(effects) >= 2:
        p_value = 2 * stats.t.sf(abs(statistic), len(effects) - 1)
    else:
        p_value = 2 * stats.norm.sf(abs(statistic))

    # Normalize weights to percentages
    weights_pct = (weights / np.sum(weights)) * 100

    return {
        'effect': float(pooled),
        'se': float(se_pooled),
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'z': float(statistic),
        'p_value': float(p_value),
        'weights': weights_pct.tolist(),
        'tau_squared': float(tau_sq),
        'inference_method': inference_method,
    }


def _estimate_tau_squared(effects: np.ndarray, ses: np.ndarray) -> float:
    """Estimate between-study variance (tau²) using REML."""
    effects = np.asarray(effects, dtype=float)
    variances = np.asarray(ses, dtype=float) ** 2
    if len(effects) < 2:
        return 0.0

    # Start from the non-negative DerSimonian-Laird estimate.
    fixed_weights = 1 / variances
    fixed_mean = np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    q = np.sum(fixed_weights * (effects - fixed_mean) ** 2)
    c = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(fixed_weights)
    tau_sq = max(0.0, (q - (len(effects) - 1)) / c) if c > 0 else 0.0

    # Fisher-scoring update for the REML estimating equation.
    for _ in range(100):
        weights = 1 / (variances + tau_sq)
        mean = np.sum(weights * effects) / np.sum(weights)
        residual_sq = (effects - mean) ** 2
        score = 0.5 * (
            np.sum((weights**2) * residual_sq)
            - np.sum(weights)
            + np.sum(weights**2) / np.sum(weights)
        )
        information = 0.5 * np.sum(weights**2)
        if not np.isfinite(score) or information <= 0:
            break
        updated = max(0.0, tau_sq + score / information)
        if abs(updated - tau_sq) <= 1e-10 * max(1.0, tau_sq):
            tau_sq = updated
            break
        tau_sq = updated
    return float(tau_sq)


def calculate_heterogeneity(
    effects: np.ndarray,
    ses: np.ndarray,
) -> Dict[str, Any]:
    """
    Calculate heterogeneity statistics.

    Args:
        effects: Array of effect sizes
        ses: Array of standard errors

    Returns:
        Dict with Q, Q p-value, I², τ²
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)

    variances = ses ** 2
    weights = 1 / variances

    # Q statistic
    weighted_mean = np.sum(weights * effects) / np.sum(weights)
    q = np.sum(weights * (effects - weighted_mean) ** 2)

    # Degrees of freedom
    k = len(effects)
    df = k - 1

    # P-value for Q
    q_p_value = 1 - stats.chi2.cdf(q, df) if df > 0 else 1.0

    # I² statistic
    i_squared = max(0, (q - df) / q * 100) if q > 0 else 0

    # Tau squared
    tau_squared = _estimate_tau_squared(effects, ses)

    return {
        'q': float(q),
        'q_p_value': float(q_p_value),
        'i_squared': float(i_squared),
        'tau_squared': float(tau_squared),
        'df': int(df),
    }


def egger_test(effects: np.ndarray, ses: np.ndarray) -> Dict[str, Any]:
    """
    Egger's test for publication bias (funnel plot asymmetry).

    Args:
        effects: Array of effect sizes
        ses: Array of standard errors

    Returns:
        Dict with intercept, SE, t-statistic, p-value
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)

    if effects.ndim != 1 or ses.ndim != 1 or len(effects) != len(ses) or len(effects) < 3:
        return {'intercept': None, 'slope': None, 'se': None, 'p_value': None}
    if np.any(~np.isfinite(effects)) or np.any(~np.isfinite(ses)) or np.any(ses <= 0):
        return {'intercept': None, 'slope': None, 'se': None, 'p_value': None}

    precision = 1 / ses
    standardized = effects / ses

    # Regress standardized effect on precision
    # Using weighted least squares
    try:
        design = np.column_stack([np.ones(len(precision)), precision])
        coefficients, _, rank, _ = np.linalg.lstsq(design, standardized, rcond=None)
        if rank < 2:
            raise ValueError("insufficient variation in precision")
        intercept, slope = coefficients
        residuals = standardized - design @ coefficients
        degrees_of_freedom = len(precision) - 2
        residual_variance = np.sum(residuals**2) / degrees_of_freedom
        covariance = residual_variance * np.linalg.inv(design.T @ design)
        intercept_se = np.sqrt(covariance[0, 0])
        t_statistic = intercept / intercept_se if intercept_se > 0 else np.nan
        p_value = 2 * stats.t.sf(abs(t_statistic), degrees_of_freedom)

        return {
            'intercept': float(intercept),
            'slope': float(slope),
            'se': float(intercept_se),
            't': float(t_statistic),
            'p_value': float(p_value),
        }
    except Exception as e:
        logger.error(f"Egger test error: {e}")
        return {
            'intercept': None,
            'slope': None,
            'se': None,
            'p_value': None,
        }


def leave_one_out(
    effects: np.ndarray,
    ses: np.ndarray,
    model: str = "random",
) -> List[Dict[str, Any]]:
    """
    Leave-one-out sensitivity analysis.

    Args:
        effects: Array of effect sizes
        ses: Array of standard errors
        model: Statistical model

    Returns:
        List of results when each study is excluded
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)

    results = []
    k = len(effects)

    for i in range(k):
        # Exclude study i
        mask = np.ones(k, dtype=bool)
        mask[i] = False

        remaining_effects = effects[mask]
        remaining_ses = ses[mask]

        # Calculate pooled effect without study i
        if len(remaining_effects) >= 2:
            pooled = calculate_pooled_effect(remaining_effects, remaining_ses, model)
            results.append({
                'excluded_index': i,
                'pooled_effect': pooled['effect'],
                'ci_lower': pooled['ci_lower'],
                'ci_upper': pooled['ci_upper'],
            })
        else:
            results.append({
                'excluded_index': i,
                'pooled_effect': None,
                'ci_lower': None,
                'ci_upper': None,
            })

    return results


def trim_and_fill(
    effects: np.ndarray,
    ses: np.ndarray,
    side: str = "left",
) -> Dict[str, Any]:
    """
    Trim and fill method for publication bias.

    Args:
        effects: Array of effect sizes
        ses: Array of standard errors
        side: Side to impute ('left' or 'right')

    Returns:
        Dict with adjusted effect and number of imputed studies
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)

    # A previous implementation mirrored studies using an arbitrary distance
    # threshold. That is not Duval and Tweedie's trim-and-fill estimator and
    # could create misleading adjusted effects. Fail closed until a validated
    # implementation is integrated.
    initial = calculate_pooled_effect(effects, ses, model="random")
    return {
        'adjusted_effect': None,
        'imputed_count': None,
        'original_effect': float(initial['effect']),
        'available': False,
        'note': 'Trim-and-fill is disabled until a validated implementation is integrated.',
    }


def convert_or_to_rr(
    odds_ratio: float,
    baseline_risk: float,
) -> float:
    """
    Convert odds ratio to risk ratio.

    Args:
        odds_ratio: Odds ratio
        baseline_risk: Baseline risk in control group (0-1)

    Returns:
        Risk ratio
    """
    rr = odds_ratio / (1 - baseline_risk + baseline_risk * odds_ratio)
    return rr


def convert_smd_to_or(smd: float) -> float:
    """
    Convert standardized mean difference to log odds ratio.
    Using the approximation: log(OR) = SMD * (π / √3)

    Args:
        smd: Standardized mean difference

    Returns:
        Log odds ratio
    """
    return smd * (np.pi / np.sqrt(3))


def nnt_from_rr(
    risk_ratio: float,
    baseline_risk: float,
) -> Optional[float]:
    """
    Calculate Number Needed to Treat from risk ratio.

    Args:
        risk_ratio: Risk ratio
        baseline_risk: Baseline risk (0-1)

    Returns:
        NNT (positive) or NNH (negative)
    """
    if baseline_risk <= 0 or baseline_risk >= 1:
        return None

    arr = baseline_risk * (1 - risk_ratio)

    if arr == 0:
        return None

    nnt = 1 / abs(arr)
    return nnt if arr > 0 else -nnt


# ============== Convenience Wrapper Functions ==============


def calculate_odds_ratio(
    events1: int,
    total1: int,
    events2: int,
    total2: int,
) -> Optional[Dict[str, Any]]:
    """
    Calculate odds ratio from 2x2 table.
    
    Args:
        events1: Events in intervention group
        total1: Total in intervention group
        events2: Events in control group
        total2: Total in control group
    
    Returns:
        Dict with 'effect' (log OR), 'se', and calculated OR
    """
    result = _calculate_or(events1, total1, events2, total2)
    if result:
        result['or'] = np.exp(result['effect'])
        result['ci_lower'] = np.exp(result['effect'] - 1.96 * result['se'])
        result['ci_upper'] = np.exp(result['effect'] + 1.96 * result['se'])
    return result


def calculate_risk_ratio(
    events1: int,
    total1: int,
    events2: int,
    total2: int,
) -> Optional[Dict[str, Any]]:
    """
    Calculate risk ratio from 2x2 table.
    
    Args:
        events1: Events in intervention group
        total1: Total in intervention group
        events2: Events in control group
        total2: Total in control group
    
    Returns:
        Dict with 'effect' (log RR), 'se', and calculated RR
    """
    result = _calculate_rr(events1, total1, events2, total2)
    if result:
        result['rr'] = np.exp(result['effect'])
        result['ci_lower'] = np.exp(result['effect'] - 1.96 * result['se'])
        result['ci_upper'] = np.exp(result['effect'] + 1.96 * result['se'])
    return result


def calculate_mean_difference(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
) -> Optional[Dict[str, Any]]:
    """
    Calculate mean difference between two groups.
    
    Args:
        mean1: Mean in group 1
        sd1: SD in group 1
        n1: N in group 1
        mean2: Mean in group 2
        sd2: SD in group 2
        n2: N in group 2
    
    Returns:
        Dict with 'effect' (MD), 'se', and CI
    """
    result = _calculate_md(mean1, sd1, n1, mean2, sd2, n2)
    if result:
        result['md'] = result['effect']
        result['ci_lower'] = result['effect'] - 1.96 * result['se']
        result['ci_upper'] = result['effect'] + 1.96 * result['se']
    return result
