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

    # Standard error
    se = np.sqrt((n1 + n2) / (n1 * n2) + (g**2) / (2 * (n1 + n2)))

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

    # Apply 0.5 continuity correction if needed
    a = events1 + 0.5 if events1 == 0 or events1 == total1 else events1
    b = (total1 - events1) + 0.5 if events1 == 0 or events1 == total1 else total1 - events1
    c = events2 + 0.5 if events2 == 0 or events2 == total2 else events2
    d = (total2 - events2) + 0.5 if events2 == 0 or events2 == total2 else total2 - events2

    if b == 0 or c == 0:
        return None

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

    # Apply 0.5 continuity correction if needed
    a = events1 + 0.5 if events1 == 0 else events1
    b = total1 + 0.5 if events1 == 0 else total1
    c = events2 + 0.5 if events2 == 0 else events2
    d = total2 + 0.5 if events2 == 0 else total2

    if c == 0 or b == 0 or d == 0:
        return None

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
    tau_method: str = "REML",
    hksj: bool = True,
) -> Dict[str, Any]:
    """
    Calculate a pooled effect (inverse-variance) with modern defaults.

    Args:
        effects: effect sizes (log scale for ratio measures)
        ses: standard errors
        model: 'fixed' or 'random'
        tau_method: between-study variance estimator for random effects:
            'REML' (default, recommended), 'PM' (Paule-Mandel), or 'DL'.
        hksj: apply the Hartung-Knapp-Sidik-Jonkman adjustment to the random-effects
            confidence interval (recommended default; uses a t-distribution). Falls back
            to the Wald/normal interval for fixed effects or k<2.

    Returns:
        Dict with pooled effect, SE, CI, p-value, weights, tau², and the methods used.
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    k = len(effects)
    variances = ses ** 2

    if model == "fixed":
        tau_sq = 0.0
        weights = 1 / variances
    else:
        tau_sq = _estimate_tau_squared(effects, ses, method=tau_method)
        weights = 1 / (variances + tau_sq)

    pooled = np.sum(weights * effects) / np.sum(weights)

    use_hksj = hksj and model == "random" and k >= 2
    if use_hksj:
        # Hartung-Knapp-Sidik-Jonkman: q-weighted variance with a t reference.
        # Modified Knapp-Hartung: floor the variance factor at 1 so under-dispersed
        # data cannot produce an anti-conservatively NARROW interval (metafor's default
        # safeguard). When there is real heterogeneity this widens the interval.
        q_hksj = max(1.0, float(np.sum(weights * (effects - pooled) ** 2) / (k - 1)))
        se_pooled = np.sqrt(q_hksj / np.sum(weights))
        crit = stats.t.ppf(0.975, k - 1)
        p_value = 2 * (1 - stats.t.cdf(abs(pooled / se_pooled), k - 1))
        z = pooled / se_pooled
    else:
        se_pooled = np.sqrt(1 / np.sum(weights))
        crit = 1.96
        z = pooled / se_pooled
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    ci_lower = pooled - crit * se_pooled
    ci_upper = pooled + crit * se_pooled
    weights_pct = (weights / np.sum(weights)) * 100

    return {
        'effect': float(pooled),
        'se': float(se_pooled),
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'z': float(z),
        'p_value': float(p_value),
        'weights': weights_pct.tolist(),
        'tau_squared': float(tau_sq),
        'method': f"{'fixed' if model=='fixed' else tau_method + ' random'}"
                  f"{' + Hartung-Knapp' if use_hksj else ''}",
    }


def mantel_haenszel_or(a, b, c, d) -> Dict[str, Any]:
    """Mantel-Haenszel pooled odds ratio from 2x2 counts (best for sparse/rare events).

    a=intervention events, b=intervention non-events, c=control events, d=control non-events.
    Returns log-OR, SE (Robins-Breslow-Greenland), and CI on the ratio scale.
    """
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
    n = a + b + c + d
    R = np.sum(a * d / n)
    S = np.sum(b * c / n)
    if S == 0:
        return {"error": "no discordant data for Mantel-Haenszel"}
    or_mh = R / S
    # Robins-Breslow-Greenland variance of ln(OR_MH)
    P = (a + d) / n
    Q = (b + c) / n
    var = (np.sum(P * a * d / n) / (2 * R ** 2)
           + np.sum((P * b * c + Q * a * d) / n) / (2 * R * S)
           + np.sum(Q * b * c / n) / (2 * S ** 2))
    se = float(np.sqrt(var))
    log_or = float(np.log(or_mh))
    z = log_or / se if se else 0.0
    return {"effect": log_or, "se": se,
            "ci_lower": log_or - 1.96 * se, "ci_upper": log_or + 1.96 * se,
            "z": float(z), "p_value": float(2 * (1 - stats.norm.cdf(abs(z)))),
            "method": "Mantel-Haenszel"}


def peto_or(a, n1, c, n2) -> Dict[str, Any]:
    """Peto one-step odds ratio (preferred for very rare events, no zero-cell correction).

    a=intervention events, n1=intervention total, c=control events, n2=control total.
    """
    a, n1, c, n2 = (np.asarray(x, float) for x in (a, n1, c, n2))
    N = n1 + n2
    E = (a + c) * n1 / N                       # expected intervention events
    V = (a + c) * (N - a - c) * n1 * n2 / (N ** 2 * (N - 1))
    O_minus_E = np.sum(a - E)
    Vsum = np.sum(V)
    if Vsum == 0:
        return {"error": "no variance for Peto"}
    log_or = float(O_minus_E / Vsum)
    se = float(np.sqrt(1 / Vsum))
    z = log_or / se if se else 0.0
    return {"effect": log_or, "se": se,
            "ci_lower": log_or - 1.96 * se, "ci_upper": log_or + 1.96 * se,
            "z": float(z), "p_value": float(2 * (1 - stats.norm.cdf(abs(z)))),
            "method": "Peto"}


def _tau_squared_dl(effects: np.ndarray, ses: np.ndarray) -> float:
    """DerSimonian-Laird tau²."""
    variances = ses ** 2
    weights = 1 / variances
    weighted_mean = np.sum(weights * effects) / np.sum(weights)
    q = np.sum(weights * (effects - weighted_mean) ** 2)
    df = len(effects) - 1
    c = np.sum(weights) - (np.sum(weights ** 2) / np.sum(weights))
    return float(max(0, (q - df) / c)) if c > 0 else 0.0


def _tau_squared_pm(effects: np.ndarray, ses: np.ndarray) -> float:
    """Paule-Mandel (empirical Bayes) tau² by iterating the generalized Q estimating eq."""
    variances = ses ** 2
    k = len(effects)
    tau2 = _tau_squared_dl(effects, ses)
    for _ in range(100):
        w = 1 / (variances + tau2)
        mu = np.sum(w * effects) / np.sum(w)
        f = np.sum(w * (effects - mu) ** 2) - (k - 1)
        if abs(f) < 1e-7:
            break
        deriv = -np.sum(w ** 2 * (effects - mu) ** 2)
        if deriv == 0:
            break
        tau2 = max(0.0, tau2 - f / deriv)
    return float(tau2)


def _tau_squared_reml(effects: np.ndarray, ses: np.ndarray) -> float:
    """Restricted maximum-likelihood tau² (recommended default) via fixed-point iteration."""
    variances = ses ** 2
    tau2 = max(_tau_squared_dl(effects, ses), 0.0)
    for _ in range(200):
        w = 1 / (variances + tau2)
        sw = np.sum(w)
        mu = np.sum(w * effects) / sw
        num = np.sum(w ** 2 * ((effects - mu) ** 2 - variances)) + np.sum(w ** 2) / sw
        den = np.sum(w ** 2)
        new = max(0.0, num / den)
        if abs(new - tau2) < 1e-9:
            tau2 = new
            break
        tau2 = new
    return float(tau2)


def _estimate_tau_squared(effects: np.ndarray, ses: np.ndarray, method: str = "REML") -> float:
    """Estimate between-study variance tau². method in {REML, PM, DL}."""
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    if len(effects) < 2:
        return 0.0
    m = (method or "REML").upper()
    if m == "DL":
        return _tau_squared_dl(effects, ses)
    if m == "PM":
        return _tau_squared_pm(effects, ses)
    return _tau_squared_reml(effects, ses)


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

    # Standardized effect = effect / SE
    # Precision = 1 / SE
    precision = 1 / ses
    standardized = effects / ses

    # Regress standardized effect on precision
    # Using weighted least squares
    try:
        slope, intercept, r_value, p_value, std_err = stats.linregress(precision, standardized)

        return {
            'intercept': float(intercept),
            'slope': float(slope),
            'se': float(std_err),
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

    # Simple implementation: estimate number of missing studies
    # and adjust effect estimate

    # Calculate initial pooled effect
    initial = calculate_pooled_effect(effects, ses, model="random")
    pooled_effect = initial['effect']

    # Rank studies by deviation from pooled effect
    deviations = effects - pooled_effect

    if side == "left":
        # Studies with effects below pooled are potentially missing
        candidates = np.where(deviations < 0)[0]
    else:
        candidates = np.where(deviations > 0)[0]

    # Simple heuristic: impute mirrored studies for asymmetric deviations
    n_impute = 0
    imputed_effects = list(effects)
    imputed_ses = list(ses)

    # Check for asymmetry
    for i in candidates:
        mirror_effect = 2 * pooled_effect - effects[i]
        # Check if mirror study exists
        mirror_exists = any(abs(e - mirror_effect) < 0.1 for e in effects)
        if not mirror_exists:
            imputed_effects.append(mirror_effect)
            imputed_ses.append(ses[i])
            n_impute += 1

    # Recalculate with imputed studies
    if n_impute > 0:
        adjusted = calculate_pooled_effect(
            np.array(imputed_effects),
            np.array(imputed_ses),
            model="random",
        )
        adjusted_effect = adjusted['effect']
    else:
        adjusted_effect = pooled_effect

    return {
        'adjusted_effect': float(adjusted_effect),
        'imputed_count': int(n_impute),
        'original_effect': float(pooled_effect),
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
