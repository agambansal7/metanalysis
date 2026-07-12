"""
Statistical conversions for meta-analysis data extraction, so studies that report
summary statistics in non-standard forms can still be pooled.

- median/IQR or median/range -> mean/SD  (Wan et al. 2014, BMC Med Res Methodol)
- confidence interval -> standard error   (for effect estimates, log scale for ratios)
"""
import math
from typing import Optional

from scipy import stats


def median_iqr_to_mean_sd(median: float, q1: float, q3: float, n: int):
    """Estimate mean and SD from median and interquartile range (Wan et al. 2014, C3/method 3).

    mean ≈ (q1 + median + q3) / 3
    SD   ≈ (q3 - q1) / (2 * Φ⁻¹((0.75n - 0.125)/(n + 0.25)))
    """
    if None in (median, q1, q3, n) or n < 1 or q3 <= q1:
        return None, None
    mean = (q1 + median + q3) / 3.0
    denom = 2 * stats.norm.ppf((0.75 * n - 0.125) / (n + 0.25))
    sd = (q3 - q1) / denom if denom > 0 else None
    return float(mean), (float(sd) if sd and sd > 0 else None)


def median_range_to_mean_sd(median: float, low: float, high: float, n: int):
    """Estimate mean and SD from median and range/min-max (Wan et al. 2014, C1/method 1)."""
    if None in (median, low, high, n) or n < 1 or high <= low:
        return None, None
    mean = (low + 2 * median + high) / 4.0
    # xi(n) = 2 * Φ⁻¹((n - 0.375)/(n + 0.25))
    xi = 2 * stats.norm.ppf((n - 0.375) / (n + 0.25))
    sd = (high - low) / xi if xi > 0 else None
    return float(mean), (float(sd) if sd and sd > 0 else None)


def ci_to_se(lower: float, upper: float, log_scale: bool = False, conf: float = 0.95) -> Optional[float]:
    """Derive a standard error from a confidence interval.

    For ratio measures (OR/RR/HR) pass log_scale=True; the CI is on the ratio scale and
    the SE is returned on the log scale.
    """
    if lower is None or upper is None:
        return None
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    if log_scale:
        if lower <= 0 or upper <= 0:
            return None
        return float((math.log(upper) - math.log(lower)) / (2 * z))
    return float((upper - lower) / (2 * z))


def iqr_to_sd_simple(q1: float, q3: float) -> Optional[float]:
    """Quick IQR->SD approximation (IQR/1.35) as a fallback when n is unknown."""
    if q1 is None or q3 is None or q3 <= q1:
        return None
    return float((q3 - q1) / 1.35)
