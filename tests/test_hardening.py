"""Regression tests for publication-safety defects found during the audit."""

import numpy as np
import pytest
from scipy import stats

from app.services.enhanced_search import EnhancedSearchService
from app.services.grade_assessment import GRADEAssessment
from app.utils.advanced_statistics import BayesianMetaAnalysis, OutlierDetector
from app.utils.statistics import (
    calculate_effect_size,
    calculate_pooled_effect,
    egger_test,
    trim_and_fill,
)


class _HydratedPubMedClient:
    async def search_and_fetch(self, query, max_results):
        return [{"pmid": "123", "title": "Trial", "source_database": None}]


class _FailingPubMedClient:
    async def search_and_fetch(self, query, max_results):
        raise TimeoutError("source unavailable")


@pytest.mark.asyncio
async def test_enhanced_pubmed_uses_hydrated_records():
    service = EnhancedSearchService.__new__(EnhancedSearchService)
    records = await service._search_pubmed(_HydratedPubMedClient(), "query", 10)
    assert records == [{"pmid": "123", "title": "Trial", "source_database": "pubmed"}]


@pytest.mark.asyncio
async def test_enhanced_pubmed_fails_loudly():
    service = EnhancedSearchService.__new__(EnhancedSearchService)
    with pytest.raises(RuntimeError, match="PubMed retrieval failed"):
        await service._search_pubmed(_FailingPubMedClient(), "query", 10)


def test_double_zero_relative_effect_contains_no_artificial_information():
    assert calculate_effect_size("or", events1=0, total1=100, events2=0, total2=80) is None
    assert calculate_effect_size("rr", events1=0, total1=100, events2=0, total2=80) is None


def test_binary_effect_rejects_impossible_counts():
    assert calculate_effect_size("or", events1=101, total1=100, events2=1, total2=80) is None
    assert calculate_effect_size("rr", events1=-1, total1=100, events2=1, total2=80) is None


def test_random_effects_reports_reml_hksj_inference():
    result = calculate_pooled_effect(
        np.array([-0.30, -0.10, 0.05, -0.20, 0.10]),
        np.array([0.10, 0.12, 0.09, 0.15, 0.11]),
        model="random",
    )
    assert result["inference_method"] == "reml_modified_hksj"
    assert result["tau_squared"] >= 0
    assert result["ci_lower"] < result["effect"] < result["ci_upper"]


def test_pooling_rejects_non_finite_or_non_positive_inputs():
    with pytest.raises(ValueError):
        calculate_pooled_effect(np.array([0.1, np.nan]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        calculate_pooled_effect(np.array([0.1, 0.2]), np.array([0.1, 0.0]))


def test_egger_p_value_tests_intercept_not_slope():
    precision = np.arange(2.0, 12.0)
    ses = 1 / precision
    standardized = 2.0 * precision + np.array([0.2, -0.2] * 5)
    effects = standardized * ses
    slope_p = stats.linregress(precision, standardized).pvalue
    result = egger_test(effects, ses)
    assert slope_p < 1e-8
    assert result["p_value"] > 0.05
    assert "t" in result


def test_unvalidated_trim_and_fill_fails_closed():
    result = trim_and_fill(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.1, 0.1]))
    assert result["available"] is False
    assert result["adjusted_effect"] is None
    assert result["imputed_count"] is None


def test_grade_uses_zero_as_null_for_log_ratios():
    grade = GRADEAssessment.__new__(GRADEAssessment)
    assessment = grade._assess_imprecision(
        {"effect": -0.05, "ci_lower": -0.20, "ci_upper": 0.10, "null_effect": 0}
    )
    assert assessment["downgrade"] >= 1


def test_advanced_analysis_public_methods_exist():
    assert hasattr(BayesianMetaAnalysis, "fit")
    assert hasattr(OutlierDetector, "cook_distance")
    assert hasattr(OutlierDetector, "dfbetas")
    assert hasattr(OutlierDetector, "studentized_residuals")
