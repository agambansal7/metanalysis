"""
Tests for meta-analysis functionality.
"""

import pytest
import numpy as np

from app.utils.statistics import (
    calculate_effect_size,
    calculate_pooled_effect,
    calculate_heterogeneity,
    egger_test,
    leave_one_out,
    trim_and_fill,
    convert_or_to_rr,
    convert_smd_to_or,
    nnt_from_rr,
)
from app.services.meta_analyzer import MetaAnalyzer


class TestEffectSizeCalculations:
    """Tests for effect size calculations."""

    def test_calculate_smd_basic(self):
        """Test SMD calculation with basic inputs."""
        result = calculate_effect_size(
            'smd',
            mean1=10.0,
            sd1=2.0,
            n1=50,
            mean2=8.0,
            sd2=2.0,
            n2=50,
        )

        assert result is not None
        assert 'effect' in result
        assert 'se' in result
        # SMD should be approximately 1.0 (2/2 = 1, with Hedges correction slightly less)
        assert 0.9 < result['effect'] < 1.1

    def test_calculate_smd_handles_zero_sd(self):
        """Test SMD calculation handles zero SD."""
        result = calculate_effect_size(
            'smd',
            mean1=10.0,
            sd1=0.0,
            n1=50,
            mean2=8.0,
            sd2=0.0,
            n2=50,
        )

        assert result is None

    def test_calculate_md_basic(self):
        """Test MD calculation."""
        result = calculate_effect_size(
            'md',
            mean1=10.0,
            sd1=2.0,
            n1=50,
            mean2=8.0,
            sd2=2.0,
            n2=50,
        )

        assert result is not None
        assert abs(result['effect'] - 2.0) < 0.01

    def test_calculate_or_basic(self):
        """Test OR calculation from 2x2 table."""
        result = calculate_effect_size(
            'or',
            events1=20,
            total1=100,
            events2=40,
            total2=100,
        )

        assert result is not None
        # log(OR) should be negative (intervention has fewer events)
        assert result['effect'] < 0

    def test_calculate_or_handles_zero_events(self):
        """Test OR calculation handles zero events with continuity correction."""
        result = calculate_effect_size(
            'or',
            events1=0,
            total1=100,
            events2=10,
            total2=100,
        )

        assert result is not None
        # Should apply 0.5 continuity correction

    def test_calculate_rr_basic(self):
        """Test RR calculation."""
        result = calculate_effect_size(
            'rr',
            events1=10,
            total1=100,
            events2=20,
            total2=100,
        )

        assert result is not None
        # log(RR) should be log(0.5) ≈ -0.69
        assert abs(result['effect'] - np.log(0.5)) < 0.1

    def test_calculate_hr_from_reported(self):
        """Test HR calculation from reported values."""
        result = calculate_effect_size(
            'hr',
            hr_value=0.75,
            ci_lower=0.60,
            ci_upper=0.95,
        )

        assert result is not None
        assert abs(result['effect'] - np.log(0.75)) < 0.01


class TestPooledEffect:
    """Tests for pooled effect calculation."""

    def test_fixed_effects_pooled_effect(self):
        """Test fixed effects pooled effect calculation."""
        effects = np.array([0.5, 0.3, 0.7, 0.4])
        ses = np.array([0.1, 0.15, 0.12, 0.1])

        result = calculate_pooled_effect(effects, ses, model="fixed")

        assert 'effect' in result
        assert 'se' in result
        assert 'ci_lower' in result
        assert 'ci_upper' in result
        assert 'p_value' in result
        assert 'weights' in result

        # Pooled effect should be between min and max of individual effects
        assert min(effects) <= result['effect'] <= max(effects)

    def test_random_effects_pooled_effect(self):
        """Test random effects pooled effect calculation."""
        effects = np.array([0.5, 0.3, 0.7, 0.4])
        ses = np.array([0.1, 0.15, 0.12, 0.1])

        result = calculate_pooled_effect(effects, ses, model="random")

        assert 'effect' in result
        # Random effects SE should generally be larger than fixed
        fixed_result = calculate_pooled_effect(effects, ses, model="fixed")
        assert result['se'] >= fixed_result['se'] * 0.9  # Allow some tolerance

    def test_pooled_effect_confidence_interval(self):
        """Test CI calculation."""
        effects = np.array([1.0, 1.0, 1.0])
        ses = np.array([0.1, 0.1, 0.1])

        result = calculate_pooled_effect(effects, ses, model="fixed")

        # CI should be symmetric around effect
        ci_width = result['ci_upper'] - result['ci_lower']
        expected_width = 2 * 1.96 * result['se']
        assert abs(ci_width - expected_width) < 0.01


class TestHeterogeneity:
    """Tests for heterogeneity calculations."""

    def test_calculate_heterogeneity_homogeneous(self):
        """Test heterogeneity with homogeneous studies."""
        # All studies have same effect
        effects = np.array([0.5, 0.5, 0.5, 0.5])
        ses = np.array([0.1, 0.1, 0.1, 0.1])

        result = calculate_heterogeneity(effects, ses)

        assert result['i_squared'] < 10  # Should be very low

    def test_calculate_heterogeneity_heterogeneous(self):
        """Test heterogeneity with heterogeneous studies."""
        # Studies have very different effects
        effects = np.array([0.1, 0.5, 0.9, 1.3])
        ses = np.array([0.1, 0.1, 0.1, 0.1])

        result = calculate_heterogeneity(effects, ses)

        assert result['i_squared'] > 50  # Should be high

    def test_calculate_heterogeneity_returns_all_metrics(self):
        """Test heterogeneity returns all required metrics."""
        effects = np.array([0.5, 0.3, 0.7])
        ses = np.array([0.1, 0.15, 0.12])

        result = calculate_heterogeneity(effects, ses)

        assert 'q' in result
        assert 'q_p_value' in result
        assert 'i_squared' in result
        assert 'tau_squared' in result


class TestPublicationBias:
    """Tests for publication bias methods."""

    def test_egger_test_returns_statistics(self):
        """Test Egger's test returns required statistics."""
        effects = np.array([0.5, 0.3, 0.7, 0.4, 0.6])
        ses = np.array([0.1, 0.15, 0.12, 0.1, 0.08])

        result = egger_test(effects, ses)

        assert 'intercept' in result
        assert 'slope' in result
        assert 'p_value' in result

    def test_trim_and_fill_returns_adjusted_effect(self):
        """Test trim and fill returns adjusted effect."""
        effects = np.array([0.5, 0.3, 0.7, 0.4, 0.6])
        ses = np.array([0.1, 0.15, 0.12, 0.1, 0.08])

        result = trim_and_fill(effects, ses)

        assert 'adjusted_effect' in result
        assert 'imputed_count' in result
        assert 'original_effect' in result


class TestSensitivityAnalysis:
    """Tests for sensitivity analysis."""

    def test_leave_one_out_returns_correct_number(self):
        """Test leave-one-out returns result for each study."""
        effects = np.array([0.5, 0.3, 0.7, 0.4])
        ses = np.array([0.1, 0.15, 0.12, 0.1])

        results = leave_one_out(effects, ses)

        assert len(results) == len(effects)

    def test_leave_one_out_excludes_each_study(self):
        """Test leave-one-out properly excludes each study."""
        effects = np.array([0.5, 0.3, 0.7])
        ses = np.array([0.1, 0.15, 0.12])

        results = leave_one_out(effects, ses)

        for i, result in enumerate(results):
            assert result['excluded_index'] == i
            assert 'pooled_effect' in result


class TestConversions:
    """Tests for effect size conversions."""

    def test_convert_or_to_rr(self):
        """Test OR to RR conversion."""
        # With 10% baseline risk, OR of 2 should give RR of approximately 1.82
        rr = convert_or_to_rr(2.0, 0.1)
        assert 1.7 < rr < 1.9

    def test_convert_smd_to_or(self):
        """Test SMD to log(OR) conversion."""
        # SMD of 0 should give log(OR) of 0
        log_or = convert_smd_to_or(0.0)
        assert abs(log_or) < 0.001

        # Positive SMD should give positive log(OR)
        log_or = convert_smd_to_or(0.5)
        assert log_or > 0

    def test_nnt_from_rr(self):
        """Test NNT calculation from RR."""
        # RR of 0.5 with 20% baseline risk
        # ARR = 0.2 * (1 - 0.5) = 0.1
        # NNT = 1/0.1 = 10
        nnt = nnt_from_rr(0.5, 0.2)
        assert abs(nnt - 10) < 0.1


class TestMetaAnalyzer:
    """Tests for MetaAnalyzer service."""

    @pytest.fixture
    def analyzer(self):
        return MetaAnalyzer()

    def test_run_meta_analysis_requires_minimum_studies(self, analyzer):
        """Test meta-analysis requires at least 2 studies."""
        studies = [
            {
                "id": 1,
                "first_author": "Smith",
                "year": 2020,
                "outcomes": [
                    {
                        "name": "outcome1",
                        "result_type": "continuous",
                        "intervention_mean": 10,
                        "intervention_sd": 2,
                        "intervention_n": 50,
                        "control_mean": 12,
                        "control_sd": 2,
                        "control_n": 50,
                    }
                ],
            }
        ]

        result = analyzer.run_meta_analysis(studies, "outcome1", "SMD", "random")

        assert "error" in result

    def test_run_meta_analysis_returns_complete_results(self, analyzer):
        """Test meta-analysis returns complete results."""
        studies = [
            {
                "id": 1,
                "first_author": "Smith",
                "year": 2020,
                "outcomes": [
                    {
                        "name": "outcome1",
                        "result_type": "continuous",
                        "intervention_mean": 10,
                        "intervention_sd": 2,
                        "intervention_n": 50,
                        "control_mean": 12,
                        "control_sd": 2,
                        "control_n": 50,
                    }
                ],
            },
            {
                "id": 2,
                "first_author": "Jones",
                "year": 2021,
                "outcomes": [
                    {
                        "name": "outcome1",
                        "result_type": "continuous",
                        "intervention_mean": 11,
                        "intervention_sd": 2.5,
                        "intervention_n": 60,
                        "control_mean": 13,
                        "control_sd": 2.5,
                        "control_n": 60,
                    }
                ],
            },
        ]

        result = analyzer.run_meta_analysis(studies, "outcome1", "SMD", "random")

        assert "pooled_effect" in result
        assert "pooled_effect_ci_lower" in result
        assert "pooled_effect_ci_upper" in result
        assert "i_squared" in result
        assert "study_results" in result
        assert len(result["study_results"]) == 2

    def test_get_outcome_summary(self, analyzer):
        """Test outcome summary generation."""
        studies = [
            {
                "id": 1,
                "outcomes": [
                    {"name": "mortality", "result_type": "binary"},
                    {"name": "hospitalization", "result_type": "binary"},
                ],
            },
            {
                "id": 2,
                "outcomes": [
                    {"name": "mortality", "result_type": "binary"},
                ],
            },
        ]

        summary = analyzer.get_outcome_summary(studies)

        # Should have 2 unique outcomes
        assert len(summary) == 2

        # Mortality should appear in 2 studies
        mortality = next(s for s in summary if s["name"] == "mortality")
        assert mortality["count"] == 2
