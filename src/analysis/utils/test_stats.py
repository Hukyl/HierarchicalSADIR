import numpy as np
import pytest
from scipy.stats import ttest_rel

from .stats import PairedSignificanceReport, cohens_d, paired_significance_report


class TestCohensD:
    def test_identical_scores_returns_zero(self):
        # Arrange
        scores = np.array([0.5, 0.6, 0.7, 0.8])

        # Act
        d = cohens_d(scores, scores)

        # Assert
        assert d == 0.0

    def test_positive_when_a_greater_than_b(self):
        # Arrange
        scores_a = np.array([0.5, 0.6, 0.7, 0.8])
        scores_b = np.array([0.3, 0.4, 0.5, 0.6])

        # Act
        d = cohens_d(scores_a, scores_b)

        # Assert
        assert d > 0.0

    def test_negative_when_a_less_than_b(self):
        # Arrange
        scores_a = np.array([0.3, 0.4, 0.5, 0.6])
        scores_b = np.array([0.5, 0.6, 0.7, 0.8])

        # Act
        d = cohens_d(scores_a, scores_b)

        # Assert
        assert d < 0.0

    def test_known_value(self):
        # Arrange
        # Constant difference of 0.2, std of diff = 0, but let's use
        # a case with known answer: diff = [1, 0], mean=0.5, std=sqrt(0.5)
        scores_a = np.array([1.0, 0.5])
        scores_b = np.array([0.0, 0.5])
        # diff = [1.0, 0.0], mean = 0.5, std(ddof=1) = sqrt(0.5)
        expected_d = 0.5 / np.sqrt(0.5)

        # Act
        d = cohens_d(scores_a, scores_b)

        # Assert
        assert pytest.approx(d, rel=1e-10) == expected_d


class TestPairedSignificanceReport:
    def test_returns_typed_dict_keys(self):
        # Arrange
        scores_a = np.array([0.5, 0.6, 0.7, 0.8])
        scores_b = np.array([0.3, 0.4, 0.5, 0.6])

        # Act
        report = paired_significance_report(scores_a, scores_b)

        # Assert
        assert set(report.keys()) == {
            "mean_diff",
            "ci_95",
            "cohens_d",
            "p_value",
            "n_queries",
        }

    def test_identical_scores_not_significant(self):
        # Arrange
        rng = np.random.default_rng(42)
        scores = rng.random(100)

        # Act
        report = paired_significance_report(scores, scores)

        # Assert
        assert report["mean_diff"] == 0.0
        assert report["p_value"] == pytest.approx(1.0)
        assert report["n_queries"] == 100

    def test_significant_difference(self):
        # Arrange
        rng = np.random.default_rng(42)
        scores_baseline = rng.random(200)
        scores_experiment = scores_baseline + 0.1  # constant improvement

        # Act
        report = paired_significance_report(scores_experiment, scores_baseline)

        # Assert
        assert report["mean_diff"] == pytest.approx(0.1, abs=1e-10)
        assert report["p_value"] < 0.001
        assert report["cohens_d"] > 0.0

    def test_ci_contains_mean_diff(self):
        # Arrange
        rng = np.random.default_rng(42)
        scores_a = rng.random(50)
        scores_b = rng.random(50)

        # Act
        report = paired_significance_report(scores_a, scores_b)

        # Assert
        lo, hi = report["ci_95"]
        assert lo <= report["mean_diff"] <= hi

    def test_p_value_matches_scipy(self):
        # Arrange
        rng = np.random.default_rng(123)
        scores_a = rng.random(80)
        scores_b = rng.random(80)
        _, expected_p = ttest_rel(scores_a, scores_b)

        # Act
        report = paired_significance_report(scores_a, scores_b)

        # Assert
        assert report["p_value"] == pytest.approx(expected_p, rel=1e-10)

    def test_mismatched_lengths_raises(self):
        # Arrange
        scores_a = np.array([0.5, 0.6])
        scores_b = np.array([0.3, 0.4, 0.5])

        # Act & Assert
        with pytest.raises(ValueError, match="same length"):
            paired_significance_report(scores_a, scores_b)

    def test_n_queries_is_correct(self):
        # Arrange
        n = 73
        scores_a = np.ones(n)
        scores_b = np.zeros(n)

        # Act
        report = paired_significance_report(scores_a, scores_b)

        # Assert
        assert report["n_queries"] == n
