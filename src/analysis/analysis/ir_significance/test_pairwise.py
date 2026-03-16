import numpy as np
import pytest

from ...analysis.utils.loaders import Baselines, PerQueryEntry
from .pairwise import (
    compare_experiment_to_baseline,
    find_experiment,
    find_significant_experiments,
    format_comparison_report,
    format_significant_table,
    significant_results_to_dataframe,
)


def _make_entry(
    entry_type: str,
    per_query: dict,
    *,
    decorrelation: str | None = None,
    clustering: str | None = None,
    p: float | None = None,
    index: int | None = None,
) -> PerQueryEntry:
    raw: dict = {"type": entry_type, "per_query": per_query}
    if decorrelation is not None:
        raw["decorrelation"] = decorrelation
    if clustering is not None:
        raw["clustering"] = clustering
    if p is not None:
        raw["p"] = p
    if index is not None:
        raw["index"] = index
    return PerQueryEntry(raw)


_PQ_BASELINE = {
    "q1": {"NDCG@10": 0.3},
    "q2": {"NDCG@10": 0.5},
    "q3": {"NDCG@10": 0.4},
}

_PQ_EXPERIMENT = {
    "q1": {"NDCG@10": 0.5},
    "q2": {"NDCG@10": 0.6},
    "q3": {"NDCG@10": 0.7},
}


class TestFindExperiment:
    def test_finds_matching_experiment(self):
        # Arrange
        experiments = [
            _make_entry(
                "experiment", _PQ_EXPERIMENT,
                decorrelation="ortho", clustering="kmeans", p=0.5, index=0,
            ),
            _make_entry(
                "experiment", _PQ_EXPERIMENT,
                decorrelation="leace", clustering="hdbscan", p=0.8, index=1,
            ),
        ]

        # Act
        result = find_experiment(
            experiments, decorrelation="leace", clustering="hdbscan", p=0.8
        )

        # Assert
        assert result.decorrelation == "leace"

    def test_raises_on_no_match(self):
        # Arrange
        experiments = [
            _make_entry(
                "experiment", _PQ_EXPERIMENT,
                decorrelation="ortho", clustering="kmeans", p=0.5, index=0,
            ),
        ]

        # Act & Assert
        with pytest.raises(ValueError, match="No experiment found"):
            find_experiment(
                experiments, decorrelation="leace", clustering="hdbscan", p=0.8
            )

    def test_raises_on_duplicate_match(self):
        # Arrange
        exp = _make_entry(
            "experiment", _PQ_EXPERIMENT,
            decorrelation="ortho", clustering="kmeans", p=0.5, index=0,
        )
        experiments = [exp, exp]

        # Act & Assert
        with pytest.raises(ValueError, match="Multiple experiments"):
            find_experiment(
                experiments, decorrelation="ortho", clustering="kmeans", p=0.5
            )


class TestCompareExperimentToBaseline:
    def test_returns_expected_keys(self):
        # Arrange
        baseline = _make_entry("baseline", _PQ_BASELINE)
        experiment = _make_entry(
            "experiment", _PQ_EXPERIMENT,
            decorrelation="ortho", clustering="kmeans", p=0.5,
        )

        # Act
        result = compare_experiment_to_baseline(experiment, baseline)

        # Assert
        assert set(result.keys()) == {
            "significance", "wins", "losses", "ties",
            "baseline_mean", "experiment_mean", "metric",
        }

    def test_positive_mean_diff_when_experiment_better(self):
        # Arrange
        baseline = _make_entry("baseline", _PQ_BASELINE)
        experiment = _make_entry(
            "experiment", _PQ_EXPERIMENT,
            decorrelation="ortho", clustering="kmeans", p=0.5,
        )

        # Act
        result = compare_experiment_to_baseline(experiment, baseline)

        # Assert
        assert result["significance"]["mean_diff"] > 0

    def test_wins_losses_ties_sum_to_n(self):
        # Arrange
        baseline = _make_entry("baseline", _PQ_BASELINE)
        experiment = _make_entry(
            "experiment", _PQ_EXPERIMENT,
            decorrelation="ortho", clustering="kmeans", p=0.5,
        )

        # Act
        result = compare_experiment_to_baseline(experiment, baseline)

        # Assert
        total = result["wins"] + result["losses"] + result["ties"]
        assert total == result["significance"]["n_queries"]

    def test_custom_metric(self):
        # Arrange
        pq_base = {"q1": {"MAP@10": 0.2}, "q2": {"MAP@10": 0.4}}
        pq_exp = {"q1": {"MAP@10": 0.3}, "q2": {"MAP@10": 0.5}}
        baseline = _make_entry("baseline", pq_base)
        experiment = _make_entry(
            "experiment", pq_exp,
            decorrelation="ortho", clustering="kmeans", p=0.5,
        )

        # Act
        result = compare_experiment_to_baseline(experiment, baseline, metric="MAP@10")

        # Assert
        assert result["metric"] == "MAP@10"
        assert result["significance"]["mean_diff"] == pytest.approx(0.1)


class TestFindSignificantExperiments:
    @staticmethod
    def _make_many_queries(
        base_value: float, offset: float, n: int = 50, seed: int = 42,
    ) -> dict[str, dict[str, float]]:
        """Create per-query data with n queries and independent noise."""
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 0.15, n)
        return {
            f"q{i}": {"NDCG@10": base_value + offset + noise[i]}
            for i in range(n)
        }

    def test_returns_only_significant(self):
        # Arrange — different seeds so noise is independent across systems
        baseline_pq = self._make_many_queries(0.5, 0.0, seed=10)
        good_pq = self._make_many_queries(0.5, 0.1, seed=20)
        bad_pq = self._make_many_queries(0.5, 0.001, seed=30)

        baselines = Baselines(flat=_make_entry("baseline", baseline_pq))
        experiments = [
            _make_entry(
                "experiment", good_pq,
                decorrelation="good", clustering="km", p=0.5, index=0,
            ),
            _make_entry(
                "experiment", bad_pq,
                decorrelation="bad", clustering="km", p=0.5, index=1,
            ),
        ]

        # Act
        results = find_significant_experiments(
            experiments, baselines, significance_level=0.05
        )

        # Assert
        assert len(results) == 1
        assert results[0]["decorrelation"] == "good"

    def test_sorted_by_cohens_d_descending(self):
        # Arrange — n=200 so even the smaller effect is detectable
        baseline_pq = self._make_many_queries(0.5, 0.0, n=200, seed=10)
        small_pq = self._make_many_queries(0.5, 0.05, n=200, seed=20)
        large_pq = self._make_many_queries(0.5, 0.15, n=200, seed=30)

        baselines = Baselines(flat=_make_entry("baseline", baseline_pq))
        experiments = [
            _make_entry(
                "experiment", small_pq,
                decorrelation="small", clustering="km", p=0.5, index=0,
            ),
            _make_entry(
                "experiment", large_pq,
                decorrelation="large", clustering="km", p=0.5, index=1,
            ),
        ]

        # Act
        results = find_significant_experiments(
            experiments, baselines, significance_level=0.05
        )

        # Assert
        assert len(results) == 2
        assert results[0]["decorrelation"] == "large"
        assert results[1]["decorrelation"] == "small"

    def test_empty_when_none_significant(self):
        # Arrange
        baselines = Baselines(flat=_make_entry("baseline", _PQ_BASELINE))
        experiment = _make_entry(
            "experiment", _PQ_BASELINE,  # identical to baseline
            decorrelation="same", clustering="km", p=0.5, index=0,
        )

        # Act
        results = find_significant_experiments(
            [experiment], baselines, significance_level=0.05
        )

        # Assert
        assert results == []

    def test_includes_config_fields(self):
        # Arrange
        baseline_pq = self._make_many_queries(0.5, 0.0, seed=10)
        exp_pq = self._make_many_queries(0.5, 0.1, seed=20)

        baselines = Baselines(flat=_make_entry("baseline", baseline_pq))
        experiments = [
            _make_entry(
                "experiment", exp_pq,
                decorrelation="ortho", clustering="hdbscan", p=0.8, index=0,
            ),
        ]

        # Act
        results = find_significant_experiments(experiments, baselines)

        # Assert
        assert len(results) == 1
        assert results[0]["decorrelation"] == "ortho"
        assert results[0]["clustering"] == "hdbscan"
        assert results[0]["p"] == 0.8
        assert "significance" in results[0]

    def test_direction_improvement_excludes_degradations(self):
        # Arrange — "better" improves, "worse" degrades
        baseline_pq = self._make_many_queries(0.5, 0.0, seed=10)
        better_pq = self._make_many_queries(0.5, 0.1, seed=20)
        worse_pq = self._make_many_queries(0.5, -0.1, seed=30)

        baselines = Baselines(flat=_make_entry("baseline", baseline_pq))
        experiments = [
            _make_entry(
                "experiment", better_pq,
                decorrelation="better", clustering="km", p=0.5, index=0,
            ),
            _make_entry(
                "experiment", worse_pq,
                decorrelation="worse", clustering="km", p=0.5, index=1,
            ),
        ]

        # Act
        results = find_significant_experiments(
            experiments, baselines, significance_level=0.05,
            direction="improvement",
        )

        # Assert
        assert len(results) == 1
        assert results[0]["decorrelation"] == "better"

    def test_direction_degradation_excludes_improvements(self):
        # Arrange
        baseline_pq = self._make_many_queries(0.5, 0.0, seed=10)
        better_pq = self._make_many_queries(0.5, 0.1, seed=20)
        worse_pq = self._make_many_queries(0.5, -0.1, seed=30)

        baselines = Baselines(flat=_make_entry("baseline", baseline_pq))
        experiments = [
            _make_entry(
                "experiment", better_pq,
                decorrelation="better", clustering="km", p=0.5, index=0,
            ),
            _make_entry(
                "experiment", worse_pq,
                decorrelation="worse", clustering="km", p=0.5, index=1,
            ),
        ]

        # Act
        results = find_significant_experiments(
            experiments, baselines, significance_level=0.05,
            direction="degradation",
        )

        # Assert
        assert len(results) == 1
        assert results[0]["decorrelation"] == "worse"


class TestFormatSignificantTable:
    def test_contains_header_and_counts(self):
        # Arrange
        results = [
            {
                "decorrelation": "ortho",
                "clustering": "kmeans",
                "p": 0.5,
                "significance": {
                    "mean_diff": 0.05,
                    "ci_95": (0.02, 0.08),
                    "cohens_d": 0.3,
                    "p_value": 0.001,
                    "n_queries": 100,
                },
                "wins": 60,
                "losses": 30,
                "ties": 10,
                "baseline_mean": 0.5,
                "experiment_mean": 0.55,
                "metric": "NDCG@10",
            }
        ]

        # Act
        table = format_significant_table(
            results, metric="NDCG@10", significance_level=0.05,
            total_experiments=10,
        )

        # Assert
        assert "SIGNIFICANT EXPERIMENTS" in table
        assert "1 / 10" in table
        assert "ortho" in table

    def test_empty_results_message(self):
        # Arrange & Act
        table = format_significant_table(
            [], metric="NDCG@10", significance_level=0.05,
            total_experiments=50,
        )

        # Assert
        assert "0 / 50" in table
        assert "No experiments reached significance" in table


class TestSignificantResultsToDataframe:
    def test_columns(self):
        # Arrange
        results = [
            {
                "decorrelation": "ortho",
                "clustering": "kmeans",
                "p": 0.5,
                "significance": {
                    "mean_diff": 0.05,
                    "ci_95": (0.02, 0.08),
                    "cohens_d": 0.3,
                    "p_value": 0.001,
                    "n_queries": 100,
                },
                "wins": 60,
                "losses": 30,
                "ties": 10,
                "baseline_mean": 0.5,
                "experiment_mean": 0.55,
                "metric": "NDCG@10",
            }
        ]

        # Act
        df = significant_results_to_dataframe(results)

        # Assert
        assert list(df.columns) == [
            "Decorrelation", "Clustering", "p",
            "Mean diff", "Cohen's d", "p-value", "Sig", "W/L/T",
        ]
        assert len(df) == 1
        assert df.iloc[0]["Decorrelation"] == "ortho"
        assert df.iloc[0]["W/L/T"] == "60/30/10"

    def test_empty_results(self):
        # Arrange & Act
        df = significant_results_to_dataframe([])

        # Assert
        assert len(df) == 0


class TestFormatComparisonReport:
    def test_contains_key_sections(self):
        # Arrange
        baseline = _make_entry("baseline", _PQ_BASELINE)
        experiment = _make_entry(
            "experiment", _PQ_EXPERIMENT,
            decorrelation="ortho", clustering="kmeans", p=0.5,
        )
        comparison = compare_experiment_to_baseline(experiment, baseline)

        # Act
        report = format_comparison_report(
            comparison, decorrelation="ortho", clustering="kmeans", p=0.5,
        )

        # Assert
        assert "SIGNIFICANCE TEST" in report
        assert "Cohen's d" in report
        assert "p-value" in report
        assert "Wins / Losses / Ties" in report
        assert "ortho" in report
        assert "kmeans" in report
