import json
import tempfile

import numpy as np
import pytest

from .loaders import Baselines, PerQueryEntry, load_per_query


def _make_baseline(per_query: dict) -> str:
    return json.dumps({"type": "baseline", "per_query": per_query})


def _make_experiment(
    per_query: dict,
    *,
    index: int = 0,
    decorrelation: str = "ortho",
    clustering: str = "kmeans",
    p: float = 0.5,
) -> str:
    return json.dumps(
        {
            "type": "experiment",
            "index": index,
            "decorrelation": decorrelation,
            "clustering": clustering,
            "p": p,
            "per_query": per_query,
        }
    )


_SAMPLE_PQ = {
    "q1": {"NDCG@10": 0.5, "MAP@10": 0.3},
    "q2": {"NDCG@10": 0.8, "MAP@10": 0.6},
}


class TestPerQueryEntry:
    def test_scores_array_sorted_by_qid(self):
        # Arrange
        pq = {"z_query": {"NDCG@10": 0.1}, "a_query": {"NDCG@10": 0.9}}
        entry = PerQueryEntry({"type": "baseline", "per_query": pq})

        # Act
        arr = entry.scores_array("NDCG@10")

        # Assert
        np.testing.assert_array_equal(arr, [0.9, 0.1])  # a_query, z_query

    def test_baseline_entry_fields(self):
        # Arrange
        raw = {"type": "baseline", "per_query": _SAMPLE_PQ}

        # Act
        entry = PerQueryEntry(raw)

        # Assert
        assert entry.entry_type == "baseline"
        assert entry.decorrelation is None
        assert entry.p is None

    def test_experiment_entry_fields(self):
        # Arrange
        raw = {
            "type": "experiment",
            "index": 3,
            "decorrelation": "leace",
            "clustering": "hdbscan",
            "p": 0.7,
            "per_query": _SAMPLE_PQ,
        }

        # Act
        entry = PerQueryEntry(raw)

        # Assert
        assert entry.entry_type == "experiment"
        assert entry.decorrelation == "leace"
        assert entry.clustering == "hdbscan"
        assert entry.p == 0.7
        assert entry.index == 3


class TestLoadPerQuery:
    def test_loads_baseline_and_experiments(self):
        # Arrange
        lines = [
            _make_baseline(_SAMPLE_PQ),
            _make_experiment(_SAMPLE_PQ, index=0, p=0.2),
            _make_experiment(_SAMPLE_PQ, index=1, p=0.8),
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n".join(lines) + "\n")
            path = f.name

        # Act
        baselines, experiments = load_per_query(path)

        # Assert
        assert baselines.flat.entry_type == "baseline"
        assert len(baselines.whitening) == 0
        assert len(baselines.cluster_isotropy) == 0
        assert len(experiments) == 2
        assert experiments[0].p == 0.2
        assert experiments[1].p == 0.8

    def test_raises_on_missing_baseline(self):
        # Arrange
        lines = [_make_experiment(_SAMPLE_PQ)]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n".join(lines) + "\n")
            path = f.name

        # Act & Assert
        with pytest.raises(ValueError, match="No baseline"):
            load_per_query(path)

    def test_skips_blank_lines(self):
        # Arrange
        lines = [_make_baseline(_SAMPLE_PQ), "", _make_experiment(_SAMPLE_PQ)]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n".join(lines) + "\n")
            path = f.name

        # Act
        baselines, experiments = load_per_query(path)

        # Assert
        assert baselines.flat is not None
        assert len(experiments) == 1

    def test_loads_whitening_baselines(self):
        # Arrange
        whitening_line = json.dumps(
            {
                "type": "whitening_baseline",
                "k_ratio": 0.5,
                "per_query": _SAMPLE_PQ,
            }
        )
        lines = [
            _make_baseline(_SAMPLE_PQ),
            whitening_line,
            _make_experiment(_SAMPLE_PQ, index=0, p=0.4),
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n".join(lines) + "\n")
            path = f.name

        # Act
        baselines, experiments = load_per_query(path)

        # Assert
        assert baselines.flat.entry_type == "baseline"
        assert len(baselines.whitening) == 1
        assert baselines.whitening[0].entry_type == "whitening_baseline"
        assert len(experiments) == 1

    def test_whitening_entry_has_k_ratio(self):
        # Arrange
        raw = {
            "type": "whitening_baseline",
            "k_ratio": 0.75,
            "per_query": _SAMPLE_PQ,
        }

        # Act
        entry = PerQueryEntry(raw)

        # Assert
        assert entry.k_ratio == 0.75
        assert entry.entry_type == "whitening_baseline"

    def test_loads_cluster_isotropy_baselines(self):
        # Arrange
        ci_line = json.dumps(
            {
                "type": "cluster_isotropy_baseline",
                "n_clusters": 14,
                "n_pc": 3,
                "per_query": _SAMPLE_PQ,
            }
        )
        lines = [
            _make_baseline(_SAMPLE_PQ),
            ci_line,
            _make_experiment(_SAMPLE_PQ, index=0, p=0.4),
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write("\n".join(lines) + "\n")
            path = f.name

        # Act
        baselines, experiments = load_per_query(path)

        # Assert
        assert len(baselines.cluster_isotropy) == 1
        assert baselines.cluster_isotropy[0].n_clusters == 14
        assert baselines.cluster_isotropy[0].n_pc == 3
        assert len(experiments) == 1

    def test_cluster_isotropy_entry_fields(self):
        # Arrange
        raw = {
            "type": "cluster_isotropy_baseline",
            "n_clusters": 20,
            "n_pc": 5,
            "per_query": _SAMPLE_PQ,
        }

        # Act
        entry = PerQueryEntry(raw)

        # Assert
        assert entry.entry_type == "cluster_isotropy_baseline"
        assert entry.n_clusters == 20
        assert entry.n_pc == 5
