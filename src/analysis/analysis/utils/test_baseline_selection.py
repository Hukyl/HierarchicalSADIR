from .baseline_selection import select_aggregate_baseline, select_per_query_baseline
from .loaders import Baselines, PerQueryEntry


_SAMPLE_PQ = {
    "q1": {"NDCG@10": 0.5, "MAP@10": 0.3},
    "q2": {"NDCG@10": 0.8, "MAP@10": 0.6},
}


def _entry(
    entry_type: str,
    k_ratio: float | None = None,
    n_clusters: int | None = None,
    n_pc: int | None = None,
) -> PerQueryEntry:
    raw: dict = {"type": entry_type, "per_query": _SAMPLE_PQ}
    if k_ratio is not None:
        raw["k_ratio"] = k_ratio
    if n_clusters is not None:
        raw["n_clusters"] = n_clusters
    if n_pc is not None:
        raw["n_pc"] = n_pc
    return PerQueryEntry(raw)


def _baselines(
    *,
    whitening: list[PerQueryEntry] | None = None,
    cluster_isotropy: list[PerQueryEntry] | None = None,
) -> Baselines:
    return Baselines(
        flat=_entry("baseline"),
        whitening=whitening or [],
        cluster_isotropy=cluster_isotropy or [],
    )


class TestSelectPerQueryBaseline:
    def test_non_whitening_returns_flat(self):
        # Arrange
        baselines = _baselines(
            whitening=[_entry("whitening_baseline", k_ratio=1.0)]
        )

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition", "hdbscan_min_cluster_size=10", baselines
        )

        # Assert
        assert result is baselines.flat

    def test_pca_whitening_exact_k_ratio_match(self):
        # Arrange
        wb_025 = _entry("whitening_baseline", k_ratio=0.25)
        wb_100 = _entry("whitening_baseline", k_ratio=1.0)
        baselines = _baselines(whitening=[wb_025, wb_100])

        # Act
        result = select_per_query_baseline(
            "pca_whitening_k_ratio=0.25",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is wb_025

    def test_pca_whitening_full_rank_match(self):
        # Arrange
        wb_100 = _entry("whitening_baseline", k_ratio=1.0)
        baselines = _baselines(whitening=[wb_100])

        # Act
        result = select_per_query_baseline(
            "pca_whitening_k_ratio=1.0",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is wb_100

    def test_mahalanobis_robust_uses_full_rank_whitening(self):
        # Arrange
        wb_050 = _entry("whitening_baseline", k_ratio=0.5)
        wb_100 = _entry("whitening_baseline", k_ratio=1.0)
        baselines = _baselines(whitening=[wb_050, wb_100])

        # Act
        result = select_per_query_baseline(
            "mahalanobis_robust_contamination=0.1_n_iterations=100",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is wb_100

    def test_mahalanobis_residual_uses_full_rank_whitening(self):
        # Arrange
        wb_100 = _entry("whitening_baseline", k_ratio=1.0)
        baselines = _baselines(whitening=[wb_100])

        # Act
        result = select_per_query_baseline(
            "mahalanobis_residual_alpha=0.3",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is wb_100

    def test_empty_whitening_baselines_falls_back_to_flat(self):
        # Arrange
        baselines = _baselines()

        # Act
        result = select_per_query_baseline(
            "pca_whitening_k_ratio=0.5",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is baselines.flat

    def test_closest_k_ratio_when_no_exact_match(self):
        # Arrange
        wb_025 = _entry("whitening_baseline", k_ratio=0.25)
        wb_075 = _entry("whitening_baseline", k_ratio=0.75)
        baselines = _baselines(whitening=[wb_025, wb_075])

        # Act
        result = select_per_query_baseline(
            "pca_whitening_k_ratio=0.5",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert — both are equidistant; min picks first
        assert result in (wb_025, wb_075)

    def test_leace_returns_flat(self):
        # Arrange
        baselines = _baselines(
            whitening=[_entry("whitening_baseline", k_ratio=1.0)]
        )

        # Act
        result = select_per_query_baseline(
            "leace_concept_type=dot_product_whiten=True",
            "hdbscan_min_cluster_size=10",
            baselines,
        )

        # Assert
        assert result is baselines.flat

    def test_kmeans_experiment_uses_cluster_isotropy(self):
        # Arrange
        ci = _entry("cluster_isotropy_baseline", n_clusters=14, n_pc=3)
        baselines = _baselines(cluster_isotropy=[ci])

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is ci

    def test_kmeans_experiment_matches_n_clusters(self):
        # Arrange
        ci_10 = _entry("cluster_isotropy_baseline", n_clusters=10, n_pc=3)
        ci_14 = _entry("cluster_isotropy_baseline", n_clusters=14, n_pc=3)
        baselines = _baselines(cluster_isotropy=[ci_10, ci_14])

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is ci_14

    def test_kmeans_experiment_closest_n_clusters(self):
        # Arrange
        ci_10 = _entry("cluster_isotropy_baseline", n_clusters=10, n_pc=3)
        ci_20 = _entry("cluster_isotropy_baseline", n_clusters=20, n_pc=3)
        baselines = _baselines(cluster_isotropy=[ci_10, ci_20])

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert — 14 is closer to 10 than 20
        assert result is ci_10

    def test_hdbscan_experiment_ignores_cluster_isotropy(self):
        # Arrange
        ci = _entry("cluster_isotropy_baseline", n_clusters=14, n_pc=3)
        baselines = _baselines(cluster_isotropy=[ci])

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "pca_hdbscan_n_components=64_min_cluster_size=10",
            baselines,
        )

        # Assert
        assert result is baselines.flat

    def test_whitening_takes_priority_over_cluster_isotropy(self):
        # Arrange
        wb_100 = _entry("whitening_baseline", k_ratio=1.0)
        ci = _entry("cluster_isotropy_baseline", n_clusters=14, n_pc=3)
        baselines = _baselines(whitening=[wb_100], cluster_isotropy=[ci])

        # Act
        result = select_per_query_baseline(
            "pca_whitening_k_ratio=1.0",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert — whitening-family takes priority
        assert result is wb_100

    def test_no_cluster_isotropy_falls_back_to_flat(self):
        # Arrange
        baselines = _baselines()

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is baselines.flat

    def test_pca_kmeans_uses_cluster_isotropy(self):
        # Arrange
        ci = _entry("cluster_isotropy_baseline", n_clusters=14, n_pc=3)
        baselines = _baselines(cluster_isotropy=[ci])

        # Act
        result = select_per_query_baseline(
            "orthogonal_decomposition",
            "pca_kmeans_n_components=64_n_clusters=14_n_init=50_random_state=42",
            baselines,
        )

        # Assert
        assert result is ci


class TestSelectAggregateBaseline:
    def test_non_whitening_returns_flat(self):
        # Arrange
        flat = {"NDCG@10": 0.4}
        whitening = [{"k_ratio": 1.0, "ir_metrics": {"NDCG@10": 0.5}}]

        # Act
        result = select_aggregate_baseline(
            "rlace_rank=1", "hdbscan_min_cluster_size=10", flat, whitening
        )

        # Assert
        assert result is flat

    def test_whitening_returns_matching_ir_metrics(self):
        # Arrange
        flat = {"NDCG@10": 0.4}
        whitening = [
            {"k_ratio": 0.25, "ir_metrics": {"NDCG@10": 0.42}},
            {"k_ratio": 1.0, "ir_metrics": {"NDCG@10": 0.45}},
        ]

        # Act
        result = select_aggregate_baseline(
            "pca_whitening_k_ratio=0.25",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            flat,
            whitening,
        )

        # Assert
        assert result == {"NDCG@10": 0.42}

    def test_mahalanobis_residual_returns_full_rank(self):
        # Arrange
        flat = {"NDCG@10": 0.4}
        whitening = [
            {"k_ratio": 0.5, "ir_metrics": {"NDCG@10": 0.42}},
            {"k_ratio": 1.0, "ir_metrics": {"NDCG@10": 0.45}},
        ]

        # Act
        result = select_aggregate_baseline(
            "mahalanobis_residual_alpha=0.3",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            flat,
            whitening,
        )

        # Assert
        assert result == {"NDCG@10": 0.45}

    def test_empty_whitening_falls_back_to_flat(self):
        # Arrange
        flat = {"NDCG@10": 0.4}

        # Act
        result = select_aggregate_baseline(
            "pca_whitening_k_ratio=0.5",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            flat,
            [],
        )

        # Assert
        assert result is flat

    def test_kmeans_uses_cluster_isotropy(self):
        # Arrange
        flat = {"NDCG@10": 0.4}
        ci = [{"n_clusters": 14, "ir_metrics": {"NDCG@10": 0.43}}]

        # Act
        result = select_aggregate_baseline(
            "orthogonal_decomposition",
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            flat,
            [],
            cluster_isotropy_baselines=ci,
        )

        # Assert
        assert result == {"NDCG@10": 0.43}

    def test_hdbscan_ignores_cluster_isotropy(self):
        # Arrange
        flat = {"NDCG@10": 0.4}
        ci = [{"n_clusters": 14, "ir_metrics": {"NDCG@10": 0.43}}]

        # Act
        result = select_aggregate_baseline(
            "orthogonal_decomposition",
            "pca_hdbscan_n_components=64_min_cluster_size=10",
            flat,
            [],
            cluster_isotropy_baselines=ci,
        )

        # Assert
        assert result is flat
