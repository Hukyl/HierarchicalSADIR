import pytest

from .baseline import (
    WHITENING_BASELINE_RULES,
    CLUSTER_ISOTROPY_BASELINE_RULES,
    resolve_whitening_k_ratio,
    uses_cluster_isotropy_baseline,
    uses_whitening_baseline,
)
from .clustering_composites import KMeansClusteringWithNClusters, PCAKMeansClustering
from .decorrelations import (
    MahalanobisResidual,
    MahalanobisRobust,
    MahalanobisShrinkage,
    PCAWhitening,
)

_DUMMY_CLUSTERING = "kmeans_n_clusters=14_n_init=50_random_state=42"
_DUMMY_DECORRELATION = "orthogonal_decomposition"


class TestUsesWhiteningBaseline:
    @pytest.mark.parametrize(
        "name",
        [
            "pca_whitening",
            "pca_whitening_k_ratio=0.25",
            "pca_whitening_k_ratio=1.0",
            "mahalanobis_robust",
            "mahalanobis_robust_contamination=0.1_n_iterations=100",
            "mahalanobis_residual",
            "mahalanobis_residual_alpha=0.3",
            "mahalanobis_shrinkage",
            "mahalanobis_shrinkage_shrinkage=0.3",
        ],
    )
    def test_returns_true_for_whitening_family(self, name: str):
        # Arrange — name provided by parametrize

        # Act
        result = uses_whitening_baseline(name, _DUMMY_CLUSTERING)

        # Assert
        assert result is True

    @pytest.mark.parametrize(
        "name",
        [
            "orthogonal_decomposition",
            "leace_concept_type=dot_product_whiten=True",
            "rlace_rank=1",
            "inlp_n_iterations=10",
            "variance_anticorrelation_weighting_variance_power=1.0",
            "least_magnitude_dime_alpha=0.4",
            "rbf_kernel_transform_gamma=1.0",
            "hyperspherical_transform",
        ],
    )
    def test_returns_false_for_non_whitening(self, name: str):
        # Arrange — name provided by parametrize

        # Act
        result = uses_whitening_baseline(name, _DUMMY_CLUSTERING)

        # Assert
        assert result is False

    def test_whitening_matches_regardless_of_clustering(self):
        # Arrange
        decorrelation = "pca_whitening_k_ratio=0.25"
        clustering = "pca_hdbscan_n_components=64_min_cluster_size=10"

        # Act
        result = uses_whitening_baseline(decorrelation, clustering)

        # Assert
        assert result is True


class TestUsesClusterIsotropyBaseline:
    @pytest.mark.parametrize(
        "clustering",
        [
            "kmeans_n_clusters=14_n_init=50_random_state=42",
            "pca_kmeans_n_components=64_n_clusters=14_n_init=50_random_state=42",
        ],
    )
    def test_returns_true_for_kmeans_family(self, clustering: str):
        # Arrange — clustering provided by parametrize

        # Act
        result = uses_cluster_isotropy_baseline(
            _DUMMY_DECORRELATION, clustering
        )

        # Assert
        assert result is True

    @pytest.mark.parametrize(
        "clustering",
        [
            "pca_hdbscan_n_components=64_min_cluster_size=10",
            "pca_dbscan_n_components=64_eps=0.5",
        ],
    )
    def test_returns_false_for_non_kmeans(self, clustering: str):
        # Arrange — clustering provided by parametrize

        # Act
        result = uses_cluster_isotropy_baseline(
            _DUMMY_DECORRELATION, clustering
        )

        # Assert
        assert result is False

    def test_matches_regardless_of_decorrelation(self):
        # Arrange
        decorrelation = "rbf_kernel_transform_gamma=1.0"
        clustering = "kmeans_n_clusters=14_n_init=50_random_state=42"

        # Act
        result = uses_cluster_isotropy_baseline(decorrelation, clustering)

        # Assert
        assert result is True


class TestResolveWhiteningKRatio:
    def test_pca_whitening_extracts_k_ratio(self):
        # Arrange
        name = "pca_whitening_k_ratio=0.25"

        # Act
        result = resolve_whitening_k_ratio(name)

        # Assert
        assert result == 0.25

    def test_pca_whitening_full_rank(self):
        # Arrange
        name = "pca_whitening_k_ratio=1.0"

        # Act
        result = resolve_whitening_k_ratio(name)

        # Assert
        assert result == 1.0

    def test_pca_whitening_no_params_defaults_to_one(self):
        # Arrange
        name = "pca_whitening"

        # Act
        result = resolve_whitening_k_ratio(name)

        # Assert
        assert result == 1.0

    def test_mahalanobis_robust_returns_one(self):
        # Arrange
        name = "mahalanobis_robust_contamination=0.1_n_iterations=100"

        # Act
        result = resolve_whitening_k_ratio(name)

        # Assert
        assert result == 1.0

    def test_mahalanobis_residual_returns_one(self):
        # Arrange
        name = "mahalanobis_residual_alpha=0.3"

        # Act
        result = resolve_whitening_k_ratio(name)

        # Assert
        assert result == 1.0


class TestWhiteningBaselineRules:
    def test_is_frozenset(self):
        # Arrange & Act & Assert
        assert isinstance(WHITENING_BASELINE_RULES, frozenset)

    def test_contains_expected_members(self):
        # Arrange
        expected = frozenset(
            {
                (PCAWhitening, None),
                (MahalanobisRobust, None),
                (MahalanobisResidual, None),
                (MahalanobisShrinkage, None),
            }
        )

        # Act & Assert
        assert WHITENING_BASELINE_RULES == expected


class TestClusterIsotropyBaselineRules:
    def test_is_frozenset(self):
        # Arrange & Act & Assert
        assert isinstance(CLUSTER_ISOTROPY_BASELINE_RULES, frozenset)

    def test_contains_expected_members(self):
        # Arrange
        expected = frozenset(
            {
                (None, KMeansClusteringWithNClusters),
                (None, PCAKMeansClustering),
            }
        )

        # Act & Assert
        assert CLUSTER_ISOTROPY_BASELINE_RULES == expected
