"""Tests for PCA whitening decorrelation transform."""

import numpy as np
import pytest

from .pca_whitening import PCAWhitening


@pytest.fixture
def random_vectors():
    """Generate random test vectors."""
    np.random.seed(42)
    n_samples, n_features = 50, 64
    vectors = np.random.randn(n_samples, n_features)
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


@pytest.fixture
def correlated_vectors():
    """Generate correlated test vectors (more realistic for embeddings)."""
    np.random.seed(42)
    n_samples, n_features = 100, 64
    mean = np.random.randn(n_features) * 0.5
    cov_true = np.eye(n_features) + 0.3 * np.random.randn(n_features, n_features)
    cov_true = cov_true @ cov_true.T  # Make positive definite
    vectors = np.random.multivariate_normal(mean, cov_true, n_samples)
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


def compute_covariance_stats(transformed):
    """Compute whitening quality statistics."""
    n_samples = transformed.shape[0]
    cov = np.dot(transformed.T, transformed) / max(n_samples - 1, 1)
    diag = np.diag(cov)
    offdiag = cov - np.diag(diag)
    return {
        "diag_mean": np.mean(diag),
        "offdiag_max": np.max(np.abs(offdiag)),
    }


class TestPCAWhiteningFullRank:
    """Tests for PCAWhitening with k_ratio=1.0 (full whitening, no dim reduction)."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_whitening_quality_with_correlated_data(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        stats = compute_covariance_stats(result)
        assert stats["diag_mean"] == pytest.approx(1.0, abs=0.1)
        assert stats["offdiag_max"] < 0.1

    def test_centered_output_has_zero_mean(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        result_mean = np.mean(result, axis=0)
        np.testing.assert_allclose(result_mean, 0.0, atol=1e-10)

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64  # n << d
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_single_sample(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(1, 32)
        centroid = vectors[0]
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_constant_vectors_produce_zero_output(self):
        # Arrange
        vectors = np.ones((10, 32))
        centroid = np.ones(32)
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-3
        transform = PCAWhitening(k_ratio=1.0, epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon

    def test_default_epsilon(self):
        # Arrange & Act
        transform = PCAWhitening()

        # Assert
        assert transform.epsilon == 1e-6


class TestPCAWhiteningDimReduction:
    """Tests for PCAWhitening with k_ratio < 1.0 (dimensionality reduction)."""

    def test_k_ratio_half_halves_dimensions(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == (vectors.shape[0], 32)

    def test_k_ratio_quarter_reduces_to_quarter(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=0.25)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == (vectors.shape[0], 16)

    def test_k_ratio_preserves_full_dim_at_one(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape[1] == vectors.shape[1]

    def test_few_samples_consistent_output_dim(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 10, 64  # n < d
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = PCAWhitening(k_ratio=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        # Output dimension equals k even when n_samples < k,
        # ensuring consistent dimensions across clusters
        assert result.shape == (n_samples, 32)

    def test_whitening_quality_in_reduced_space(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = PCAWhitening(k_ratio=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        stats = compute_covariance_stats(result)
        assert stats["diag_mean"] == pytest.approx(1.0, abs=0.15)
        assert stats["offdiag_max"] < 0.15


class TestPCAWhiteningValidation:
    """Tests for parameter validation."""

    def test_k_ratio_zero_raises_error(self):
        # Arrange & Act & Assert
        with pytest.raises(ValueError, match="k_ratio must be in"):
            PCAWhitening(k_ratio=0.0)

    def test_k_ratio_negative_raises_error(self):
        # Arrange & Act & Assert
        with pytest.raises(ValueError, match="k_ratio must be in"):
            PCAWhitening(k_ratio=-0.1)

    def test_k_ratio_above_one_raises_error(self):
        # Arrange & Act & Assert
        with pytest.raises(ValueError, match="k_ratio must be in"):
            PCAWhitening(k_ratio=1.1)


class TestPCAWhiteningCaching:
    """Tests for caching behaviour."""

    def test_same_centroid_reuses_cached_transform(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = PCAWhitening(k_ratio=0.5)

        # Act
        result1 = transform(vectors, centroid)
        result2 = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(result1, result2)
        assert len(transform._cached_transform) == 1

    def test_different_centroids_produce_different_caches(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(50, 32)
        centroid_a = np.mean(vectors[:25], axis=0)
        centroid_b = np.mean(vectors[25:], axis=0)
        transform = PCAWhitening(k_ratio=1.0)

        # Act
        transform(vectors[:25], centroid_a)
        transform(vectors[25:], centroid_b)

        # Assert
        assert len(transform._cached_transform) == 2


class TestPCAWhiteningRepr:
    """Tests for string representation."""

    def test_repr_default(self):
        # Arrange
        transform = PCAWhitening()

        # Act
        repr_str = repr(transform)

        # Assert
        assert "PCAWhitening" in repr_str
        assert "k_ratio=1.0" in repr_str
        assert "epsilon=1e-06" in repr_str

    def test_repr_custom(self):
        # Arrange
        transform = PCAWhitening(k_ratio=0.5, epsilon=1e-5)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "PCAWhitening" in repr_str
        assert "k_ratio=0.5" in repr_str
        assert "epsilon=1e-05" in repr_str
