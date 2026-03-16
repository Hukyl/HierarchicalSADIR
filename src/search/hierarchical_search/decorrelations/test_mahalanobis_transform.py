"""Tests for Mahalanobis distance-based decorrelation transforms."""

import numpy as np
import pytest

from .mahalanobis_transform import (
    MahalanobisResidual,
    MahalanobisRobust,
    MahalanobisShrinkage,
)


# =============================================================================
# Fixtures
# =============================================================================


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


@pytest.fixture
def small_cluster_vectors():
    """Generate vectors for small cluster (n < d)."""
    np.random.seed(42)
    n_samples, n_features = 10, 64  # n < d
    vectors = np.random.randn(n_samples, n_features)
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


@pytest.fixture
def vectors_with_outliers():
    """Generate vectors with outliers."""
    np.random.seed(42)
    n_samples, n_features = 50, 32
    vectors = np.random.randn(n_samples, n_features) * 0.5
    # Add outliers
    vectors[0] = np.random.randn(n_features) * 10
    vectors[1] = np.random.randn(n_features) * 10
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


# =============================================================================
# Tests for MahalanobisShrinkage
# =============================================================================


class TestMahalanobisShrinkage:
    """Tests for MahalanobisShrinkage class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisShrinkage()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_automatic_shrinkage_estimation(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisShrinkage(shrinkage=None)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.allclose(result, vectors - centroid)  # Should be transformed

    def test_manual_shrinkage_zero(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = MahalanobisShrinkage(shrinkage=0.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        stats = compute_covariance_stats(result)
        assert stats["diag_mean"] == pytest.approx(1.0, abs=0.1)
        assert stats["offdiag_max"] < 0.1

    def test_manual_shrinkage_one(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = MahalanobisShrinkage(shrinkage=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        # With shrinkage=1.0, uses identity-like covariance (spherical)
        assert result.shape == vectors.shape

    def test_invalid_shrinkage_raises_error(self):
        # Arrange
        invalid_shrinkage = 1.5

        # Act & Assert
        with pytest.raises(ValueError, match="shrinkage must be in"):
            MahalanobisShrinkage(shrinkage=invalid_shrinkage)

    def test_negative_shrinkage_raises_error(self):
        # Arrange
        invalid_shrinkage = -0.1

        # Act & Assert
        with pytest.raises(ValueError, match="shrinkage must be in"):
            MahalanobisShrinkage(shrinkage=invalid_shrinkage)

    def test_small_cluster_handling(self, small_cluster_vectors):
        # Arrange
        vectors, centroid = small_cluster_vectors
        transform = MahalanobisShrinkage()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_whitening_quality_with_correlated_data(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = MahalanobisShrinkage(shrinkage=0.0)  # Full whitening

        # Act
        result = transform(vectors, centroid)

        # Assert
        stats = compute_covariance_stats(result)
        assert stats["diag_mean"] == pytest.approx(1.0, abs=0.15)
        assert stats["offdiag_max"] < 0.15

    def test_repr_with_auto_shrinkage(self):
        # Arrange
        transform = MahalanobisShrinkage()

        # Act
        repr_str = repr(transform)

        # Assert
        assert "MahalanobisShrinkage" in repr_str
        assert "shrinkage=auto" in repr_str

    def test_repr_with_manual_shrinkage(self):
        # Arrange
        transform = MahalanobisShrinkage(shrinkage=0.5)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "MahalanobisShrinkage" in repr_str
        assert "shrinkage=0.5" in repr_str


# =============================================================================
# Tests for MahalanobisRobust
# =============================================================================


class TestMahalanobisRobust:
    """Tests for MahalanobisRobust class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisRobust()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_handles_outliers(self, vectors_with_outliers):
        # Arrange
        vectors, centroid = vectors_with_outliers
        transform = MahalanobisRobust(contamination=0.1)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_high_contamination(self, vectors_with_outliers):
        # Arrange
        vectors, centroid = vectors_with_outliers
        transform = MahalanobisRobust(contamination=0.4)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_zero_contamination(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisRobust(contamination=0.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        # With zero contamination, uses all points
        assert result.shape == vectors.shape

    def test_invalid_contamination_raises_error(self):
        # Arrange
        invalid_contamination = 0.5

        # Act & Assert
        with pytest.raises(ValueError, match="contamination must be in"):
            MahalanobisRobust(contamination=invalid_contamination)

    def test_negative_contamination_raises_error(self):
        # Arrange
        invalid_contamination = -0.1

        # Act & Assert
        with pytest.raises(ValueError, match="contamination must be in"):
            MahalanobisRobust(contamination=invalid_contamination)

    def test_multiple_iterations(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisRobust(n_iterations=5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_repr(self):
        # Arrange
        transform = MahalanobisRobust(contamination=0.15, n_iterations=5)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "MahalanobisRobust" in repr_str
        assert "contamination=0.15" in repr_str
        assert "n_iterations=5" in repr_str


# =============================================================================
# Tests for MahalanobisResidual
# =============================================================================


class TestMahalanobisResidual:
    """Tests for MahalanobisResidual class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisResidual()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_alpha_zero_returns_centered(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = MahalanobisResidual(alpha=0.0)
        expected = vectors - centroid

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_allclose(result, expected)

    def test_alpha_one_full_whitening(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform = MahalanobisResidual(alpha=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        stats = compute_covariance_stats(result)
        assert stats["diag_mean"] == pytest.approx(1.0, abs=0.1)
        assert stats["offdiag_max"] < 0.1

    def test_alpha_half_interpolation(self, correlated_vectors):
        # Arrange
        vectors, centroid = correlated_vectors
        transform_zero = MahalanobisResidual(alpha=0.0)
        transform_one = MahalanobisResidual(alpha=1.0)
        transform_half = MahalanobisResidual(alpha=0.5)

        # Act
        result_zero = transform_zero(vectors, centroid)
        result_one = transform_one(vectors, centroid)
        result_half = transform_half(vectors, centroid)

        # Assert
        # Result should be between the extremes (in terms of norms)
        norm_zero = np.linalg.norm(result_zero)
        norm_one = np.linalg.norm(result_one)
        norm_half = np.linalg.norm(result_half)
        # The interpolated result should have a norm reasonably between the two
        assert min(norm_zero, norm_one) * 0.5 < norm_half < max(norm_zero, norm_one) * 2

    def test_invalid_alpha_raises_error(self):
        # Arrange
        invalid_alpha = 1.5

        # Act & Assert
        with pytest.raises(ValueError, match="alpha must be in"):
            MahalanobisResidual(alpha=invalid_alpha)

    def test_negative_alpha_raises_error(self):
        # Arrange
        invalid_alpha = -0.1

        # Act & Assert
        with pytest.raises(ValueError, match="alpha must be in"):
            MahalanobisResidual(alpha=invalid_alpha)

    def test_repr(self):
        # Arrange
        transform = MahalanobisResidual(alpha=0.7)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "MahalanobisResidual" in repr_str
        assert "alpha=0.7" in repr_str


# =============================================================================
# Edge case tests
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and numerical stability."""

    @pytest.mark.parametrize(
        "transform",
        [
            MahalanobisShrinkage(),
            MahalanobisRobust(),
            MahalanobisResidual(),
        ],
        ids=lambda t: type(t).__name__,
    )
    def test_single_sample(self, transform):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(1, 32)
        centroid = vectors[0]

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape[0] == vectors.shape[0]
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_two_samples(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(2, 32)
        centroid = np.mean(vectors, axis=0)
        transform = MahalanobisShrinkage()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_high_dimensional_data(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(20, 512)  # High dimensionality
        centroid = np.mean(vectors, axis=0)
        transform = MahalanobisShrinkage()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_constant_vectors(self):
        # Arrange
        vectors = np.ones((10, 32))
        centroid = np.ones(32)
        transform = MahalanobisShrinkage()

        # Act
        result = transform(vectors, centroid)

        # Assert
        # All vectors are the same as centroid, so result should be near zero
        assert result.shape == vectors.shape
        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_epsilon_prevents_division_by_zero(self):
        # Arrange
        np.random.seed(42)
        # Create nearly rank-deficient data
        vectors = np.random.randn(5, 100)  # n << d
        centroid = np.mean(vectors, axis=0)
        transform = MahalanobisShrinkage(epsilon=1e-5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))
