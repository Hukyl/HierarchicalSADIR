"""Tests for LeastMagnitudeDIME decorrelation transform."""

import numpy as np
import pytest

from .least_magnitude_dime import LeastMagnitudeDIME


@pytest.fixture
def random_vectors():
    """Generate random test vectors."""
    np.random.seed(42)
    n_samples, n_features = 50, 64
    vectors = np.random.randn(n_samples, n_features)
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


@pytest.fixture
def known_centroid_vectors():
    """Generate vectors with a known centroid for deterministic masking tests."""
    np.random.seed(42)
    n_samples, n_dims = 20, 8

    # Centroid with known magnitude ordering:
    # dims 0,1 have largest magnitude -> removed first
    centroid = np.array([10.0, -8.0, 3.0, -2.0, 1.0, -0.5, 0.2, -0.1])
    vectors = np.random.randn(n_samples, n_dims) + centroid
    return vectors, centroid


class TestLeastMagnitudeDIME:
    """Tests for LeastMagnitudeDIME class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LeastMagnitudeDIME()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_alpha_zero_preserves_vectors(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LeastMagnitudeDIME(alpha=0.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(result, vectors)

    def test_alpha_one_zeros_all(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LeastMagnitudeDIME(alpha=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(result, np.zeros_like(vectors))

    def test_correct_dimensions_zeroed(self, known_centroid_vectors):
        # Arrange
        vectors, centroid = known_centroid_vectors
        # alpha=0.25 on 8 dims -> remove top 2 (dims 0 and 1, magnitudes 10.0 and 8.0)
        transform = LeastMagnitudeDIME(alpha=0.25)

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(result[:, 0], 0.0)
        np.testing.assert_array_equal(result[:, 1], 0.0)
        # Remaining dims should be unchanged
        np.testing.assert_array_equal(result[:, 2:], vectors[:, 2:])

    def test_input_not_mutated(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        vectors_copy = vectors.copy()
        transform = LeastMagnitudeDIME(alpha=0.5)

        # Act
        transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(vectors, vectors_copy)

    def test_count_of_zeroed_dims(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        n_dims = vectors.shape[1]
        alpha = 0.5
        transform = LeastMagnitudeDIME(alpha=alpha)

        # Act
        result = transform(vectors, centroid)

        # Assert
        n_removed = int(n_dims * alpha)
        zeroed_cols = np.all(result == 0.0, axis=0)
        assert np.sum(zeroed_cols) == n_removed

    def test_invalid_alpha_negative_raises(self):
        # Arrange & Act & Assert
        with pytest.raises(ValueError, match="alpha must be between"):
            LeastMagnitudeDIME(alpha=-0.1)

    def test_invalid_alpha_above_one_raises(self):
        # Arrange & Act & Assert
        with pytest.raises(ValueError, match="alpha must be between"):
            LeastMagnitudeDIME(alpha=1.1)

    def test_numerical_stability(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = LeastMagnitudeDIME(alpha=0.5)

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
        transform = LeastMagnitudeDIME(alpha=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_repr(self):
        # Arrange
        transform = LeastMagnitudeDIME(alpha=0.3)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "LeastMagnitudeDIME" in repr_str
        assert "alpha=0.3" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = LeastMagnitudeDIME()

        # Assert
        assert transform.alpha == 0.5
