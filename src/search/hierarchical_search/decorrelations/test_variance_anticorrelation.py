"""Tests for variance-anticorrelation decorrelation transforms."""

import numpy as np
import pytest

from .variance_anticorrelation import (
    VarianceAnticorrelationSelection,
    VarianceAnticorrelationWeighting,
)


@pytest.fixture
def random_vectors():
    """Generate random test vectors."""
    np.random.seed(42)
    n_samples, n_features = 50, 64
    vectors = np.random.randn(n_samples, n_features)
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


@pytest.fixture
def synthetic_cluster():
    """Generate synthetic cluster with known dominant and secondary signals."""
    np.random.seed(42)
    n_samples, n_dims = 100, 64

    # Create orthogonal dominant and secondary directions
    dominant_direction = np.random.randn(n_dims)
    dominant_direction /= np.linalg.norm(dominant_direction)

    secondary_direction = np.random.randn(n_dims)
    secondary_direction /= np.linalg.norm(secondary_direction)
    # Make orthogonal to dominant
    secondary_direction -= (
        secondary_direction @ dominant_direction
    ) * dominant_direction
    secondary_direction /= np.linalg.norm(secondary_direction)

    # Generate per-document signal strengths
    dominant_strengths = 5.0 + np.random.randn(n_samples) * 0.5
    secondary_strengths = np.random.randn(n_samples) * 2.0

    # Generate noise
    noise = np.random.randn(n_samples, n_dims) * 0.3

    # Combine into embeddings
    vectors = (
        dominant_strengths[:, np.newaxis] * dominant_direction
        + secondary_strengths[:, np.newaxis] * secondary_direction
        + noise
    )

    centroid = vectors.mean(axis=0)

    return vectors, centroid, dominant_direction, secondary_direction


class TestVarianceAnticorrelationWeighting:
    """Tests for VarianceAnticorrelationWeighting class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_stores_dimension_weights(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationWeighting()

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.dimension_weights_ is not None
        assert transform.dimension_weights_.shape == (vectors.shape[1],)

    def test_weights_are_positive(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationWeighting()

        # Act
        transform(vectors, centroid)

        # Assert
        assert np.all(transform.dimension_weights_ > 0)

    def test_normalized_weights_sum_to_n_dims(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationWeighting(normalize_weights=True)

        # Act
        transform(vectors, centroid)

        # Assert
        expected_sum = vectors.shape[1]
        assert transform.dimension_weights_.sum() == pytest.approx(expected_sum, rel=0.01)

    def test_unnormalized_weights(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationWeighting(normalize_weights=False)

        # Act
        transform(vectors, centroid)

        # Assert
        # Without normalization, sum is not constrained
        assert transform.dimension_weights_ is not None

    def test_secondary_signal_preserved(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, secondary_direction = synthetic_cluster
        transform = VarianceAnticorrelationWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        orig_secondary = vectors @ secondary_direction
        trans_secondary = result @ secondary_direction
        correlation = np.corrcoef(orig_secondary, trans_secondary)[0, 1]
        assert correlation > 0.95

    def test_variance_power_effect(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform_low = VarianceAnticorrelationWeighting(variance_power=0.5)
        transform_high = VarianceAnticorrelationWeighting(variance_power=2.0)

        # Act
        transform_low(vectors, centroid)
        transform_high(vectors, centroid)

        # Assert
        # Higher variance power should amplify variance differences
        weights_low = transform_low.dimension_weights_
        weights_high = transform_high.dimension_weights_
        # Variance of weights should be higher with higher power
        assert weights_high.std() != weights_low.std()

    def test_anticorrelation_power_effect(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform_low = VarianceAnticorrelationWeighting(anticorrelation_power=0.5)
        transform_high = VarianceAnticorrelationWeighting(anticorrelation_power=2.0)

        # Act
        transform_low(vectors, centroid)
        transform_high(vectors, centroid)

        # Assert
        # Different powers should produce different weights
        weights_low = transform_low.dimension_weights_
        weights_high = transform_high.dimension_weights_
        assert not np.allclose(weights_low, weights_high)

    def test_min_weight_enforced(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        min_weight = 0.1
        transform = VarianceAnticorrelationWeighting(
            min_weight=min_weight, normalize_weights=False
        )

        # Act
        transform(vectors, centroid)

        # Assert
        assert np.all(transform.dimension_weights_ >= min_weight)

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = VarianceAnticorrelationWeighting()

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
        transform = VarianceAnticorrelationWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-5
        transform = VarianceAnticorrelationWeighting(epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon

    def test_repr(self):
        # Arrange
        transform = VarianceAnticorrelationWeighting(
            variance_power=0.5, anticorrelation_power=2.0
        )

        # Act
        repr_str = repr(transform)

        # Assert
        assert "VarianceAnticorrelationWeighting" in repr_str
        assert "variance_power=0.5" in repr_str
        assert "anticorrelation_power=2.0" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = VarianceAnticorrelationWeighting()

        # Assert
        assert transform.variance_power == 1.0
        assert transform.anticorrelation_power == 1.0
        assert transform.min_weight == 0.01
        assert transform.normalize_weights is True
        assert transform.epsilon == 1e-10


class TestVarianceAnticorrelationSelection:
    """Tests for VarianceAnticorrelationSelection class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_stores_selected_dims(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(retain_ratio=0.5)

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.selected_dims_ is not None
        expected_n_dims = int(vectors.shape[1] * 0.5)
        assert len(transform.selected_dims_) == expected_n_dims

    def test_retain_ratio_half(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        n_dims = vectors.shape[1]
        transform = VarianceAnticorrelationSelection(retain_ratio=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        # Half of dimensions should be zero
        non_zero_dims = np.sum(np.any(result != 0, axis=0))
        assert non_zero_dims == int(n_dims * 0.5)

    def test_retain_ratio_one(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(retain_ratio=1.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        # All dimensions should be retained
        np.testing.assert_array_equal(result, vectors)

    def test_retain_ratio_small(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(retain_ratio=0.1)

        # Act
        result = transform(vectors, centroid)

        # Assert
        n_retained = len(transform.selected_dims_)
        assert n_retained == max(1, int(vectors.shape[1] * 0.1))

    def test_importance_criterion(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(selection_criterion="importance")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_variance_criterion(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(selection_criterion="variance")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_anticorrelation_criterion(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(
            selection_criterion="anticorrelation"
        )

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_invalid_criterion_raises(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(
            selection_criterion="invalid"  # type: ignore
        )

        # Act & Assert
        with pytest.raises(ValueError, match="Unknown selection_criterion"):
            transform(vectors, centroid)

    def test_zeroed_dimensions_are_truly_zero(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = VarianceAnticorrelationSelection(retain_ratio=0.5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        all_dims = set(range(vectors.shape[1]))
        selected_dims = set(transform.selected_dims_)
        zeroed_dims = list(all_dims - selected_dims)

        np.testing.assert_array_equal(result[:, zeroed_dims], 0)

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = VarianceAnticorrelationSelection()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_repr(self):
        # Arrange
        transform = VarianceAnticorrelationSelection(
            retain_ratio=0.3, selection_criterion="variance"
        )

        # Act
        repr_str = repr(transform)

        # Assert
        assert "VarianceAnticorrelationSelection" in repr_str
        assert "retain_ratio=0.3" in repr_str
        assert "variance" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = VarianceAnticorrelationSelection()

        # Assert
        assert transform.retain_ratio == 0.5
        assert transform.selection_criterion == "importance"
        assert transform.epsilon == 1e-10
