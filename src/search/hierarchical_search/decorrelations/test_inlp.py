"""Tests for INLP (Iterative Null-space Projection) decorrelation transform."""

import numpy as np
import pytest

from .inlp import INLP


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


def compute_variance_reduction(original, transformed, centroid, epsilon=1e-10):
    """Compute how much variance in centroid similarity was reduced."""
    z_orig = original @ centroid
    z_trans = transformed @ centroid

    orig_std = z_orig.std()
    trans_std = z_trans.std()

    return 1 - (trans_std / (orig_std + epsilon))


class TestINLP:
    """Tests for INLP class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_stores_projection_directions(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)

        # Act
        transform(vectors, centroid)

        # Assert
        assert len(transform.projection_directions_) > 0

    def test_projection_directions_are_unit_vectors(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)

        # Act
        transform(vectors, centroid)

        # Assert
        for direction in transform.projection_directions_:
            norm = np.linalg.norm(direction)
            assert norm == pytest.approx(1.0, abs=1e-6)

    def test_concept_erasure_reduces_variance(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = INLP(n_iterations=10)

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        assert variance_reduction > 0.3  # INLP should reduce variance

    def test_more_iterations_more_erasure(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform_few = INLP(n_iterations=3)
        transform_many = INLP(n_iterations=15)

        # Act
        result_few = transform_few(vectors, centroid)
        result_many = transform_many(vectors, centroid)

        # Assert
        var_reduction_few = compute_variance_reduction(vectors, result_few, centroid)
        var_reduction_many = compute_variance_reduction(vectors, result_many, centroid)
        assert var_reduction_many >= var_reduction_few - 0.01

    def test_stops_when_r_squared_drops(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=100, r_squared_threshold=0.05)

        # Act
        transform(vectors, centroid)

        # Assert
        # Should stop before 100 iterations due to R² threshold
        assert len(transform.projection_directions_) < 100

    def test_regressor_regularization_effect(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform_low_reg = INLP(n_iterations=5, regressor_reg=0.1)
        transform_high_reg = INLP(n_iterations=5, regressor_reg=10.0)

        # Act
        result_low = transform_low_reg(vectors, centroid)
        result_high = transform_high_reg(vectors, centroid)

        # Assert
        # Both should produce valid results
        assert not np.any(np.isnan(result_low))
        assert not np.any(np.isnan(result_high))

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = INLP(n_iterations=3)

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
        transform = INLP(n_iterations=3)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-5
        transform = INLP(epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon

    def test_repr(self):
        # Arrange
        transform = INLP(n_iterations=20, regressor_reg=2.0)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "INLP" in repr_str
        assert "n_iterations=20" in repr_str
        assert "regressor_reg=2.0" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = INLP()

        # Assert
        assert transform.n_iterations == 35
        assert transform.regressor_reg == 1.0
        assert transform.r_squared_threshold == 0.01
        assert transform.epsilon == 1e-10

    def test_clears_directions_on_each_call(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=3)

        # Act
        transform(vectors, centroid)
        first_call_count = len(transform.projection_directions_)
        transform(vectors, centroid)
        second_call_count = len(transform.projection_directions_)

        # Assert
        # Should reset on each call, not accumulate
        assert first_call_count == second_call_count

    def test_handles_singular_matrix(self):
        # Arrange
        np.random.seed(42)
        # Create vectors that might cause singular matrix
        base = np.random.randn(32)
        vectors = np.tile(base, (10, 1)) + np.random.randn(10, 32) * 0.001
        centroid = vectors.mean(axis=0)
        transform = INLP(n_iterations=3)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))


class TestINLPCaching:
    """Tests for INLP projection matrix caching."""

    def test_cache_hit_same_centroid(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)
        first_result = transform(vectors, centroid)

        # Act
        second_result = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(first_result, second_result)
        assert len(transform._cached_P) == 1

    def test_cache_miss_different_centroid(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        np.random.seed(99)
        other_centroid = np.random.randn(centroid.shape[0])
        transform = INLP(n_iterations=5)

        # Act
        transform(vectors, centroid)
        transform(vectors, other_centroid)

        # Assert
        assert len(transform._cached_P) == 2

    def test_cached_result_applied_to_different_vectors(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)
        transform(vectors, centroid)  # populate cache

        np.random.seed(99)
        query_vector = np.random.randn(1, vectors.shape[1])

        # Act
        result = transform(query_vector, centroid)

        # Assert — cached P is applied via vectors @ P.T
        P = transform._cached_P[centroid.tobytes()]
        expected = query_vector @ P.T
        np.testing.assert_array_almost_equal(result, expected)

    def test_search_time_single_query_uses_cache(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_dims = 50, 64
        index_vectors = np.random.randn(n_samples, n_dims)
        centroid = index_vectors.mean(axis=0)
        transform = INLP(n_iterations=5)

        # Index-time call (trains and caches P)
        index_result = transform(index_vectors, centroid)

        # Act — search-time call with single vector
        query = np.random.randn(1, n_dims)
        query_result = transform(query, centroid)

        # Assert
        assert query_result.shape == (1, n_dims)
        assert not np.any(np.isnan(query_result))
        P = transform._cached_P[centroid.tobytes()]
        np.testing.assert_array_almost_equal(query_result, query @ P.T)


class TestINLPBenIsrael:
    """Tests for Ben-Israel intersection formula numerical stability."""

    def test_projection_is_idempotent(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)
        transform(vectors, centroid)
        P = transform._cached_P[centroid.tobytes()]

        # Act
        P_squared = P @ P

        # Assert — a projection matrix satisfies P^2 = P
        np.testing.assert_array_almost_equal(P, P_squared, decimal=10)

    def test_projection_is_symmetric(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = INLP(n_iterations=5)
        transform(vectors, centroid)
        P = transform._cached_P[centroid.tobytes()]

        # Act & Assert
        np.testing.assert_array_almost_equal(P, P.T, decimal=10)

    def test_no_nan_with_many_iterations(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = INLP(n_iterations=50)

        # Act
        result = transform(vectors, centroid)
        P = transform._cached_P[centroid.tobytes()]

        # Assert
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))
        assert not np.any(np.isnan(P))
        assert not np.any(np.isinf(P))
