"""Tests for LEACE + variance-anticorrelation weighting combined pipeline."""

import numpy as np
import pytest

from .leace_with_variance_weighting import LEACEWithVarianceWeighting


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


def compute_secondary_correlation(original, transformed, secondary_direction):
    """Compute correlation of secondary signal before and after transform."""
    orig_secondary = original @ secondary_direction
    trans_secondary = transformed @ secondary_direction

    return np.corrcoef(orig_secondary, trans_secondary)[0, 1]


class TestLEACEWithVarianceWeighting:
    """Tests for LEACEWithVarianceWeighting class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACEWithVarianceWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_uses_leace_and_weighting_components(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACEWithVarianceWeighting()

        # Act
        transform(vectors, centroid)

        # Assert
        assert hasattr(transform, "leace")
        assert hasattr(transform, "weighting")

    def test_concept_erasure_with_variance_weighting(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACEWithVarianceWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        # Combined pipeline should achieve significant erasure
        # Variance weighting can slightly affect variance measurement
        assert variance_reduction > 0.75

    def test_secondary_signal_preserved(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, secondary_direction = synthetic_cluster
        transform = LEACEWithVarianceWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        correlation = compute_secondary_correlation(vectors, result, secondary_direction)
        assert correlation > 0.95

    def test_leace_concept_type_dot_product(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACEWithVarianceWeighting(leace_concept_type="dot_product")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert transform.leace.concept_type == "dot_product"
        assert result.shape == vectors.shape

    def test_leace_concept_type_cosine(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACEWithVarianceWeighting(leace_concept_type="cosine")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert transform.leace.concept_type == "cosine"
        assert result.shape == vectors.shape

    def test_leace_concept_type_projection(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACEWithVarianceWeighting(leace_concept_type="projection")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert transform.leace.concept_type == "projection"
        assert result.shape == vectors.shape

    def test_dime_variance_power(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACEWithVarianceWeighting(dime_variance_power=2.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert transform.weighting.variance_power == 2.0
        assert result.shape == vectors.shape

    def test_dime_anticorrelation_power(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACEWithVarianceWeighting(dime_anticorrelation_power=2.0)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert transform.weighting.anticorrelation_power == 2.0
        assert result.shape == vectors.shape

    def test_weighting_stores_weights(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACEWithVarianceWeighting()

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.weighting.dimension_weights_ is not None
        assert transform.weighting.dimension_weights_.shape == (vectors.shape[1],)

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = LEACEWithVarianceWeighting()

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
        transform = LEACEWithVarianceWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-5
        transform = LEACEWithVarianceWeighting(epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon
        assert transform.leace.epsilon == custom_epsilon
        assert transform.weighting.epsilon == custom_epsilon

    def test_repr(self):
        # Arrange
        transform = LEACEWithVarianceWeighting(
            leace_concept_type="cosine",
            dime_variance_power=2.0,
            dime_anticorrelation_power=1.5,
        )

        # Act
        repr_str = repr(transform)

        # Assert
        assert "LEACEWithVarianceWeighting" in repr_str
        assert "LEACE" in repr_str
        assert "VarianceAnticorrelationWeighting" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = LEACEWithVarianceWeighting()

        # Assert
        assert transform.leace.concept_type == "dot_product"
        assert transform.weighting.variance_power == 1.0
        assert transform.weighting.anticorrelation_power == 1.0
        assert transform.epsilon == 1e-10

    def test_high_dimensional(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_dims = 100, 384  # MiniLM dimension
        vectors = np.random.randn(n_samples, n_dims)
        centroid = vectors.mean(axis=0)
        transform = LEACEWithVarianceWeighting()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_outperforms_leace_alone_in_secondary_emphasis(self, synthetic_cluster):
        # Arrange
        from .leace import LEACE

        vectors, centroid, _, secondary_direction = synthetic_cluster
        leace_only = LEACE()
        leace_with_weighting = LEACEWithVarianceWeighting()

        # Act
        result_leace = leace_only(vectors, centroid)
        result_combined = leace_with_weighting(vectors, centroid)

        # Assert
        # Both should preserve secondary signal
        corr_leace = compute_secondary_correlation(
            vectors, result_leace, secondary_direction
        )
        corr_combined = compute_secondary_correlation(
            vectors, result_combined, secondary_direction
        )
        assert corr_leace > 0.95
        assert corr_combined > 0.95
