"""Tests for LEACE (LEAst-squares Concept Erasure) decorrelation transform."""

import numpy as np
import pytest

from .leace import LEACE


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


class TestLEACE:
    """Tests for LEACE class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_concept_erasure_high_variance_reduction(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        assert variance_reduction > 0.99, f"Expected >99% variance reduction, got {variance_reduction:.1%}"

    def test_secondary_signal_preserved(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, secondary_direction = synthetic_cluster
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        correlation = compute_secondary_correlation(vectors, result, secondary_direction)
        assert correlation > 0.99, f"Expected >0.99 correlation, got {correlation:.3f}"

    def test_dot_product_concept_type(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(concept_type="dot_product")

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        assert variance_reduction > 0.99

    def test_cosine_concept_type(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(concept_type="cosine")

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_projection_concept_type(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(concept_type="projection")

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        assert variance_reduction > 0.99

    def test_lower_distortion_than_orthogonal_projection(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE()

        # Orthogonal decomposition baseline
        c_norm = centroid / np.linalg.norm(centroid)
        ortho_transformed = vectors - np.outer(vectors @ c_norm, c_norm)

        # Act
        leace_transformed = transform(vectors, centroid)

        # Assert
        leace_distortion = np.mean(
            np.linalg.norm(vectors - leace_transformed, axis=1)
        )
        ortho_distortion = np.mean(
            np.linalg.norm(vectors - ortho_transformed, axis=1)
        )
        assert leace_distortion < ortho_distortion

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_features = 5, 64
        vectors = np.random.randn(n_samples, n_features)
        centroid = np.mean(vectors, axis=0)
        transform = LEACE()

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
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_zero_centroid(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(50, 32)
        centroid = np.zeros(32)
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_constant_vectors_stable(self):
        # Arrange
        vectors = np.ones((10, 32))
        centroid = np.ones(32)
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-5
        transform = LEACE(epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon

    def test_invalid_concept_type_raises(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LEACE(concept_type="invalid")  # type: ignore

        # Act & Assert
        with pytest.raises(ValueError, match="Unknown concept_type"):
            transform(vectors, centroid)

    def test_repr(self):
        # Arrange
        transform = LEACE(concept_type="cosine", epsilon=1e-5)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "LEACE" in repr_str
        assert "cosine" in repr_str
        assert "1e-05" in repr_str
        assert "whiten=True" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = LEACE()

        # Assert
        assert transform.concept_type == "dot_product"
        assert transform.whiten is True
        assert transform.epsilon == 1e-10

    def test_whiten_false_regression_erasure(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(whiten=False)

        # Act
        result = transform(vectors, centroid)

        # Assert
        variance_reduction = compute_variance_reduction(vectors, result, centroid)
        assert variance_reduction > 0.99

    def test_whiten_true_guardedness(self, synthetic_cluster):
        # Arrange - guardedness means Cov(x̃, Z) ≈ 0
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(whiten=True)

        # Act
        result = transform(vectors, centroid)
        z = vectors @ centroid
        z_centered = z - z.mean()
        result_centered = result - result.mean(axis=0)
        cross_cov = (result_centered.T @ z_centered) / len(vectors)

        # Assert - cross-covariance should be near zero (linear guardedness)
        assert np.allclose(cross_cov, 0, atol=1e-6)

    def test_whiten_false_guardedness(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE(whiten=False)

        # Act
        result = transform(vectors, centroid)
        z = vectors @ centroid
        z_centered = z - z.mean()
        result_centered = result - result.mean(axis=0)
        cross_cov = (result_centered.T @ z_centered) / len(vectors)

        # Assert - regression erasure also achieves guardedness
        assert np.allclose(cross_cov, 0, atol=1e-6)

    def test_both_modes_preserve_shape(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors

        # Act
        whitened = LEACE(whiten=True)(vectors, centroid)
        regression = LEACE(whiten=False)(vectors, centroid)

        # Assert
        assert whitened.shape == vectors.shape
        assert regression.shape == vectors.shape

    def test_high_dimensional(self):
        # Arrange
        np.random.seed(42)
        n_samples, n_dims = 100, 384  # MiniLM dimension
        vectors = np.random.randn(n_samples, n_dims)
        centroid = vectors.mean(axis=0)
        transform = LEACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_outperforms_centroid_subtraction(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LEACE()

        # Centroid subtraction baseline
        subtracted = vectors - centroid

        # Act
        leace_transformed = transform(vectors, centroid)

        # Assert
        leace_var_reduction = compute_variance_reduction(vectors, leace_transformed, centroid)
        sub_var_reduction = compute_variance_reduction(vectors, subtracted, centroid)

        # LEACE should dramatically outperform simple subtraction
        assert leace_var_reduction > sub_var_reduction + 0.5


class TestLEACEOptimization:
    """Tests verifying the optimized path matches the original covariance-based LEACE."""

    @staticmethod
    def _leace_via_covariance(
        vectors: np.ndarray, centroid: np.ndarray, epsilon: float = 1e-10
    ) -> np.ndarray:
        """Reference implementation using the full covariance approach.

        This is the original O(n*d^2 + d^3) algorithm before the optimization,
        kept here to verify the optimized path produces identical results.
        """
        n_samples = vectors.shape[0]
        d = vectors.shape[1]
        z = vectors @ centroid
        x_mean = vectors.mean(axis=0)
        z_mean = z.mean()
        x_centered = vectors - x_mean
        z_centered = z - z_mean
        sigma_xz = (x_centered.T @ z_centered) / n_samples
        sigma_xx = (x_centered.T @ x_centered) / n_samples
        sigma_xx_reg = sigma_xx + epsilon * np.eye(d)
        w = np.linalg.solve(sigma_xx_reg, sigma_xz)
        norm_factor = sigma_xz @ w + epsilon
        alphas = x_centered @ w
        return vectors - np.outer(alphas / norm_factor, sigma_xz)

    def test_dot_product_matches_covariance_approach(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        reference_result = self._leace_via_covariance(vectors, centroid)

        # Act
        optimized_result = LEACE(concept_type="dot_product", whiten=True)(
            vectors, centroid
        )

        # Assert
        np.testing.assert_allclose(optimized_result, reference_result, atol=1e-8)

    def test_projection_matches_covariance_approach(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(80, 64)
        centroid = vectors.mean(axis=0)
        reference_result = self._leace_via_covariance(vectors, centroid)

        # Act
        optimized_result = LEACE(concept_type="projection", whiten=True)(
            vectors, centroid
        )

        # Assert - projection and dot_product give identical results with whitening
        np.testing.assert_allclose(optimized_result, reference_result, atol=1e-8)

    def test_whitened_equals_non_whitened_for_dot_product(self, synthetic_cluster):
        # Arrange - for linear concepts, whitened and regression are equivalent
        vectors, centroid, _, _ = synthetic_cluster

        # Act
        whitened = LEACE(concept_type="dot_product", whiten=True)(vectors, centroid)
        regression = LEACE(concept_type="dot_product", whiten=False)(vectors, centroid)

        # Assert
        np.testing.assert_allclose(whitened, regression, atol=1e-10)

    def test_whitened_equals_non_whitened_for_projection(self):
        # Arrange
        np.random.seed(42)
        vectors = np.random.randn(80, 64)
        centroid = vectors.mean(axis=0)

        # Act
        whitened = LEACE(concept_type="projection", whiten=True)(vectors, centroid)
        regression = LEACE(concept_type="projection", whiten=False)(vectors, centroid)

        # Assert
        np.testing.assert_allclose(whitened, regression, atol=1e-10)

    def test_cosine_whitened_differs_from_non_whitened(self, synthetic_cluster):
        # Arrange - cosine is non-linear, so whitened != regression
        vectors, centroid, _, _ = synthetic_cluster

        # Act
        whitened = LEACE(concept_type="cosine", whiten=True)(vectors, centroid)
        regression = LEACE(concept_type="cosine", whiten=False)(vectors, centroid)

        # Assert - they should NOT be identical (different formulas)
        assert not np.allclose(whitened, regression, atol=1e-6)
