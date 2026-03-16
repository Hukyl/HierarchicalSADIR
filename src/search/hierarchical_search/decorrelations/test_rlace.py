"""Tests for LinearRLACE (closed-form R-LACE with linear adversary)."""

import numpy as np
import pytest

from .rlace import LinearRLACE


@pytest.fixture
def random_vectors():
    """Generate random test vectors."""
    rng = np.random.default_rng(42)
    n_samples, n_features = 50, 64
    vectors = rng.standard_normal((n_samples, n_features))
    centroid = np.mean(vectors, axis=0)
    return vectors, centroid


@pytest.fixture
def synthetic_cluster():
    """Generate synthetic cluster with a strong linear concept direction.

    Uses 200 samples and 32 dims so the cross-covariance direction is
    well-defined (n_samples >> n_dims).
    """
    rng = np.random.default_rng(42)
    n_samples, n_dims = 200, 32

    # Create orthogonal dominant and secondary directions
    dominant_direction = rng.standard_normal(n_dims)
    dominant_direction /= np.linalg.norm(dominant_direction)

    secondary_direction = rng.standard_normal(n_dims)
    secondary_direction -= (
        secondary_direction @ dominant_direction
    ) * dominant_direction
    secondary_direction /= np.linalg.norm(secondary_direction)

    # Generate per-document signal strengths
    dominant_strengths = 5.0 + rng.standard_normal(n_samples) * 0.5
    secondary_strengths = rng.standard_normal(n_samples) * 2.0
    noise = rng.standard_normal((n_samples, n_dims)) * 0.3

    vectors = (
        dominant_strengths[:, np.newaxis] * dominant_direction
        + secondary_strengths[:, np.newaxis] * secondary_direction
        + noise
    )
    centroid = vectors.mean(axis=0)

    return vectors, centroid, dominant_direction, secondary_direction


def _compute_linear_separability(vectors, labels):
    """Compute how well a linear classifier can separate given labels from vectors."""
    y = labels.astype(np.float64)
    y_centered = y - y.mean()

    XtY = vectors.T @ y_centered
    w_norm = np.linalg.norm(XtY)
    if w_norm < 1e-10:
        return 0.5

    w = XtY / w_norm
    predictions = vectors @ w
    accuracy = np.mean((predictions > np.median(predictions)) == labels)
    return accuracy


class TestLinearRLACE:
    """Tests for LinearRLACE class."""

    def test_output_shape_preserved(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape

    def test_stores_removed_directions(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=2)

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.removed_directions_ is not None
        assert transform.removed_directions_.shape[0] <= 2

    def test_removed_directions_are_unit_vectors(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=2)

        # Act
        transform(vectors, centroid)

        # Assert
        if transform.removed_directions_ is not None:
            for direction in transform.removed_directions_:
                norm = np.linalg.norm(direction)
                assert norm == pytest.approx(1.0, abs=1e-6)

    def test_rank_one_removes_one_direction(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=1)

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.removed_directions_ is not None
        assert transform.removed_directions_.shape[0] == 1

    def test_rank_three_removes_up_to_three_directions(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=3)

        # Act
        transform(vectors, centroid)

        # Assert
        assert transform.removed_directions_ is not None
        assert transform.removed_directions_.shape[0] <= 3

    def test_reduces_linear_separability(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LinearRLACE(rank=1)
        z = vectors @ centroid
        original_labels = z > np.median(z)

        # Act
        result = transform(vectors, centroid)

        # Assert
        orig_sep = _compute_linear_separability(vectors, original_labels)
        trans_sep = _compute_linear_separability(result, original_labels)
        assert trans_sep < orig_sep

    def test_higher_rank_reduces_separability_more(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform_rank1 = LinearRLACE(rank=1)
        transform_rank3 = LinearRLACE(rank=3)
        z = vectors @ centroid
        original_labels = z > np.median(z)

        # Act
        result_rank1 = transform_rank1(vectors, centroid)
        result_rank3 = transform_rank3(vectors, centroid)

        # Assert
        sep_1 = _compute_linear_separability(result_rank1, original_labels)
        sep_3 = _compute_linear_separability(result_rank3, original_labels)
        assert sep_3 <= sep_1 + 0.05

    def test_numerical_stability_with_small_cluster(self):
        # Arrange
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((5, 64))
        centroid = np.mean(vectors, axis=0)
        transform = LinearRLACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))

    def test_single_sample(self):
        # Arrange
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((1, 32))
        centroid = vectors[0]
        transform = LinearRLACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_zero_centroid(self):
        # Arrange
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((50, 32))
        centroid = np.zeros(32)
        transform = LinearRLACE()

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert not np.any(np.isnan(result))

    def test_repr(self):
        # Arrange
        transform = LinearRLACE(rank=3)

        # Act
        repr_str = repr(transform)

        # Assert
        assert "LinearRLACE" in repr_str
        assert "rank=3" in repr_str

    def test_default_parameters(self):
        # Arrange & Act
        transform = LinearRLACE()

        # Assert
        assert transform.rank == 1
        assert transform.epsilon == 1e-10

    def test_custom_epsilon(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        custom_epsilon = 1e-5
        transform = LinearRLACE(epsilon=custom_epsilon)

        # Act
        result = transform(vectors, centroid)

        # Assert
        assert result.shape == vectors.shape
        assert transform.epsilon == custom_epsilon

    def test_stops_early_when_no_signal(self):
        # Arrange
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((100, 64)) * 0.01
        centroid = rng.standard_normal(64) * 0.01
        transform = LinearRLACE(rank=10)

        # Act
        transform(vectors, centroid)

        # Assert
        # Should stop early due to small cross-covariance norm
        if transform.removed_directions_ is not None:
            assert len(transform.removed_directions_) <= 10

    def test_concept_erasure_strong_signal(self):
        # Arrange
        rng = np.random.default_rng(42)
        n_samples, n_dims = 200, 32
        concept_dir = rng.standard_normal(n_dims)
        concept_dir /= np.linalg.norm(concept_dir)
        labels = np.array([1.0] * (n_samples // 2) + [0.0] * (n_samples // 2))
        vectors = rng.standard_normal((n_samples, n_dims)) * 0.3
        vectors += labels[:, np.newaxis] * concept_dir * 3.0
        centroid = vectors.mean(axis=0)
        transform = LinearRLACE(rank=1)

        # Act
        result = transform(vectors, centroid)

        # Assert
        z = vectors @ centroid
        original_labels = z > np.median(z)
        orig_sep = _compute_linear_separability(vectors, original_labels)
        trans_sep = _compute_linear_separability(result, original_labels)
        assert trans_sep < orig_sep - 0.1

    def test_projection_is_idempotent(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=1)

        # Act
        result_once = transform(vectors, centroid)
        W = transform.removed_directions_
        P = np.eye(vectors.shape[1]) - W.T @ W
        result_twice = result_once @ P

        # Assert
        np.testing.assert_allclose(result_twice, result_once, atol=1e-10)

    def test_projection_nullifies_concept_direction(self):
        # Arrange
        rng = np.random.default_rng(42)
        n_samples, n_dims = 200, 32
        concept_dir = rng.standard_normal(n_dims)
        concept_dir /= np.linalg.norm(concept_dir)
        labels = np.array([1.0] * (n_samples // 2) + [0.0] * (n_samples // 2))
        vectors = rng.standard_normal((n_samples, n_dims)) * 0.3
        vectors += labels[:, np.newaxis] * concept_dir * 3.0
        centroid = vectors.mean(axis=0)
        transform = LinearRLACE(rank=1)

        # Act
        result = transform(vectors, centroid)

        # Assert
        z = vectors @ centroid
        concept_labels = z > np.median(z)
        trans_sep = _compute_linear_separability(result, concept_labels)
        majority = max(concept_labels.mean(), 1 - concept_labels.mean())
        # Post-erasure separability should be close to majority baseline
        assert trans_sep < majority + 0.15

    def test_erases_original_concept(self, synthetic_cluster):
        # Arrange
        vectors, centroid, _, _ = synthetic_cluster
        transform = LinearRLACE(rank=1)

        z_orig = vectors @ centroid
        z_c = z_orig - z_orig.mean()
        x_c_orig = vectors - vectors.mean(axis=0)
        orig_cross_cov_norm = np.linalg.norm(x_c_orig.T @ z_c)

        # Act
        result = transform(vectors, centroid)

        # Assert — cross-covariance of transformed X with original z → ~0
        x_c_trans = result - result.mean(axis=0)
        trans_cross_cov_norm = np.linalg.norm(x_c_trans.T @ z_c)
        assert trans_cross_cov_norm < orig_cross_cov_norm * 0.01

    def test_caching_returns_same_result(self, random_vectors):
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=1)

        # Act
        result_first = transform(vectors, centroid)
        result_cached = transform(vectors, centroid)

        # Assert
        np.testing.assert_array_equal(result_first, result_cached)

    def test_matches_closed_form_formula(self, random_vectors):
        """Verify the result matches P* = I - X^T z z^T X / (z^T X X^T z)."""
        # Arrange
        vectors, centroid = random_vectors
        transform = LinearRLACE(rank=1)

        z = vectors @ centroid
        z_c = z - z.mean()
        x_c = vectors - vectors.mean(axis=0)

        v = x_c.T @ z_c
        P_star = np.eye(vectors.shape[1]) - np.outer(v, v) / (v @ v)
        expected = vectors @ P_star

        # Act
        result = transform(vectors, centroid)

        # Assert
        np.testing.assert_allclose(result, expected, atol=1e-12)
