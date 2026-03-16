"""
Mahalanobis Distance-Based Decorrelation Transforms.

This module provides Mahalanobis distance-based transformations for decorrelating
document embeddings within hierarchical clusters. These transforms account for
correlations between dimensions and normalize variance, making them theoretically
well-suited for semantic attribute disentanglement.

The key insight is that Mahalanobis distance equals Euclidean distance in a
whitened space where the covariance is identity. By transforming embeddings
this way, we can better reveal secondary semantic attributes after removing
the dominant centroid signal.

References:
    Kessy, A., Lewin, A., & Strimmer, K. (2018). Optimal whitening and
    decorrelation. The American Statistician, 72(4), 309-314.

    Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-
    dimensional covariance matrices. Journal of Multivariate Analysis, 88(2).

    Su, J., et al. (2021). Whitening Sentence Representations for Better
    Semantics and Faster Retrieval. arXiv:2103.15316
"""

from typing import Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from scipy.linalg import eigh

from .base import IDecorrelateFromCentroid


class _MahalanobisBase:
    """Base class for Mahalanobis-based decorrelation transforms.

    Provides shared covariance computation that is safe for degenerate cases
    (e.g., single-sample clusters produced by HDBSCAN).
    """

    @staticmethod
    def _safe_covariance(
        centered: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Compute sample covariance with safe denominator.

        Uses ``max(n_samples - 1, 1)`` instead of ``ddof=1`` to avoid
        division by zero when a cluster contains only one sample.  With a
        single sample ``n - 1 = 0``, and ``np.cov(..., ddof=1)`` produces
        NaN/inf values that propagate into the eigendecomposition and crash
        ``eigh``.  Clamping the denominator to 1 yields a zero covariance
        matrix for the single-sample case, which the downstream epsilon
        regularisation turns into ``epsilon * I`` — a well-conditioned
        matrix that ``eigh`` can decompose without issue.
        """
        n_samples = centered.shape[0]
        return np.dot(centered.T, centered) / max(n_samples - 1, 1)


class MahalanobisShrinkage(_MahalanobisBase, IDecorrelateFromCentroid):
    """
    Mahalanobis whitening with Ledoit-Wolf shrinkage covariance estimation.

    In high-dimensional settings or when cluster sizes are small, the sample
    covariance matrix can be ill-conditioned or singular. Shrinkage regularization
    improves estimation by interpolating between the sample covariance and a
    structured target (scaled identity).

    The shrunk covariance estimator is:
        Sigma_shrunk = (1-alpha)*Sigma_sample + alpha*(trace(Sigma)/d)*I

    where alpha is the shrinkage intensity, automatically determined by the
    Ledoit-Wolf method to minimize mean squared error.

    This is the recommended variant for hierarchical search where cluster sizes
    vary and may be small relative to the embedding dimension.
    """

    def __init__(
        self,
        shrinkage: Optional[float] = None,
        epsilon: float = 1e-5,
    ):
        """
        Initialize Mahalanobis shrinkage transform.

        Args:
            shrinkage: Shrinkage intensity in [0, 1]. If None, computed
                automatically using Ledoit-Wolf formula. Higher values
                regularize more toward spherical covariance.
            epsilon: Regularization constant for numerical stability.
        """
        if shrinkage is not None and not 0 <= shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        self.shrinkage = shrinkage
        self.epsilon = epsilon
        # ! The whitening matrix is cached per centroid to avoid recomputing
        # ! the covariance and eigendecomposition during search. Without caching,
        # ! search-time calls pass a single query vector (1×d), producing a
        # ! rank-1 degenerate covariance that is both incorrect and slow.
        self._cached_whitening: dict[bytes, npt.NDArray[np.float64]] = {}

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply Mahalanobis whitening with shrinkage estimation."""
        centered = vectors - centroid
        centroid_key = centroid.tobytes()
        whitening_matrix = self._cached_whitening.get(centroid_key)

        if whitening_matrix is None:
            n_samples, n_features = centered.shape

            # Compute sample covariance (unbiased estimator)
            sample_cov = self._safe_covariance(centered)

            # Compute shrinkage target: scaled identity matrix
            trace = np.trace(sample_cov)
            target = (trace / n_features) * np.eye(n_features)

            shrinkage = self.shrinkage
            if shrinkage is None:
                shrinkage = self._ledoit_wolf_shrinkage(centered, sample_cov, target)

            # Compute shrunk covariance
            shrunk_cov = (1 - shrinkage) * sample_cov + shrinkage * target

            # Apply ZCA whitening with shrunk covariance
            eigenvalues, eigenvectors = eigh(shrunk_cov)
            inv_sqrt_eigenvalues = 1.0 / np.sqrt(eigenvalues + self.epsilon)
            whitening_matrix = eigenvectors @ np.diag(inv_sqrt_eigenvalues) @ eigenvectors.T
            self._cached_whitening[centroid_key] = whitening_matrix

        return centered @ whitening_matrix

    def _ledoit_wolf_shrinkage(
        self,
        centered: npt.NDArray[np.float64],
        sample_cov: npt.NDArray[np.float64],
        target: npt.NDArray[np.float64],
    ) -> float:
        """Compute optimal Ledoit-Wolf shrinkage intensity."""
        n_samples = centered.shape[0]

        # Squared Frobenius norm of (sample_cov - target)
        delta = sample_cov - target
        delta_norm_sq = np.sum(delta**2)

        if delta_norm_sq < self.epsilon:
            return 1.0  # Covariance already close to target

        # Estimate sum of squared covariances
        X2 = centered**2
        sum_sq_cov = np.sum(np.dot(X2.T, X2)) / (n_samples**2)
        sample_cov_sq = np.sum(sample_cov**2)

        # Optimal shrinkage (Ledoit-Wolf formula)
        shrinkage = (sum_sq_cov - sample_cov_sq / n_samples) / (
            delta_norm_sq * (n_samples - 1) / n_samples
        )
        return float(np.clip(shrinkage, 0.0, 1.0))

    def __repr__(self) -> str:
        shrinkage_str = f"{self.shrinkage}" if self.shrinkage is not None else "auto"
        return (
            f"MahalanobisShrinkage(shrinkage={shrinkage_str}, epsilon={self.epsilon})"
        )


class MahalanobisRobust(_MahalanobisBase, IDecorrelateFromCentroid):
    """
    Robust Mahalanobis transformation resistant to outliers.

    Standard covariance estimation is sensitive to outliers, which can distort
    the whitening transformation. This variant uses iterative reweighting to
    find a subset of "clean" points for covariance estimation.

    Useful when clusters may contain misassigned documents (outliers).
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_iterations: int = 3,
        epsilon: float = 1e-5,
    ):
        """
        Initialize robust Mahalanobis transform.

        Args:
            contamination: Expected proportion of outliers (0 to 0.5).
                Higher values make the estimator more robust but may
                exclude valid data points.
            n_iterations: Number of iterative reweighting steps.
            epsilon: Regularization constant for numerical stability.
        """
        if not 0 <= contamination < 0.5:
            raise ValueError("contamination must be in [0, 0.5)")
        self.contamination = contamination
        self.n_iterations = n_iterations
        self.epsilon = epsilon
        # ! The whitening matrix is cached per centroid to avoid recomputing
        # ! the robust covariance during search. Without caching, search-time
        # ! calls pass a single query vector (1×d), producing a rank-1
        # ! degenerate covariance that is both incorrect and slow.
        self._cached_whitening: dict[bytes, npt.NDArray[np.float64]] = {}

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply robust Mahalanobis transformation."""
        centered = vectors - centroid
        centroid_key = centroid.tobytes()
        whitening_matrix = self._cached_whitening.get(centroid_key)

        if whitening_matrix is None:
            n_samples, n_features = centered.shape

            # Initial covariance estimate
            cov = self._safe_covariance(centered)

            # Iterative reweighting for robust estimation
            subset_size = max(int(n_samples * (1 - self.contamination)), n_features + 1)
            subset_size = min(subset_size, n_samples)

            for _ in range(self.n_iterations):
                # Regularize covariance
                cov_reg = cov + self.epsilon * np.eye(n_features)

                # Compute Mahalanobis distances with current covariance
                try:
                    inv_cov = np.linalg.inv(cov_reg)
                except np.linalg.LinAlgError:
                    break

                md_squared = np.sum((centered @ inv_cov) * centered, axis=1)

                # Select subset with smallest Mahalanobis distances
                indices = np.argsort(md_squared)[:subset_size]
                subset_centered = centered[indices]

                # Recompute covariance from clean subset
                cov = self._safe_covariance(subset_centered)

            # Apply ZCA whitening with robust covariance
            cov_reg = cov + self.epsilon * np.eye(n_features)
            eigenvalues, eigenvectors = eigh(cov_reg)
            inv_sqrt_eigenvalues = 1.0 / np.sqrt(eigenvalues + self.epsilon)
            whitening_matrix = eigenvectors @ np.diag(inv_sqrt_eigenvalues) @ eigenvectors.T
            self._cached_whitening[centroid_key] = whitening_matrix

        return centered @ whitening_matrix

    def __repr__(self) -> str:
        return (
            f"MahalanobisRobust(contamination={self.contamination}, "
            f"n_iterations={self.n_iterations}, epsilon={self.epsilon})"
        )


class MahalanobisResidual(_MahalanobisBase, IDecorrelateFromCentroid):
    """
    Partial Mahalanobis whitening that preserves some original residual structure.

    Full whitening can sometimes remove too much semantic information. This variant
    interpolates between raw residuals (centroid subtraction) and full Mahalanobis
    whitening, providing a tunable trade-off.

    Mathematical formulation:
        z = (1-alpha)(x - mu) + alpha*W(x - mu)
        z = [(1-alpha)I + alpha*W](x - mu)

    where W is the whitening matrix and alpha controls the degree of whitening.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        epsilon: float = 1e-5,
    ):
        """
        Initialize partial Mahalanobis transform.

        Args:
            alpha: Interpolation parameter in [0, 1].
                0 = no whitening (simple centroid subtraction)
                1 = full Mahalanobis whitening
                Recommended range: 0.3-0.7 for semantic search applications.
            epsilon: Regularization constant for numerical stability.
        """
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self.epsilon = epsilon
        # ! The interpolated transformation matrix is cached per centroid to
        # ! avoid recomputing the covariance and eigendecomposition during
        # ! search. Without caching, search-time calls pass a single query
        # ! vector (1×d), producing a rank-1 degenerate covariance that is
        # ! both incorrect and slow.
        self._cached_matrix: dict[bytes, npt.NDArray[np.float64]] = {}

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply partial Mahalanobis whitening."""
        centered = vectors - centroid

        if self.alpha == 0.0:
            return centered

        centroid_key = centroid.tobytes()
        transform_matrix = self._cached_matrix.get(centroid_key)

        if transform_matrix is None:
            n_samples, n_features = centered.shape

            # Compute whitening matrix
            cov = self._safe_covariance(centered)
            eigenvalues, eigenvectors = eigh(cov)
            inv_sqrt_eigenvalues = 1.0 / np.sqrt(eigenvalues + self.epsilon)
            whitening_matrix = eigenvectors @ np.diag(inv_sqrt_eigenvalues) @ eigenvectors.T

            if self.alpha == 1.0:
                transform_matrix = whitening_matrix
            else:
                # Interpolated transformation: (1-alpha)I + alpha*W
                transform_matrix = (1 - self.alpha) * np.eye(
                    n_features
                ) + self.alpha * whitening_matrix

            self._cached_matrix[centroid_key] = transform_matrix

        return centered @ transform_matrix

    def __repr__(self) -> str:
        return f"MahalanobisResidual(alpha={self.alpha}, epsilon={self.epsilon})"


