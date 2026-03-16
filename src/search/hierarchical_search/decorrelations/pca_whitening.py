"""
PCA Whitening Decorrelation Transform.

Implements Su et al.'s Whitening-k formula applied per-cluster for
hierarchical search. This unifies the former ZCAWhitening (full-rank, no
dim reduction) and MahalanobisPCA (reduced-rank) into a single class
parameterised by ``k_ratio``.

References:
    Su, J., et al. (2021). Whitening Sentence Representations for Better
    Semantics and Faster Retrieval. arXiv:2103.15316
"""

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from scipy.linalg import eigh

from .base import IDecorrelateFromCentroid


class PCAWhitening(IDecorrelateFromCentroid):
    """Per-cluster PCA whitening following Su et al. (2021) Whitening-k.

    Centres vectors on the cluster centroid, projects onto the top-k
    eigenvectors of the intra-cluster covariance, and scales each
    component by the inverse square root of its eigenvalue.

    ``k_ratio=1.0`` preserves full dimensionality (equivalent to Su's
    common whitening).  Lower values perform dimensionality reduction.
    """

    def __init__(self, k_ratio: float = 1.0, epsilon: float = 1e-6):
        if not 0.0 < k_ratio <= 1.0:
            raise ValueError("k_ratio must be in (0.0, 1.0]")
        self.k_ratio = k_ratio
        self.epsilon = epsilon
        # ! The PCA projection and whitening scales are cached per centroid to
        # ! avoid recomputing from a single query vector during search, which
        # ! would produce a rank-1 degenerate covariance.
        self._cached_transform: dict[
            bytes,
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
        ] = {}

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        centered = vectors - centroid
        centroid_key = centroid.tobytes()
        cached = self._cached_transform.get(centroid_key)

        if cached is None:
            n_samples, n_features = centered.shape

            # Covariance with safe denominator for single-sample clusters
            cov = np.dot(centered.T, centered) / max(n_samples - 1, 1)

            # eigh returns eigenvalues in ascending order
            eigenvalues, eigenvectors = eigh(cov)

            # Reverse to descending (largest variance first)
            eigenvalues = eigenvalues[::-1]
            eigenvectors = eigenvectors[:, ::-1]

            # Select top-k components
            k = max(1, int(self.k_ratio * n_features))
            k = min(k, n_features)
            selected_eigenvectors = eigenvectors[:, :k]
            selected_eigenvalues = eigenvalues[:k]

            inv_sqrt_eigenvalues = 1.0 / np.sqrt(
                selected_eigenvalues + self.epsilon
            )

            self._cached_transform[centroid_key] = (
                selected_eigenvectors,
                inv_sqrt_eigenvalues,
            )
        else:
            selected_eigenvectors, inv_sqrt_eigenvalues = cached

        # Su's Whitening-k: (centered @ U_k) * diag(λ_k^(-1/2))
        return (centered @ selected_eigenvectors) * inv_sqrt_eigenvalues

    def __repr__(self) -> str:
        return f"PCAWhitening(k_ratio={self.k_ratio}, epsilon={self.epsilon})"
