"""
Least-magnitude DIME-inspired dimension masking for centroid decorrelation.

Inspired by the Magnitude DIME estimator from Faggioli et al. (SIGIR 2024),
this method uses centroid magnitude as a dimension importance estimator.
Unlike the original DIME — which selects query-dependent subspaces to improve
retrieval — this approach removes the top-alpha most centroid-aligned dimensions
to emphasize secondary semantic signals within clusters.

! Was specifically reviewed and designed in this way to be used in our paper.
! DO NOT TOUCH.

References:
    Faggioli, G., et al. (2024). Dimension Importance Estimation for Dense
    Information Retrieval. SIGIR 2024.
"""

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class LeastMagnitudeDIME(IDecorrelateFromCentroid):
    """
    DIME-inspired dimension masking using centroid magnitude as importance.

    Algorithm:
    1. Compute importance_i = |centroid_i| for each dimension
    2. Rank dimensions by descending importance
    3. Zero out the top-alpha fraction (most centroid-aligned dimensions)
    4. Return the masked vectors

    The mask depends only on the centroid, so it is identical for all documents
    in a cluster and for the query when applied during search.

    Args:
        alpha: Fraction of dimensions to remove (0.0 = no-op, 1.0 = zero all).
    """

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be between 0.0 and 1.0, got {alpha}")
        self.alpha = alpha

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply least-magnitude DIME masking.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Vectors with the top-alpha most centroid-important dimensions zeroed
        """
        n_dims = vectors.shape[1]
        n_remove = int(n_dims * self.alpha)

        if n_remove == 0:
            return vectors.copy()

        # Importance = absolute centroid magnitude per dimension
        importance = np.abs(centroid)

        # Indices of the top-alpha most important (largest magnitude) dimensions
        dims_to_remove = np.argsort(importance)[-n_remove:]

        result = vectors.copy()
        result[:, dims_to_remove] = 0.0

        return result

    def __repr__(self) -> str:
        return f"LeastMagnitudeDIME(alpha={self.alpha})"
