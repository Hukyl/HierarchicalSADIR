import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class OrthogonalDecomposition(IDecorrelateFromCentroid):
    """
    Decompose vectors into component orthogonal to centroid direction.

    Removes the dominant centroid signal by projection.
    """

    def __init__(self, epsilon: float = 1e-10):
        """
        Initialize orthogonal decomposition.

        Args:
            epsilon: Small value to add to centroid norm for numerical stability
        """
        self.epsilon = epsilon

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Apply orthogonal decomposition transformation."""
        # Optimized: Use direct computation instead of np.linalg.norm for better performance
        centroid_norm_val = np.sqrt(np.sum(centroid**2)) + self.epsilon
        centroid_norm = centroid / centroid_norm_val

        # Optimized: Use einsum for projection calculation (can be faster)
        # Compute dot product: vectors @ centroid_norm
        dot_products = np.einsum("ij,j->i", vectors, centroid_norm)
        # Reshape and multiply
        projections = dot_products[:, np.newaxis] * centroid_norm

        # Return orthogonal component (removes centroid influence)
        return vectors - projections

    def __repr__(self) -> str:
        return f"OrthogonalDecomposition(epsilon={self.epsilon})"
