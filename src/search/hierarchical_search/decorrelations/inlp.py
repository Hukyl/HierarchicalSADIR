"""
Iterative Null-space Projection (INLP) for concept erasure.

INLP iteratively:
1. Trains a linear regressor to predict centroid similarity from embeddings
2. Projects embeddings into the regressor's null-space
3. Repeats until the concept is no longer predictable (R² below threshold)

Note: INLP removes more dimensions than necessary (~100-360 iterations typical)
and can over-erase, damaging secondary semantic signal. LEACE is preferred
for production use; INLP is useful for exploration and understanding.

References:
    Ravfogel, S., et al. (2020). Null It Out: Guarding Protected Attributes
    by Iterative Nullspace Projection. ACL 2020.
"""

import threading
from typing import List

import numpy as np
import numpy.typing as npt
import scipy.linalg
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class INLP(IDecorrelateFromCentroid):
    """
    Iterative Null-space Projection for concept erasure.

    This is less efficient than LEACE but provides interpretable "concept
    directions" at each iteration, useful for understanding what's being
    removed.
    """

    def __init__(
        self,
        n_iterations: int = 35,
        regressor_reg: float = 1.0,
        r_squared_threshold: float = 0.01,
        epsilon: float = 1e-10,
    ):
        """
        Initialize INLP.

        Args:
            n_iterations: Maximum number of projection iterations.
            regressor_reg: Regularization for the linear regressor.
            r_squared_threshold: Stop when R² drops below this.
            epsilon: Small value for numerical stability.
        """
        self.n_iterations = n_iterations
        self.regressor_reg = regressor_reg
        self.r_squared_threshold = r_squared_threshold
        self.epsilon = epsilon
        self.projection_directions_: List[npt.NDArray[np.float64]] = []
        # ! The projection matrix is cached per centroid to avoid recomputing
        # ! the iterative INLP training during search. Without caching,
        # ! search-time calls pass a single query vector (1×d), producing a
        # ! degenerate classifier that is both incorrect and extremely slow.
        self._cached_P: dict[bytes, npt.NDArray[np.float64]] = {}
        self._lock = threading.Lock()

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply INLP transformation to iteratively remove centroid concept.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Transformed vectors with centroid concept erased
        """
        centroid_key = centroid.tobytes()

        P = self._cached_P.get(centroid_key)
        if P is not None:
            return vectors @ P.T

        with self._lock:
            # Double-check after acquiring lock
            P = self._cached_P.get(centroid_key)
            if P is not None:
                return vectors @ P.T

            n_samples, n_dims = vectors.shape

            # Continuous similarity to centroid (no binarization)
            z = vectors @ centroid

            # Accumulate rowspace projections for Ben-Israel formula
            rowspace_projections: List[npt.NDArray[np.float64]] = []
            projection_directions: List[npt.NDArray[np.float64]] = []

            for iteration in range(self.n_iterations):
                # Compute current projection via Ben-Israel intersection formula
                if rowspace_projections:
                    Q_so_far = np.sum(rowspace_projections, axis=0)
                    w_basis = scipy.linalg.orth(Q_so_far)
                    P_so_far = np.eye(n_dims) - w_basis @ w_basis.T
                    current_vectors = vectors @ P_so_far.T
                else:
                    current_vectors = vectors.copy()

                # Train linear regressor: w = (X^T X + lambda*I)^{-1} X^T z
                XtX = current_vectors.T @ current_vectors
                XtX_reg = XtX + self.regressor_reg * np.eye(n_dims)
                Xtz = current_vectors.T @ z

                try:
                    w = np.linalg.solve(XtX_reg, Xtz)
                except np.linalg.LinAlgError:
                    break

                # Check if regressor can still explain centroid-aligned variance
                predictions = current_vectors @ w
                ss_res = np.sum((z - predictions) ** 2)
                ss_tot = np.sum((z - np.mean(z)) ** 2)
                r_squared = 1.0 - ss_res / (ss_tot + self.epsilon)
                if r_squared < self.r_squared_threshold:
                    break

                # Compute null-space projection for this direction
                w_norm = w / (np.linalg.norm(w) + self.epsilon)
                projection_directions.append(w_norm.copy())

                # Accumulate rowspace projection: ww^T
                rowspace_projections.append(np.outer(w_norm, w_norm).astype(np.float64))

            # Compute final projection via Ben-Israel formula
            if rowspace_projections:
                Q = np.sum(rowspace_projections, axis=0)
                w_basis = scipy.linalg.orth(Q)
                P = np.eye(n_dims) - w_basis @ w_basis.T
            else:
                P = np.eye(n_dims)

            self._cached_P[centroid_key] = P
            self.projection_directions_ = projection_directions

        return vectors @ P.T

    def __repr__(self) -> str:
        return (
            f"INLP(n_iterations={self.n_iterations}, "
            f"regressor_reg={self.regressor_reg})"
        )
