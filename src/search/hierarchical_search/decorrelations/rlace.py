"""
Relaxed Linear Adversarial Concept Erasure (R-LACE) — linear closed-form.

The full R-LACE algorithm (Ravfogel et al., 2022) formulates concept erasure
as a constrained minimax game between a projection matrix P and an adversary w.
When the adversary is restricted to **linear regression**, the game admits a
closed-form solution (Prop. 1 / Theorem 3.1):

    P* = I_d - (X^T z z^T X) / (z^T X X^T z)

which reduces to projecting out the unit cross-covariance direction
v = X_c^T z_c / ||X_c^T z_c||, where z is a continuous concept variable.

This module implements **only the linear closed-form**.  A non-linear adversary
(e.g. MLP) would require the full iterative adversarial game with gradient
descent and constraint projection — see the original codebase at
https://github.com/shauli-ravfogel/rlace-icml for that variant.

For rank > 1 the procedure is applied iteratively: project out the top
cross-covariance direction, recompute on the projected data, and repeat.

References:
    Ravfogel, S., et al. (2022). Linear Adversarial Concept Erasure. ICML 2022.
"""

import threading
from typing import Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class LinearRLACE(IDecorrelateFromCentroid):
    """
    R-LACE with a linear adversary (closed-form solution).

    Computes the optimal rank-k erasure projection analytically via the
    cross-covariance between centred embeddings X_c and the continuous
    concept z = x . centroid (dot-product similarity).

    This is exact for a linear adversary.  For a non-linear adversary the
    full adversarial training loop would be required, which this class does
    not implement.
    """

    def __init__(
        self,
        rank: int = 1,
        epsilon: float = 1e-10,
    ):
        """
        Initialize LinearRLACE.

        Args:
            rank: Number of directions to remove.  For a scalar concept
                (dot-product similarity), the cross-covariance is rank-1
                so rank=1 is theoretically sufficient.  Higher ranks
                iteratively remove residual correlations.
            epsilon: Numerical stability constant.
        """
        self.rank = rank
        self.epsilon = epsilon
        self.removed_directions_: Optional[npt.NDArray[np.float64]] = None
        self._cached_projection: dict[bytes, npt.NDArray[np.float64]] = {}
        self._lock = threading.Lock()

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        centroid_key = centroid.tobytes()
        projection = self._cached_projection.get(centroid_key)

        if projection is not None:
            return vectors @ projection

        with self._lock:
            # Double-check after acquiring lock
            projection = self._cached_projection.get(centroid_key)
            if projection is not None:
                return vectors @ projection

            n_samples, n_dims = vectors.shape

            if n_samples <= 1:
                projection = np.eye(n_dims)
                self._cached_projection[centroid_key] = projection
                self.removed_directions_ = None
                return vectors @ projection

            # Continuous concept: dot-product similarity to centroid
            z = vectors @ centroid
            z_centered = z - z.mean()

            # Edge case: zero variance (zero centroid or constant similarity)
            if z_centered @ z_centered < self.epsilon:
                projection = np.eye(n_dims)
                self._cached_projection[centroid_key] = projection
                self.removed_directions_ = None
                return vectors @ projection

            # Closed-form solution for linear adversary:
            #   P* = I - v v^T / (v^T v)
            # where v = X_c^T z_c.  For rank > 1, iterate.
            directions: list[npt.NDArray[np.float64]] = []
            current_vectors = vectors.copy()

            for _ in range(self.rank):
                x_c = current_vectors - current_vectors.mean(axis=0)
                v = x_c.T @ z_centered
                v_norm_sq = v @ v

                if v_norm_sq < self.epsilon:
                    break

                direction = v / np.sqrt(v_norm_sq)
                directions.append(direction)

                # Project out this direction for the next iteration
                current_vectors -= np.outer(current_vectors @ direction, direction)

            if directions:
                W = np.array(directions)  # (k, d)
                projection = np.eye(n_dims) - W.T @ W
            else:
                projection = np.eye(n_dims)

            self._cached_projection[centroid_key] = projection
            self.removed_directions_ = np.array(directions) if directions else None

        return vectors @ projection

    def __repr__(self) -> str:
        return f"LinearRLACE(rank={self.rank})"


# Backwards-compatible alias — configs and analysis code reference "RLACE".
RLACE = LinearRLACE
