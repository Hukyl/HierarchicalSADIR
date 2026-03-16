"""
Variance-anticorrelation weighting and selection for secondary semantic signal
extraction.

These methods identify and weight/select embedding dimensions based on their
within-cluster variance and anticorrelation with the centroid similarity signal.
They are novel approaches not derived from the DIME paper (Faggioli et al., 2024).

Formulas:
    importance_d = variance_d^alpha * (1 - correlation_d)^beta
"""

from typing import Literal, Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class VarianceAnticorrelationWeighting(IDecorrelateFromCentroid):
    """
    Variance-anticorrelation weighting for secondary semantic signal extraction.

    Identifies and weights embedding dimensions based on their relevance to
    secondary (non-dominant) semantic attributes using within-cluster variance
    and anticorrelation with centroid similarity.

    Mathematical formulation:
        For each dimension d:
            - variance_d = Var(X[:, d]) within cluster
            - correlation_d = |Cor(X[:, d], X . centroid)|
            - importance_d = variance_d^alpha * (1 - correlation_d)^beta

    The transformed vector: x_tilde = x * sqrt(importance) (element-wise)
    """

    def __init__(
        self,
        variance_power: float = 1.0,
        anticorrelation_power: float = 1.0,
        min_weight: float = 0.01,
        normalize_weights: bool = True,
        epsilon: float = 1e-10,
    ):
        """
        Initialize variance-anticorrelation weighting.

        Args:
            variance_power: Exponent for variance term (alpha). Higher = more
                emphasis on high-variance dimensions.
            anticorrelation_power: Exponent for (1 - correlation) term (beta).
                Higher = stronger suppression of centroid-correlated dimensions.
            min_weight: Minimum weight to prevent complete dimension suppression.
            normalize_weights: Whether to normalize weights to sum to n_dims.
            epsilon: Small value for numerical stability.
        """
        self.variance_power = variance_power
        self.anticorrelation_power = anticorrelation_power
        self.min_weight = min_weight
        self.normalize_weights = normalize_weights
        self.epsilon = epsilon
        self.dimension_weights_: Optional[npt.NDArray[np.float64]] = None

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply variance-anticorrelation dimension weighting.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Weighted vectors emphasizing secondary semantic dimensions
        """
        n_samples, n_dims = vectors.shape

        # Step 1: Compute centroid similarity for each document
        z = vectors @ centroid
        z_centered = z - z.mean()
        z_std = np.sqrt(np.sum(z_centered**2) / n_samples) + self.epsilon

        # Step 2: For each dimension, compute variance and correlation
        x_centered = vectors - vectors.mean(axis=0)

        # Variance of each dimension
        dim_variance = np.var(vectors, axis=0)

        # Correlation of each dimension with centroid similarity
        dim_std = np.sqrt(np.var(vectors, axis=0)) + self.epsilon
        cov_with_z = (x_centered.T @ z_centered) / n_samples
        correlations = np.abs(cov_with_z) / (dim_std * z_std)
        correlations = np.clip(correlations, 0, 1)

        # Step 3: Compute secondary signal importance
        variance_term = np.power(dim_variance + self.epsilon, self.variance_power)
        anticorrelation_term = np.power(
            1 - correlations + self.epsilon, self.anticorrelation_power
        )

        importance = variance_term * anticorrelation_term
        importance = np.maximum(importance, self.min_weight)

        # Step 4: Normalize if requested
        if self.normalize_weights:
            importance = importance * n_dims / (importance.sum() + self.epsilon)

        self.dimension_weights_ = importance

        # Step 5: Apply weighting (square root because similarity uses dot product)
        return vectors * np.sqrt(importance)

    def __repr__(self) -> str:
        return (
            f"VarianceAnticorrelationWeighting(variance_power={self.variance_power}, "
            f"anticorrelation_power={self.anticorrelation_power})"
        )


class VarianceAnticorrelationSelection(IDecorrelateFromCentroid):
    """
    Dimension selection based on variance-anticorrelation importance scores.

    Similar to VarianceAnticorrelationWeighting but performs hard selection:
    only retains dimensions that carry secondary semantic signal, zeroing out
    others.

    This is more aggressive than weighting and may work better when the
    dominant signal is very strong and "leaks" through weighted dimensions.
    """

    def __init__(
        self,
        retain_ratio: float = 0.5,
        selection_criterion: Literal[
            "importance", "variance", "anticorrelation"
        ] = "importance",
        epsilon: float = 1e-10,
    ):
        """
        Initialize variance-anticorrelation selection.

        Args:
            retain_ratio: Fraction of dimensions to retain (0.0 to 1.0).
            selection_criterion: How to rank dimensions for selection.
                - 'importance': variance * (1 - correlation) (default)
                - 'variance': only consider within-cluster variance
                - 'anticorrelation': only consider low correlation with centroid
            epsilon: Small value for numerical stability.
        """
        self.retain_ratio = retain_ratio
        self.selection_criterion = selection_criterion
        self.epsilon = epsilon
        self.selected_dims_: Optional[npt.NDArray[np.intp]] = None

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply variance-anticorrelation dimension selection.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Vectors with only selected dimensions non-zero
        """
        n_samples, n_dims = vectors.shape
        n_retain = max(1, int(n_dims * self.retain_ratio))

        # Compute centroid similarity
        z = vectors @ centroid
        z_centered = z - z.mean()
        z_std = np.sqrt(np.sum(z_centered**2) / n_samples) + self.epsilon

        # Compute dimension statistics
        x_centered = vectors - vectors.mean(axis=0)
        dim_variance = np.var(vectors, axis=0)
        dim_std = np.sqrt(dim_variance) + self.epsilon
        cov_with_z = (x_centered.T @ z_centered) / n_samples
        correlations = np.abs(cov_with_z) / (dim_std * z_std)
        correlations = np.clip(correlations, 0, 1)

        # Compute selection scores based on criterion
        if self.selection_criterion == "importance":
            scores = dim_variance * (1 - correlations)
        elif self.selection_criterion == "variance":
            scores = dim_variance
        elif self.selection_criterion == "anticorrelation":
            scores = 1 - correlations
        else:
            raise ValueError(
                f"Unknown selection_criterion: {self.selection_criterion}"
            )

        # Select top dimensions
        self.selected_dims_ = np.argsort(scores)[-n_retain:]

        # Zero out non-selected dimensions
        result = np.zeros_like(vectors)
        result[:, self.selected_dims_] = vectors[:, self.selected_dims_]

        return result

    def __repr__(self) -> str:
        return (
            f"VarianceAnticorrelationSelection(retain_ratio={self.retain_ratio}, "
            f"selection_criterion='{self.selection_criterion}')"
        )
