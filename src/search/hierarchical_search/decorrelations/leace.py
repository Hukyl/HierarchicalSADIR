"""
LEAst-squares Concept Erasure (LEACE) for removing dominant centroid signal.

LEACE computes the mathematically optimal linear projection that:
1. Prevents ANY linear classifier from predicting centroid similarity
2. Minimizes mean squared distance from original embeddings

When the concept Z is a linear function of features X (e.g. Z = X @ c for
dot_product), sigma_xz = Sigma_XX @ c, so the LEACE projection admits an
efficient closed-form simplification: O(n*d) instead of O(n*d^2 + d^3).

References:
    Belrose, N., et al. (2023). LEACE: Perfect linear concept erasure
    in closed form. NeurIPS 2023.
"""

from typing import Literal

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid


class LEACE(IDecorrelateFromCentroid):
    """
    LEAst-squares Concept Erasure for removing dominant centroid signal.

    Provides "linear guardedness": no linear classifier can recover centroid
    information from the transformed vectors. Stronger than orthogonal
    projection, which only removes the mean direction.

    Paper formula (Belrose et al., 2023):
        P* = I - sigma_xz sigma_xz^T Sigma_XX^{-1}
             / (sigma_xz^T Sigma_XX^{-1} sigma_xz)
        r(x) = P*(x - mu_X) + mu_X

    For linear concepts (dot_product, projection) where Z = alpha * X @ c,
    sigma_xz = Sigma_XX @ c_eff. Substituting into the formula:
        w = Sigma_XX^{-1} sigma_xz = c_eff
        norm_factor = Var(Z)
    The whitened LEACE and regression erasure become mathematically identical,
    and the O(n*d^2 + d^3) covariance computation is avoided entirely.

    For non-linear concepts (cosine) with whitening, the full covariance
    approach is required since sigma_xz != Sigma_XX @ c_eff.
    """

    def __init__(
        self,
        concept_type: Literal["dot_product", "cosine", "projection"] = "dot_product",
        whiten: bool = True,
        epsilon: float = 1e-10,
    ):
        """
        Initialize LEACE.

        Args:
            concept_type: How to compute the "concept" (similarity to centroid)
                - 'dot_product': z = x . c (default, most common)
                - 'cosine': z = (x . c) / (||x|| * ||c||)
                - 'projection': z = (x . c) / ||c||^2 (projection length)
            whiten: If True, use full LEACE with Σ_XX whitening (optimal
                across all inner-product norms). If False, use regression
                erasure (optimal only for Euclidean norm).
            epsilon: Small value for numerical stability
        """
        self.concept_type = concept_type
        self.whiten = whiten
        self.epsilon = epsilon

    def _compute_concept(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Compute the concept scores (similarity to centroid)."""
        if self.concept_type == "dot_product":
            return vectors @ centroid

        elif self.concept_type == "cosine":
            centroid_norm = np.sqrt(np.sum(centroid**2)) + self.epsilon
            vector_norms = (
                np.sqrt(np.sum(vectors**2, axis=1, keepdims=True)) + self.epsilon
            )
            return (vectors @ centroid) / (vector_norms.squeeze() * centroid_norm)

        elif self.concept_type == "projection":
            centroid_norm_sq = np.sum(centroid**2) + self.epsilon
            return (vectors @ centroid) / centroid_norm_sq

        else:
            raise ValueError(f"Unknown concept_type: {self.concept_type}")

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply LEACE transformation to remove centroid concept.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Transformed vectors with centroid concept erased
        """
        n_samples = vectors.shape[0]

        # Step 1: Compute concept scores (similarity to centroid)
        z = self._compute_concept(vectors, centroid)

        # Step 2: Center the data
        x_mean = vectors.mean(axis=0)
        z_mean = z.mean()

        x_centered = vectors - x_mean
        z_centered = z - z_mean

        # Step 3: Compute cross-covariance sigma_xz = Cov(X, Z)
        sigma_xz = (x_centered.T @ z_centered) / n_samples

        if self.whiten and self.concept_type == "cosine":
            # Full LEACE with covariance whitening: required only for
            # non-linear concepts where Z involves per-sample norms,
            # so sigma_xz != Sigma_XX @ c_eff and the general formula
            # must be used.
            #
            # Paper formula (Belrose et al., 2023, Theorem 4.2):
            #   P* = I - sigma_xz sigma_xz^T Sigma_XX^{-1}
            #         / (sigma_xz^T Sigma_XX^{-1} sigma_xz)
            #   r(x) = P*(x - mu_X) + mu_X
            #
            # We solve Sigma_XX w = sigma_xz instead of inverting
            # Sigma_XX directly, and add Tikhonov regularization
            # (epsilon * I) for numerical stability.
            # Complexity: O(n*d^2 + d^3)
            sigma_xx = (x_centered.T @ x_centered) / n_samples
            d = vectors.shape[1]
            sigma_xx_reg = sigma_xx + self.epsilon * np.eye(d)
            w = np.linalg.solve(sigma_xx_reg, sigma_xz)
            norm_factor = sigma_xz @ w + self.epsilon
            alphas = x_centered @ w
            return vectors - np.outer(alphas / norm_factor, sigma_xz)

        # Efficient path for linear concepts (dot_product, projection)
        # and for non-whitened regression erasure with any concept type.
        #
        # For linear concepts where Z = alpha * X @ c:
        #   sigma_xz = Cov(X, X @ c_eff) = Sigma_XX @ c_eff
        #   => w = Sigma_XX^{-1} sigma_xz = c_eff  (centroid itself)
        #   => alphas = x_centered @ c_eff = z_centered
        #   => norm_factor = sigma_xz @ c_eff = c_eff^T Sigma_XX c_eff = Var(Z)
        #
        # The full LEACE formula r(x) = x - sigma_xz * alpha / norm
        # collapses to: r(x) = x - sigma_xz * z_centered / Var(Z)
        # which is identical to the regression erasure formula.
        # This avoids O(n*d^2 + d^3) covariance computation entirely,
        # reducing to O(n*d).
        sigma_z = np.sum(z_centered**2) / n_samples + self.epsilon
        return vectors - np.outer(z_centered, sigma_xz / sigma_z)

    def __repr__(self) -> str:
        return (
            f"LEACE(concept_type='{self.concept_type}', "
            f"whiten={self.whiten}, epsilon={self.epsilon})"
        )
