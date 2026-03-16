"""
Combined LEACE + variance-anticorrelation weighting pipeline for secondary
signal extraction.

This two-stage approach:
1. LEACE: Removes the dominant centroid signal with theoretical guarantees
2. Variance-anticorrelation weighting: Weights dimensions by secondary signal
   importance using within-cluster variance and anticorrelation scores

References:
    Belrose, N., et al. (2023). LEACE: Perfect linear concept erasure
    in closed form. NeurIPS 2023.
"""

from typing import Literal

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IDecorrelateFromCentroid
from .leace import LEACE
from .variance_anticorrelation import VarianceAnticorrelationWeighting


class LEACEWithVarianceWeighting(IDecorrelateFromCentroid):
    """
    Combined LEACE + variance-anticorrelation weighting pipeline for secondary
    signal extraction.

    The combination provides both:
    - Linear guardedness (from LEACE): No linear classifier can recover
      centroid info
    - Secondary signal emphasis (from variance-anticorrelation weighting):
      Dimensions carrying secondary semantics are amplified
    """

    def __init__(
        self,
        leace_concept_type: Literal[
            "dot_product", "cosine", "projection"
        ] = "dot_product",
        leace_whiten: bool = True,
        dime_variance_power: float = 1.0,
        dime_anticorrelation_power: float = 1.0,
        epsilon: float = 1e-10,
    ):
        """
        Initialize combined pipeline.

        Args:
            leace_concept_type: Concept type for LEACE (see LEACE docstring).
            leace_whiten: If True, use full LEACE with Sigma_XX whitening.
            dime_variance_power: Variance exponent for weighting.
            dime_anticorrelation_power: Anti-correlation exponent for weighting.
            epsilon: Numerical stability constant.
        """
        self.leace = LEACE(
            concept_type=leace_concept_type, whiten=leace_whiten, epsilon=epsilon
        )
        self.weighting = VarianceAnticorrelationWeighting(
            variance_power=dime_variance_power,
            anticorrelation_power=dime_anticorrelation_power,
            epsilon=epsilon,
        )
        self.epsilon = epsilon

    @implements
    def __call__(
        self,
        vectors: npt.NDArray[np.float64],
        centroid: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """
        Apply LEACE followed by variance-anticorrelation weighting.

        Args:
            vectors: Document embeddings in cluster, shape (n_samples, n_dims)
            centroid: Cluster centroid, shape (n_dims,)

        Returns:
            Transformed vectors with centroid erased and secondary signal emphasized
        """
        # Stage 1: LEACE erasure
        erased = self.leace(vectors, centroid)

        # Stage 2: Variance-anticorrelation weighting on erased vectors
        # Use erased mean as pseudo-centroid for weighting
        pseudo_centroid = erased.mean(axis=0)
        weighted = self.weighting(erased, pseudo_centroid)

        return weighted

    def __repr__(self) -> str:
        return (
            f"LEACEWithVarianceWeighting(leace={self.leace!r}, "
            f"weighting={self.weighting!r})"
        )
