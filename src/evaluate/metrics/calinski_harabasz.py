"""
Calinski-Harabasz Index metric implementation.

The Calinski-Harabasz index (also known as the Variance Ratio Criterion)
measures the ratio of between-cluster dispersion to within-cluster dispersion.
Higher values indicate better-defined clusters.
"""

import logging

import numpy as np
import numpy.typing as npt
from sklearn.metrics import calinski_harabasz_score

from .base import BaseClusteringMetric

logger = logging.getLogger(__name__)


class CalinskiHarabaszMetric(BaseClusteringMetric):
    """Calinski-Harabasz Index clustering evaluation metric."""

    @property
    def name(self) -> str:
        return "calinski_harabasz"

    @property
    def higher_is_better(self) -> bool:
        return True

    def compute(
        self,
        embeddings: npt.NDArray[np.float64],
        cluster_labels: npt.NDArray[np.int32],
        distance_metric: str = "cosine",
    ) -> float:
        """
        Compute Calinski-Harabasz score for embeddings given cluster labels.

        Args:
            embeddings: Document embeddings, shape [n_docs, embedding_dim]
            cluster_labels: Cluster labels for each document, shape [n_docs]
            distance_metric: Distance metric (not used for this metric, but kept
                for interface consistency). Calinski-Harabasz uses Euclidean distance.

        Returns:
            Calinski-Harabasz score (higher is better)

        Raises:
            ValueError: If insufficient clusters or samples
        """
        # Validate inputs and filter noise points
        valid_embeddings, valid_labels = self._validate_inputs(
            embeddings, cluster_labels
        )

        # Check for noise points and log warning
        valid_mask = cluster_labels >= 0
        n_noise = np.sum(~valid_mask)
        if n_noise > 0:
            logger.warning(
                f"Found {n_noise} noise points (label == -1). "
                "These will be excluded from Calinski-Harabasz computation."
            )

        # Note: calinski_harabasz_score uses Euclidean distance internally
        # It computes the ratio of between-cluster to within-cluster variance
        try:
            score = calinski_harabasz_score(valid_embeddings, valid_labels)
            return float(score)
        except Exception as e:
            logger.error(f"Error computing Calinski-Harabasz score: {e}")
            raise
