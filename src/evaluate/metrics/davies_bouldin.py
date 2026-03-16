"""
Davies-Bouldin Index metric implementation.

The Davies-Bouldin index measures the average similarity ratio of each cluster
with its most similar cluster. Lower values indicate better-defined clusters
with better separation.
"""

import logging

import numpy as np
import numpy.typing as npt
from sklearn.metrics import davies_bouldin_score

from .base import BaseClusteringMetric

logger = logging.getLogger(__name__)


class DaviesBouldinMetric(BaseClusteringMetric):
    """Davies-Bouldin Index clustering evaluation metric."""

    @property
    def name(self) -> str:
        return "davies_bouldin"

    @property
    def higher_is_better(self) -> bool:
        return False  # Lower is better for Davies-Bouldin

    def compute(
        self,
        embeddings: npt.NDArray[np.float64],
        cluster_labels: npt.NDArray[np.int32],
        distance_metric: str = "cosine",
    ) -> float:
        """
        Compute Davies-Bouldin score for embeddings given cluster labels.

        Args:
            embeddings: Document embeddings, shape [n_docs, embedding_dim]
            cluster_labels: Cluster labels for each document, shape [n_docs]
            distance_metric: Distance metric (not used for this metric, but kept
                for interface consistency). Davies-Bouldin uses Euclidean distance.

        Returns:
            Davies-Bouldin score (lower is better)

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
                "These will be excluded from Davies-Bouldin computation."
            )

        # Note: davies_bouldin_score uses Euclidean distance internally
        # It computes the average similarity ratio between clusters
        try:
            score = davies_bouldin_score(valid_embeddings, valid_labels)
            return float(score)
        except Exception as e:
            logger.error(f"Error computing Davies-Bouldin score: {e}")
            raise
