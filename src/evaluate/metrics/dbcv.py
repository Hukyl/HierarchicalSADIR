"""
Density-Based Clustering Validation (DBCV) Index metric implementation.

DBCV evaluates clustering quality by considering density connectivity within
clusters and density separation between clusters. It is particularly suitable
for density-based clustering algorithms like DBSCAN and HDBSCAN.
Higher values indicate better-defined clusters.
"""

import logging

import numpy as np
import numpy.typing as npt
from kDBCV import DBCV_score

from .base import BaseClusteringMetric

logger = logging.getLogger(__name__)


class DBCVMetric(BaseClusteringMetric):
    """Density-Based Clustering Validation (DBCV) Index clustering evaluation metric."""

    @property
    def name(self) -> str:
        return "dbcv"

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
        Compute DBCV score for embeddings given cluster labels.

        Args:
            embeddings: Document embeddings, shape [n_docs, embedding_dim]
            cluster_labels: Cluster labels for each document, shape [n_docs]
            distance_metric: Distance metric to use. Default is 'cosine'.
                Note: kDBCV uses its own optimized distance computation.

        Returns:
            DBCV score (higher is better, typically ranges from -1 to 1)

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
                "These will be excluded from DBCV computation."
            )

        try:
            # Use kDBCV's optimized DBCV implementation
            # DBCV_score returns (score, per_cluster_scores) tuple
            score, _ = DBCV_score(valid_embeddings, valid_labels)
            return float(score)
        except Exception as e:
            logger.error(f"Error computing DBCV score with kDBCV: {e}")
            raise
