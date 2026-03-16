"""
Silhouette Index metric implementation.

The Silhouette index measures how similar an object is to its own cluster
compared to other clusters. Scores range from -1 to 1, with higher values
indicating better-defined clusters.
"""

import logging

import numpy as np
import numpy.typing as npt
from sklearn.metrics import silhouette_score

from .base import BaseClusteringMetric

logger = logging.getLogger(__name__)


class SilhouetteMetric(BaseClusteringMetric):
    """Silhouette Index clustering evaluation metric."""

    @property
    def name(self) -> str:
        return "silhouette"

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
        Compute Silhouette score for embeddings given cluster labels.

        For large datasets (>10k samples), uses stratified sampling to
        maintain computational efficiency while preserving result quality.
        Sampling is done proportionally from each cluster to avoid skewing
        results.

        Args:
            embeddings: Document embeddings, shape [n_docs, embedding_dim]
            cluster_labels: Cluster labels for each document, shape [n_docs]
            distance_metric: Distance metric to use. Options: 'cosine',
                'euclidean', etc. Default is 'cosine' for normalized
                embeddings.

        Returns:
            Silhouette score (ranges from -1 to 1)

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
                "These will be excluded from Silhouette computation."
            )

        n_samples = len(valid_embeddings)

        # Apply stratified sampling for large datasets to improve performance
        # Silhouette computation is O(n²), so sampling reduces time
        if n_samples > 10000:
            sample_size = 10000
            logger.info(
                f"Large dataset detected ({n_samples} samples). "
                f"Using stratified sampling with {sample_size} samples "
                f"for Silhouette computation."
            )

            # Stratified sampling: sample proportionally from each cluster
            # This maintains cluster size distribution, avoids biased results
            unique_labels = np.unique(valid_labels)
            indices = []

            for label in unique_labels:
                label_indices = np.where(valid_labels == label)[0]
                cluster_size = len(label_indices)

                # Calculate proportional sample size for this cluster
                # Ensure at least 2 samples per cluster (silhouette requires)
                n_samples_cluster = max(2, int(sample_size * cluster_size / n_samples))
                n_samples_cluster = min(n_samples_cluster, cluster_size)

                # Random sample from this cluster
                sampled_indices = np.random.choice(
                    label_indices,
                    size=n_samples_cluster,
                    replace=False,
                )
                indices.extend(sampled_indices)

            # Convert to array and use sampled data
            indices = np.array(indices)
            sampled_embeddings = valid_embeddings[indices]
            sampled_labels = valid_labels[indices]

            logger.info(
                f"Stratified sampling: selected {len(indices)} samples "
                f"from {len(unique_labels)} clusters"
            )
        else:
            sampled_embeddings = valid_embeddings
            sampled_labels = valid_labels

        try:
            score = silhouette_score(
                sampled_embeddings, sampled_labels, metric=distance_metric
            )
            return float(score)
        except Exception as e:
            logger.error(f"Error computing Silhouette score: {e}")
            raise
