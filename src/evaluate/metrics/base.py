"""
Base interface for clustering evaluation metrics.

This module defines the protocol that all clustering metrics must implement.
"""

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np
import numpy.typing as npt


class IClusteringMetric(Protocol):
    """
    Protocol for clustering evaluation metrics.

    All clustering metrics should implement this interface to ensure
    consistent behavior across different evaluation methods.
    """

    @property
    def higher_is_better(self) -> bool:
        """
        Indicate whether higher scores are better.

        Returns:
            True if higher scores indicate better clustering, False otherwise.
            For example:
            - Silhouette: True (higher is better)
            - Davies-Bouldin: False (lower is better)
        """
        ...

    def compute(
        self,
        embeddings: npt.NDArray[np.float64],
        cluster_labels: npt.NDArray[np.int32],
        distance_metric: str = "cosine",
    ) -> float:
        """
        Compute the metric score for given embeddings and cluster labels.

        Args:
            embeddings: Document embeddings, shape [n_docs, embedding_dim]
            cluster_labels: Cluster labels for each document, shape [n_docs]
            distance_metric: Distance metric to use (e.g., "cosine", "euclidean")

        Returns:
            Metric score (float). Interpretation depends on higher_is_better:
            - If higher_is_better=True: higher scores are better
            - If higher_is_better=False: lower scores are better

        Raises:
            ValueError: If the metric cannot be computed (e.g., insufficient clusters)
        """
        ...


class BaseClusteringMetric(ABC):
    """
    Abstract base class for clustering metrics.

    Provides a convenient base implementation that handles common validation
    and error checking. Concrete metrics should inherit from this class.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the metric."""
        ...

    @property
    @abstractmethod
    def higher_is_better(self) -> bool:
        """Indicate whether higher scores are better."""
        ...

    def _validate_inputs(
        self,
        embeddings: npt.NDArray[np.float64],
        cluster_labels: npt.NDArray[np.int32],
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Validate inputs and filter out noise points and single-point clusters.

        Args:
            embeddings: Document embeddings
            cluster_labels: Cluster labels

        Returns:
            Tuple of (valid_embeddings, valid_labels) with noise points and
            single-point clusters removed

        Raises:
            ValueError: If insufficient clusters or samples
        """

        # Filter out noise points if present (label == -1)
        valid_mask = cluster_labels >= 0
        if not np.all(valid_mask):
            valid_embeddings = embeddings[valid_mask]
            valid_labels = cluster_labels[valid_mask]
        else:
            valid_embeddings = embeddings
            valid_labels = cluster_labels

        # Filter out single-point clusters (clusters with only 1 sample)
        # These cannot be used for metrics that require intra-cluster distances
        cluster_counts = np.bincount(valid_labels)
        multi_point_cluster_mask = cluster_counts[valid_labels] >= 2

        if not np.all(multi_point_cluster_mask):
            valid_embeddings = valid_embeddings[multi_point_cluster_mask]
            valid_labels = valid_labels[multi_point_cluster_mask]

        # Check if we have at least 2 clusters after filtering
        unique_labels = np.unique(valid_labels)
        if len(unique_labels) < 2:
            raise ValueError(
                f"Metric {self.name} requires at least 2 clusters with "
                f"at least 2 samples each, but only {len(unique_labels)} "
                f"such cluster(s) found after filtering."
            )

        # Check if we have at least 2 samples per cluster
        # (should always be true after filtering)
        cluster_counts = np.bincount(valid_labels)
        min_cluster_size = np.min(cluster_counts)
        if min_cluster_size < 2:
            raise ValueError(
                f"Metric {self.name} requires at least 2 samples per cluster, "
                f"but some clusters have fewer samples."
            )

        return valid_embeddings, valid_labels

    @abstractmethod
    def compute(
        self,
        embeddings: npt.NDArray[np.float64],
        cluster_labels: npt.NDArray[np.int32],
        distance_metric: str = "cosine",
    ) -> float:
        """
        Compute the metric score.

        Subclasses should call _validate_inputs() first, then compute the metric.
        """
        ...
