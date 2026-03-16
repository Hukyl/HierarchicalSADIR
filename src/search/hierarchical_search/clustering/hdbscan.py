from typing import Any, Literal, Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .base import IClusteringAlgorithm

ClusterSelectionMethod = Literal["eom", "leaf", "monocrit"]


class HDBSCANClustering(IClusteringAlgorithm):
    """
    HDBSCAN clustering implementation following IClusteringAlgorithm protocol.

    Wraps fast_hdbscan library to provide a consistent interface.
    HDBSCAN automatically determines the number of clusters and can assign
    noise points (labeled as -1).

    Note: fast_hdbscan is optimized for low-dimensional Euclidean data (2D-20D).
    For high-dimensional data, consider dimensionality reduction first.
    """

    def __init__(
        self,
        min_cluster_size: int = 10,
        min_samples: Optional[int] = None,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: ClusterSelectionMethod = "eom",
        metric: str = "euclidean",
        n_jobs: int = 1,
    ):
        """
        Initialize HDBSCAN clustering algorithm.

        Args:
            min_cluster_size: Minimum size of clusters
            min_samples: Number of samples in a neighborhood for a point to be
                         considered a core point. If None, defaults to min_cluster_size
            cluster_selection_epsilon: Distance threshold for cluster selection
            cluster_selection_method: Method to select clusters. One of "eom", "leaf", "monocrit"
            metric: Distance metric to use (accepted for API compatibility,
                    but fast_hdbscan is optimized for Euclidean distance)
            n_jobs: Number of jobs to run in parallel (accepted for API compatibility,
                    but fast_hdbscan handles parallelism internally)
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples if min_samples is not None else min_cluster_size
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.metric = metric
        self.n_jobs = n_jobs

        self._hdbscan: Optional[Any] = None
        self._cluster_centers: Optional[npt.NDArray[np.float64]] = None

    @property
    def cluster_centers(self) -> npt.NDArray[np.float64]:
        """Get cluster centroids after fitting."""
        if self._cluster_centers is None:
            raise ValueError("Cluster centers not yet computed")
        return self._cluster_centers

    @implements
    def calculate_num_clusters(self, n_docs: int) -> int:
        """
        Estimate the number of clusters for HDBSCAN.

        Since HDBSCAN determines clusters automatically, this provides an estimate
        based on min_cluster_size. The actual number may differ.

        Args:
            n_docs: Number of documents in the corpus

        Returns:
            Estimated number of clusters
        """
        # Estimate: assume clusters are roughly min_cluster_size
        # This is just an estimate for planning purposes
        estimated_clusters = max(1, n_docs // self.min_cluster_size)
        # Cap at reasonable maximum
        return min(estimated_clusters, n_docs)

    def _compute_centroids_and_reassign_noise(
        self, X: npt.NDArray[np.float64], labels: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.int32]:
        """
        Helper to compute centroids and make each noise point its own cluster.

        This preserves the original HDBSCAN clustering structure by not reassigning
        noise points to existing clusters, which can lower clustering quality metrics
        like Silhouette score.
        """
        unique_labels = np.unique(labels)
        cluster_labels = unique_labels[unique_labels >= 0]

        if len(cluster_labels) == 0:
            labels = np.zeros(len(labels), dtype=np.int32)
            self._cluster_centers = np.mean(X, axis=0, keepdims=True)
            return labels

        label_mapping = {
            old_label: new_label for new_label, old_label in enumerate(cluster_labels)
        }
        remapped_labels = np.copy(labels)
        for old_label, new_label in label_mapping.items():
            remapped_labels[labels == old_label] = new_label

        # First, calculate centroids from original clusters (non-noise points only)
        num_original_clusters = len(cluster_labels)
        centroids = np.zeros((num_original_clusters, X.shape[1]), dtype=np.float64)

        for new_label in range(num_original_clusters):
            cluster_mask = remapped_labels == new_label
            if np.any(cluster_mask):
                centroids[new_label] = np.mean(X[cluster_mask], axis=0)

        # Then, make each noise point its own cluster
        noise_mask = remapped_labels == -1
        num_noise = np.sum(noise_mask)

        if num_noise > 0:
            # Assign unique cluster labels to each noise point
            # Starting from the highest existing cluster label + 1
            next_cluster_label = num_original_clusters
            noise_indices = np.where(noise_mask)[0]

            for noise_idx in noise_indices:
                remapped_labels[noise_idx] = next_cluster_label
                next_cluster_label += 1

            # Update centroids to include noise points as their own centroids
            # Each noise point's centroid is itself
            noise_points = X[noise_mask]
            noise_centroids = noise_points  # Each point is its own centroid

            # Combine original centroids with noise point centroids
            all_centroids = np.vstack([centroids, noise_centroids])
            self._cluster_centers = all_centroids
        else:
            # No noise points, just store original centroids
            self._cluster_centers = centroids

        return remapped_labels

    @implements
    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
        """
        Fit HDBSCAN and return cluster labels.
        """
        import fast_hdbscan  # * import here to avoid executing __init__.py code

        self._hdbscan = fast_hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            cluster_selection_method=self.cluster_selection_method,
            # metric=self.metric # fast_hdbscan might not support metric in same way
        )

        labels = self._hdbscan.fit_predict(X).astype(np.int32)
        return self._compute_centroids_and_reassign_noise(X, labels)

    @implements
    def clear_model(self) -> None:
        """
        Clear the fitted HDBSCAN model to free memory.

        This is useful when running hyperparameter search where many
        HDBSCAN instances are created and memory needs to be freed.
        """
        self._hdbscan = None
        self._cluster_centers = None

    def __repr__(self) -> str:
        return (
            f"HDBSCANClustering(min_cluster_size={self.min_cluster_size}, "
            f"min_samples={self.min_samples}, "
            f"cluster_selection_epsilon={self.cluster_selection_epsilon}, "
            f"cluster_selection_method={self.cluster_selection_method!r}, "
            f"metric={self.metric!r}, n_jobs={self.n_jobs})"
        )
