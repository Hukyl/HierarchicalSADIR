from typing import Optional

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements

from .clustering.base import IClusteringAlgorithm
from .dim_reduction import IDimensionalityReducer


class ClusteringWithDimReduction(IClusteringAlgorithm):
    """
    Wrapper that applies dimensionality reduction before clustering.

    This class combines an IDimensionalityReducer and an IClusteringAlgorithm.
    It fits the reducer on the input data, transforms the data, and then fits
    the clustering algorithm on the reduced data.

    Crucially, it exposes cluster centers in the ORIGINAL high-dimensional space,
    ensuring compatibility with search algorithms that operate in the original space.
    """

    def __init__(
        self,
        reducer: IDimensionalityReducer,
        clusterer: IClusteringAlgorithm,
    ):
        """
        Args:
            reducer: Dimensionality reduction algorithm
            clusterer: Clustering algorithm
        """
        self.reducer = reducer
        self.clusterer = clusterer
        self._cluster_centers: Optional[npt.NDArray[np.float64]] = None

    @property
    def cluster_centers(self) -> npt.NDArray[np.float64]:
        """
        Get cluster centers in the ORIGINAL space.
        These are computed by averaging the original vectors for each cluster.
        """
        if self._cluster_centers is None:
            raise ValueError("Cluster centers not yet computed")
        return self._cluster_centers

    @implements
    def calculate_num_clusters(self, n_docs: int) -> int:
        return self.clusterer.calculate_num_clusters(n_docs)

    def _compute_original_centroids(
        self, X: npt.NDArray[np.float64], labels: npt.NDArray[np.int32]
    ) -> None:
        """
        Compute centroids in the original space based on assigned labels.
        """
        unique_labels = np.unique(labels)
        # Exclude noise if present (assuming -1 is noise)
        cluster_labels = unique_labels[unique_labels >= 0]

        if len(cluster_labels) == 0:
            # Fallback if no clusters found
            self._cluster_centers = np.mean(X, axis=0, keepdims=True)
            return

        num_clusters = len(cluster_labels)
        centroids = np.zeros((num_clusters, X.shape[1]), dtype=np.float64)

        for i, label in enumerate(cluster_labels):
            mask = labels == label
            if np.any(mask):
                centroids[label] = np.mean(X[mask], axis=0)

        self._cluster_centers = centroids

    @implements
    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
        # 1. Fit and transform with reducer
        X_red = self.reducer.fit_transform(X)

        # 2. Fit_predict clusterer on reduced data
        labels = self.clusterer.fit_predict(X_red)

        # 3. Compute original centroids
        self._compute_original_centroids(X, labels)

        return labels

    @implements
    def clear_model(self) -> None:
        """
        Clear fitted models in reducer and clusterer to free memory.

        This is useful when running hyperparameter search where many
        instances are created and memory needs to be freed.
        """
        # Clear reducer model
        self.reducer.clear_model()

        # Clear clusterer model
        self.clusterer.clear_model()

        # Clear our own cluster centers
        self._cluster_centers = None
