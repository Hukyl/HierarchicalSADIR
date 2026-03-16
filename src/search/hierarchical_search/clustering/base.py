from typing import Protocol

import numpy as np
import numpy.typing as npt


class IClusteringAlgorithm(Protocol):
    """
    Protocol for clustering algorithms used in hierarchical vector search.

    Clustering algorithms must:
    1. Be instantiated with algorithm-specific parameters
    2. Provide a calculate_num_clusters method to determine cluster count
    3. Provide a fit_predict method that returns cluster labels
    4. Expose cluster_centers_ attribute after fitting
    """

    @property
    def cluster_centers(self) -> npt.NDArray[np.float64]: ...

    def calculate_num_clusters(self, n_docs: int) -> int:
        """
        Calculate the number of clusters to use for the given number of documents.

        Args:
            n_docs: Number of documents in the corpus

        Returns:
            Number of clusters to form
        """
        ...

    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
        """
        Fit the clustering algorithm and return cluster labels.

        Args:
            X: Input data, shape [n_samples, n_features]

        Returns:
            Cluster labels for each sample, shape [n_samples]
        """
        ...

    def clear_model(self) -> None:
        """
        Clear the fitted model to free memory.

        This is useful when running hyperparameter search where many
        instances are created and memory needs to be freed.
        """
        ...
