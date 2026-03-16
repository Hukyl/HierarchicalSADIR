from typing import Optional, Protocol

import numpy as np
import numpy.typing as npt
from nipyco.protocols.decorators import implements
from sklearn.cluster import KMeans

from .base import IClusteringAlgorithm


class IClusterNumberHeuristic(Protocol):
    """
    Protocol for cluster number heuristic functions.

    Heuristic functions calculate the number of clusters to use
    based on the number of documents.
    """

    def __call__(self, n_docs: int) -> int:
        """
        Calculate the number of clusters to use for the given number of documents.

        Args:
            n_docs: Number of documents in the corpus

        Returns:
            Number of clusters to form
        """
        ...


def sqrt_heuristic(n_docs: int) -> int:
    """
    Calculate number of clusters using square root heuristic.

    Args:
        n_docs: Number of documents in the corpus

    Returns:
        Number of clusters to form (max(10, sqrt(n_docs)), capped at n_docs)
    """
    n_clusters = max(10, int(np.sqrt(n_docs)))
    return min(n_clusters, n_docs)


def cbrt_heuristic(n_docs: int) -> int:
    """
    Calculate number of clusters using cube root heuristic.

    Args:
        n_docs: Number of documents in the corpus

    Returns:
        Number of clusters to form (max(10, cbrt(n_docs)), capped at n_docs)
    """
    n_clusters = max(10, int(np.cbrt(n_docs)))
    return min(n_clusters, n_docs)


def rsqrt_heuristic(n_docs: int) -> list[float]:
    """
    Calculate number of clusters using RSQRT heuristic.

    RSQRT (Recursive Square Root) heuristic by Carlis and Bruso (2012) provides
    a range of cluster counts based on the number of documents. The heuristic
    calculates x^(2^(-r)) for r = 1, 2, ... until the value falls below 2.25.

    Reference:
        Carlis, J., & Bruso, K. (2012). Rsqrt: An heuristic for estimating the
        number of clusters to report. Electron. Commer. Res. Appl., 11(2), 152-158.

    Args:
        n_docs: Number of documents in the corpus

    Returns:
        List of cluster counts: [x^(2^(-1)), x^(2^(-2)), ..., x^(2^(-r_max))]
        where x^(2^(-r_max)) < 2.25
    """
    r = 1
    outputs = []
    x = float(n_docs)
    while True:
        v = x ** (2 ** (-r))
        outputs.append(v)
        if v < 2.25:
            break
        r += 1
    return outputs


class KMeansClustering(IClusteringAlgorithm):
    """
    KMeans clustering implementation following IClusteringAlgorithm protocol.

    Wraps sklearn's KMeans to provide a consistent interface.
    """

    def __init__(
        self,
        cluster_number_heuristic: IClusterNumberHeuristic,
        random_state: int = 42,
        n_init: int = 10,
    ):
        """
        Initialize KMeans clustering algorithm.

        Args:
            cluster_number_heuristic: Function to calculate number of clusters
                based on number of documents
            random_state: Random seed for reproducibility
            n_init: Number of times the algorithm will be run with different
                    centroid seeds
        """
        self.cluster_number_heuristic = cluster_number_heuristic
        self.random_state = random_state
        self.n_init = n_init

        self._kmeans: Optional[KMeans] = None
        self._cluster_centers: Optional[npt.NDArray[np.float64]] = None

    @property
    def cluster_centers(self) -> npt.NDArray[np.float64]:
        if self._cluster_centers is None:
            raise ValueError("Cluster centers not yet computed")
        return self._cluster_centers

    @implements
    def calculate_num_clusters(self, n_docs: int) -> int:
        """
        Calculate the number of clusters to use for the given number of documents.

        Args:
            n_docs: Number of documents in the corpus

        Returns:
            Number of clusters to form
        """
        return self.cluster_number_heuristic(n_docs)

    @implements
    def fit_predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int32]:
        """
        Fit KMeans and return cluster labels.
        """
        self._kmeans = KMeans(
            n_clusters=self.calculate_num_clusters(len(X)),
            random_state=self.random_state,
            n_init=self.n_init,
            init="k-means++",
        )
        labels = self._kmeans.fit_predict(X).astype(np.int32)
        self._cluster_centers = self._kmeans.cluster_centers_
        return labels

    @implements
    def clear_model(self) -> None:
        """
        Clear the fitted KMeans model to free memory.

        This is useful when running hyperparameter search where many
        KMeans instances are created and memory needs to be freed.
        """
        self._kmeans = None
        self._cluster_centers = None

    def __repr__(self) -> str:
        heuristic_name = getattr(self.cluster_number_heuristic, "__name__", "heuristic")
        return (
            f"KMeansClustering("
            f"cluster_number_heuristic={heuristic_name}, "
            f"random_state={self.random_state}, "
            f"n_init={self.n_init})"
        )
