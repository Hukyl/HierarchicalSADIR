"""
Composite clustering class factory for dimensionality reduction + clustering pipelines.

This module provides utilities to dynamically create clustering classes that combine
a dimensionality reducer (PCA/UMAP) with a clustering algorithm (KMeans/HDBSCAN/DBSCAN).

Usage:
    from src.evaluate.config_layer.clustering_composites import (
        create_composite_clustering_class,
        get_clustering_algorithm_classes,
    )

    # Create a PCA+KMeans composite class
    PCAKMeans = create_composite_clustering_class("pca", "kmeans")
    instance = PCAKMeans(n_components=32, n_clusters=10, random_state=42)

    # Get all available clustering algorithm classes
    classes = get_clustering_algorithm_classes()
"""

from src.search.hierarchical_search.clustering import (
    DBSCANClustering,
    HDBSCANClustering,
    IClusteringAlgorithm,
    KMeansClustering,
    sqrt_heuristic,
)
from src.search.hierarchical_search.dim_reduction import (
    PCAReducer,
    UMAPReducer,
)
from src.search.hierarchical_search.dim_reduction_wrapper import (
    ClusteringWithDimReduction,
)

# Define parameter mappings for reducers and clusterers
_REDUCER_PARAMS: dict[str, list[str]] = {
    "pca": ["n_components", "random_state"],
    "umap": [
        "n_components",
        "n_neighbors",
        "min_dist",
        "metric",
        "random_state",
        "n_jobs",
    ],
}

_CLUSTERER_PARAMS: dict[str, list[str]] = {
    "kmeans": ["n_clusters", "random_state", "n_init"],
    "hdbscan": [
        "min_cluster_size",
        "min_samples",
        "cluster_selection_epsilon",
        "cluster_selection_method",
        "metric",
        "n_jobs",
    ],
    "dbscan": ["eps", "min_samples", "metric", "n_jobs"],
}


class KMeansClusteringWithNClusters(KMeansClustering):
    """
    KMeans clustering that accepts n_clusters directly instead of using a heuristic.

    This wrapper allows specifying n_clusters as a hyperparameter for grid search,
    bypassing the cluster_number_heuristic.
    """

    def __init__(
        self,
        n_clusters: int | None = None,
        cluster_number_heuristic=sqrt_heuristic,
        **kwargs,
    ):
        super().__init__(cluster_number_heuristic=cluster_number_heuristic, **kwargs)
        self._fixed_n_clusters = n_clusters

    def calculate_num_clusters(self, n_docs: int) -> int:
        if self._fixed_n_clusters is not None:
            return self._fixed_n_clusters
        return super().calculate_num_clusters(n_docs)


def _create_reducer(reducer_type: str, **kwargs):
    """Create a reducer instance based on type."""
    if reducer_type == "pca":
        return PCAReducer(**kwargs)
    elif reducer_type == "umap":
        # Set optimized defaults for UMAP performance
        # low_memory=False: trades memory for speed (recommended with RAM)
        # init="spectral": faster initialization (UMAP's default)
        umap_defaults = {
            "low_memory": False,
            "init": "spectral",
        }
        # Allow kwargs to override defaults
        umap_defaults.update(kwargs)
        return UMAPReducer(**umap_defaults)
    else:
        raise ValueError(f"Unknown reducer_type: {reducer_type}")


def _create_clusterer(clusterer_type: str, **kwargs):
    """Create a clusterer instance based on type."""
    if clusterer_type == "kmeans":
        # Extract cluster_number_heuristic if provided, otherwise use sqrt_heuristic
        cluster_number_heuristic = kwargs.pop(
            "cluster_number_heuristic", sqrt_heuristic
        )
        return KMeansClusteringWithNClusters(
            cluster_number_heuristic=cluster_number_heuristic, **kwargs
        )
    elif clusterer_type == "hdbscan":
        return HDBSCANClustering(**kwargs)
    elif clusterer_type == "dbscan":
        return DBSCANClustering(**kwargs)
    else:
        raise ValueError(f"Unknown clusterer_type: {clusterer_type}")


def create_composite_clustering_class(
    reducer_type: str | None,
    clusterer_type: str,
) -> type[IClusteringAlgorithm]:
    """
    Factory function to create composite clustering classes dynamically.

    Creates a class that combines a dimensionality reducer (PCA/UMAP) with a
    clustering algorithm (KMeans/HDBSCAN/DBSCAN) wrapped in ClusteringWithDimReduction.

    Args:
        reducer_type: Type of reducer ("pca", "umap", or None for no reduction)
        clusterer_type: Type of clusterer ("kmeans", "hdbscan", "dbscan")

    Returns:
        A class that implements IClusteringAlgorithm and can be instantiated
        with **kwargs that will be split between reducer and clusterer parameters.

    Example:
        >>> PCAKMeansClass = create_composite_clustering_class("pca", "kmeans")
        >>> instance = PCAKMeansClass(n_components=32, n_clusters=10, random_state=42)
    """
    if reducer_type is None:
        raise ValueError("Cannot create composite without reducer")

    # Get parameter sets for this combination
    reducer_param_set = _REDUCER_PARAMS.get(reducer_type, [])
    clusterer_param_set = _CLUSTERER_PARAMS.get(clusterer_type, [])

    if not clusterer_param_set:
        raise ValueError(f"Unknown clusterer_type: {clusterer_type}")

    class CompositeClustering(IClusteringAlgorithm):
        """Dynamically created composite clustering class."""

        def __init__(self, **kwargs):
            # Separate reducer and clusterer parameters
            # Parameters that appear in both sets (like random_state) will be
            # included in both dictionaries automatically
            reducer_kwargs = {k: v for k, v in kwargs.items() if k in reducer_param_set}
            clusterer_kwargs = {
                k: v for k, v in kwargs.items() if k in clusterer_param_set
            }

            # Create reducer and clusterer instances
            reducer = _create_reducer(reducer_type, **reducer_kwargs)
            clusterer = _create_clusterer(clusterer_type, **clusterer_kwargs)

            # Create composite
            self._composite = ClusteringWithDimReduction(
                reducer=reducer, clusterer=clusterer
            )

        @property
        def cluster_centers(self):
            return self._composite.cluster_centers

        def calculate_num_clusters(self, n_docs: int) -> int:
            return self._composite.calculate_num_clusters(n_docs)

        def fit_predict(self, X):
            return self._composite.fit_predict(X)

        def clear_model(self) -> None:
            """Clear fitted models to free memory."""
            self._composite.clear_model()

    # Set a meaningful name for the class
    reducer_name = reducer_type.upper()
    clusterer_name = clusterer_type.capitalize()
    CompositeClustering.__name__ = f"{reducer_name}{clusterer_name}Clustering"
    CompositeClustering.__qualname__ = CompositeClustering.__name__

    return CompositeClustering


# Pre-created composite clustering classes for convenience
PCAKMeansClustering = create_composite_clustering_class("pca", "kmeans")
PCAHDBSCANClustering = create_composite_clustering_class("pca", "hdbscan")
PCADBSCANClustering = create_composite_clustering_class("pca", "dbscan")
UMAPHDBSCANClustering = create_composite_clustering_class("umap", "hdbscan")
UMAPDBSCANClustering = create_composite_clustering_class("umap", "dbscan")
