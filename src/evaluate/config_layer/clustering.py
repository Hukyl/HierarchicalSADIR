"""
Dataset-specific clustering hyperparameter configurations.

This module provides optimized hyperparameter search spaces for different datasets
based on empirical analysis of clustering results.

Usage:
    from src.evaluate.config_layer.clustering import (
        get_clustering_hyperparameters,
        ConfigPurpose,
        DatasetName,
    )

    # Get dataset-specific hyperparameters with enum types (recommended)
    entries = get_clustering_hyperparameters(
        DatasetName.CQADUPSTACK_MERGED,
        n_docs=457199,
        purpose=ConfigPurpose.HYPERPARAMETER_SEARCH,
        n_jobs=10,
    )

    # Convenience: string arguments also accepted
    entries = get_clustering_hyperparameters("scidocs", n_docs=25000)

    # Get full search space regardless of dataset
    entries = get_full_clustering_hyperparameters(n_docs=457199, n_jobs=10)
"""

import logging
from collections.abc import Callable

from src.search.hierarchical_search.clustering import (
    DBSCANClustering,
    HDBSCANClustering,
    IClusteringAlgorithm,
    rsqrt_heuristic,
)

from .base import ConfigPurpose, DatasetName, HyperparameterEntry
from .clustering_composites import (
    KMeansClusteringWithNClusters,
    PCADBSCANClustering,
    PCAHDBSCANClustering,
    PCAKMeansClustering,
    UMAPDBSCANClustering,
    UMAPHDBSCANClustering,
)

logger = logging.getLogger(__name__)


def _compute_n_clusters_range(n_docs: int) -> list[int]:
    """Compute reasonable n_clusters range based on dataset size using RSQRT heuristic."""
    rsqrt_values = rsqrt_heuristic(n_docs)
    n_clusters = sorted(
        {min(max(3, int(round(v))), n_docs) for v in rsqrt_values if v >= 1.0}
        | {
            min(max(10, n_docs // 100), n_docs),
            min(max(10, n_docs // 50), n_docs),
            min(max(10, n_docs // 20), n_docs),
        }
    )
    return n_clusters


def get_full_clustering_hyperparameters(
    n_docs: int, n_jobs: int = -1
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Get the full clustering hyperparameter search space (dataset-agnostic).

    This is a comprehensive search space that works across all datasets but
    may be slow for large datasets or include suboptimal configurations.

    Args:
        n_docs: Number of documents in the dataset
        n_jobs: Number of parallel jobs for clustering algorithms

    Returns:
        List of hyperparameter entries for clustering algorithms
    """
    n_clusters = _compute_n_clusters_range(n_docs)

    return [
        {
            "klass": KMeansClusteringWithNClusters,
            "hyperparameters": {
                "n_clusters": n_clusters,
                "n_init": [10, 50],
                "random_state": [42],
            },
        },
        {
            "klass": HDBSCANClustering,
            "hyperparameters": {
                "min_cluster_size": [
                    5,
                    10,
                    max(10, n_docs // 500),
                    max(10, n_docs // 100),
                    max(10, n_docs // 50),
                ],
                "min_samples": [5, 10, 20, 40, None],
                "cluster_selection_epsilon": [0.0, 0.1, 0.2, 0.3],
                "n_jobs": [n_jobs],
            },
        },
        {
            "klass": DBSCANClustering,
            "hyperparameters": {
                "eps": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
                "min_samples": [3, 5, 10, 15, 20],
                "n_jobs": [n_jobs],
            },
        },
        {
            "klass": PCAKMeansClustering,
            "hyperparameters": {
                "n_components": [5, 10, 15, 32, 64, 128, 192, 256],
                "n_init": [50],
                "n_clusters": n_clusters,
            },
        },
        {
            "klass": PCAHDBSCANClustering,
            "hyperparameters": {
                "n_components": [5, 10, 15, 32, 64, 96, 128],
                "min_cluster_size": [
                    5,
                    10,
                    max(10, n_docs // 200),
                    max(10, n_docs // 100),
                ],
                "min_samples": [3, 5, 10, 20, None],
                "cluster_selection_epsilon": [0.0, 0.1, 0.2],
                "n_jobs": [n_jobs],
            },
        },
        {
            "klass": PCADBSCANClustering,
            "hyperparameters": {
                "n_components": [10, 16, 32, 64],
                "eps": [0.05, 0.1, 0.2, 0.3],
                "min_samples": [3, 5, 10, None],
                "n_jobs": [n_jobs],
            },
        },
        {
            "klass": UMAPHDBSCANClustering,
            "hyperparameters": {
                "n_components": [5, 10, 15, 30, 50, 64, 96, 128],
                "n_neighbors": [5, 10, 15, 30, 50, 75, 100],
                "min_dist": [0.0, 0.01, 0.05, 0.1, 0.2, 0.3],
                "min_cluster_size": [
                    5,
                    10,
                    max(10, n_docs // 100),
                    max(10, n_docs // 50),
                    max(10, n_docs // 20),
                ],
                "min_samples": [3, 5, 10, 15, 20, None],
                "cluster_selection_epsilon": [0.0, 0.1],
                "n_jobs": [n_jobs],
            },
        },
        {
            "klass": UMAPDBSCANClustering,
            "hyperparameters": {
                "n_components": [5, 10, 15, 30, 50, 64],
                "n_neighbors": [10, 15, 30, 50, 75, 100],
                "min_dist": [0.0, 0.01, 0.05, 0.1, 0.2],
                "eps": [0.05, 0.1, 0.2, 0.3],
                "min_samples": [3, 5, 10, None],
                "n_jobs": [n_jobs],
            },
        },
    ]


def _get_default_clustering_hyperparameters(
    n_docs: int,
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
    n_jobs: int = -1,
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Get the default clustering hyperparameter search space.

    This is a balanced search space suitable for most datasets.
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "n_init": [50],
                        "n_clusters": [14],
                        "random_state": [42],
                    },
                },
            ]

        case ConfigPurpose.CORRELATION_ANALYSIS:
            return _get_correlation_analysis_hyperparameters(n_jobs)

        case ConfigPurpose.FULL_EVALUATION:
            # Reuse DECORRELATION_EXPLORATION clustering (narrow, 6 configs).
            # Clustering isn't the variable being studied in full evaluation.
            return _get_default_clustering_hyperparameters(
                n_docs, ConfigPurpose.DECORRELATION_EXPLORATION, n_jobs
            )

        case ConfigPurpose.DECORRELATION_EXPLORATION:
            # Narrow clustering space: 5 configs across different algorithms.
            # Analysis shows n_clusters is the dominant factor for IR quality;
            # clustering quality per se has negligible effect on NDCG.
            # Focus: control n_clusters in the 14-100 sweet spot range.
            return [
                # Plain K-Means: 2 configs (k=14, k=50)
                {
                    "klass": KMeansClusteringWithNClusters,
                    "hyperparameters": {
                        "n_clusters": [14, 50],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA + K-Means: 2 configs (k=28, k=100)
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "n_clusters": [28, 100],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA + HDBSCAN: 1 config (large min_cluster_size for
                # controlled n_clusters)
                {
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "min_cluster_size": [max(50, n_docs // 100)],
                        "min_samples": [None],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
            ]
            # Total: 2 + 2 + 1 = 5 configs

        case ConfigPurpose.HYPERPARAMETER_SEARCH:
            n_clusters = _compute_n_clusters_range(n_docs)
            return [
                {
                    "klass": HDBSCANClustering,
                    "hyperparameters": {
                        "min_cluster_size": [10, 20, 50],
                        "min_samples": [15, None],
                        "cluster_selection_epsilon": [0.0, 0.1],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [32, 64, 96],
                        "min_cluster_size": [10, 20, 50],
                        "min_samples": [5, None],
                        "cluster_selection_epsilon": [0.0, 0.1],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [32, 64, 96],
                        "n_init": [50],
                        "n_clusters": [
                            7,
                            14,
                            21,
                            28,
                            max(10, int(n_docs**0.5)),
                        ],
                        "random_state": [42],
                    },
                },
                {
                    "klass": UMAPHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [15, 30],
                        "n_neighbors": [30, 50],
                        "min_dist": [0.01, 0.1],
                        "min_cluster_size": [10, 20, 50],
                        "min_samples": [5, None],
                        "cluster_selection_epsilon": [0.0, 0.1],
                        "n_jobs": [n_jobs],
                    },
                },
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


def _get_cqadupstack_merged_hyperparameters(
    n_docs: int,
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
    n_jobs: int = -1,
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Get optimized hyperparameters for CQADupstack_merged dataset.

    Dataset characteristics:
    - ~457k documents (12 merged StackExchange communities)
    - 128-dimensional embeddings (HPD-MiniLM-F128)
    - Natural Language Q&A type
    - Uniform density distribution (problematic for density-based clustering)

    Analysis findings (2026-01-15):
    - HDBSCAN fails catastrophically: produces 84k-451k clusters (noise explosion)
    - PCA+K-Means works best: n_clusters=7-14 optimal, silhouette ~0.05-0.08
    - DBSCAN fails: 301k clusters, negative silhouette
    - 12 natural subcommunities suggest n_clusters around 12-14

    Recommendations:
    - Focus on PCA+K-Means (proven effective)
    - If using HDBSCAN, need min_cluster_size >= 500
    - Skip UMAP+HDBSCAN (total failure on this dataset)
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [32],
                        "n_init": [50],
                        "n_clusters": [14],
                        "random_state": [42],
                    },
                },
            ]

        case ConfigPurpose.CORRELATION_ANALYSIS:
            return _get_correlation_analysis_hyperparameters(n_jobs)

        case ConfigPurpose.FULL_EVALUATION:
            return _get_default_clustering_hyperparameters(
                n_docs, ConfigPurpose.DECORRELATION_EXPLORATION, n_jobs
            )

        case ConfigPurpose.DECORRELATION_EXPLORATION:
            # --- 128d (HPD-MiniLM-F128) ---
            # CQADupStack: ~457k docs, 12 StackExchange communities.
            # PCA+KMeans proven effective; HDBSCAN needs very large
            # min_cluster_size to avoid noise explosion on this dataset.
            # PCA(32) is optimal dim for 128d (from EVALUATE analysis).
            return [
                # Plain K-Means: k=14 (matches subcommunities), k=50
                {
                    "klass": KMeansClusteringWithNClusters,
                    "hyperparameters": {
                        "n_clusters": [14, 50],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA(32)+KMeans: proven PCA dim for 128d CQADupStack
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [32],
                        "n_clusters": [14, 28],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA(32)+HDBSCAN: conservative to avoid noise explosion.
                # min_cluster_size ≈ n_docs//100 ≈ 4572.
                {
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [32],
                        "min_cluster_size": [max(50, n_docs // 100)],
                        "min_samples": [None],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
                # PCA(10)+DBSCAN: aggressive reduction. Won for
                # Mahalanobis family in SciDocs 128d IR evaluation.
                {
                    "klass": PCADBSCANClustering,
                    "hyperparameters": {
                        "n_components": [10],
                        "eps": [0.3],
                        "min_samples": [3],
                        "n_jobs": [n_jobs],
                    },
                },
            ]
            # Total: 2 + 2 + 1 + 1 = 6 configs
            # --- 384d (all-MiniLM-L6-v2) ---
            # PCA(96) = 25% of 384d, proportional to PCA(32)/128d.
            # Same structure as 128d for cross-model comparison.
            # return [
            #     {
            #         "klass": KMeansClusteringWithNClusters,
            #         "hyperparameters": {
            #             "n_clusters": [14, 50],
            #             "n_init": [50],
            #             "random_state": [42],
            #         },
            #     },
            #     {
            #         "klass": PCAKMeansClustering,
            #         "hyperparameters": {
            #             "n_components": [96],
            #             "n_clusters": [14, 28],
            #             "n_init": [50],
            #             "random_state": [42],
            #         },
            #     },
            #     {
            #         "klass": PCAHDBSCANClustering,
            #         "hyperparameters": {
            #             "n_components": [96],
            #             "min_cluster_size": [max(50, n_docs // 100)],
            #             "min_samples": [None],
            #             "cluster_selection_epsilon": [0.0],
            #             "n_jobs": [n_jobs],
            #         },
            #     },
            #     {
            #         "klass": PCADBSCANClustering,
            #         "hyperparameters": {
            #             "n_components": [10],
            #             "eps": [0.3],
            #             "min_samples": [3],
            #             "n_jobs": [n_jobs],
            #         },
            #     },
            # ]
            # Total: 2 + 2 + 1 + 1 = 6 configs

        case ConfigPurpose.HYPERPARAMETER_SEARCH:
            return [
                # Priority 1: PCA+K-Means - PROVEN EFFECTIVE for Q&A datasets
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [16, 24, 32, 48, 64],
                        "n_init": [50, 100],
                        "n_clusters": [10, 12, 14, 16, 18, 20, 24, 30],
                        "random_state": [42],
                    },
                },
                # Priority 2: Plain K-Means with explicit cluster counts
                {
                    "klass": KMeansClusteringWithNClusters,
                    "hyperparameters": {
                        "n_clusters": [10, 12, 14, 16, 20, 24, 30, 40, 50],
                        "n_init": [50, 100],
                        "random_state": [42],
                    },
                },
                # Priority 3: HDBSCAN with MUCH larger min_cluster_size
                {
                    "klass": HDBSCANClustering,
                    "hyperparameters": {
                        "min_cluster_size": [100, 200, 500, 1000, 2000],
                        "min_samples": [50, 100, None],
                        "cluster_selection_epsilon": [0.0, 0.05, 0.1],
                        "cluster_selection_method": ["eom", "leaf"],
                        "n_jobs": [n_jobs],
                    },
                },
                # Priority 4: PCA+HDBSCAN with larger min_cluster_size
                {
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [16, 24, 32],
                        "min_cluster_size": [100, 200, 500, 1000],
                        "min_samples": [50, 100, None],
                        "cluster_selection_epsilon": [0.0, 0.05],
                        "cluster_selection_method": ["eom", "leaf"],
                        "n_jobs": [n_jobs],
                    },
                },
                # NOTE: UMAP+HDBSCAN excluded - total failure on this dataset
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


def _get_scidocs_hyperparameters(
    n_docs: int,
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
    n_jobs: int = -1,
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Get optimized hyperparameters for SciDocs dataset.

    Dataset characteristics:
    - ~25k documents (scientific papers)
    - Structured academic content
    - Expected to have clearer cluster structure than Q&A datasets
    """
    match purpose:
        case ConfigPurpose.EVALUATE:
            return [
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "n_init": [50],
                        "n_clusters": [14],
                        "random_state": [42],
                    },
                },
            ]

        case ConfigPurpose.CORRELATION_ANALYSIS:
            return _get_correlation_analysis_hyperparameters(n_jobs)

        case ConfigPurpose.FULL_EVALUATION:
            # Full evaluation: mix of good and bad configs for 128d model.
            return [
                {
                    "klass": KMeansClusteringWithNClusters,
                    "hyperparameters": {
                        "n_clusters": [14, 58],  # 14 good, 58 bad
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "n_clusters": [14, 100],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                {
                    "klass": HDBSCANClustering,
                    "hyperparameters": {
                        "min_cluster_size": [10],
                        "min_samples": [5],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    # Best Silhouette among in the dataset: 0.4098
                    # Best Davies-Bouldin among in the dataset: 0.7875
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [5],
                        "min_cluster_size": [5],
                        "min_samples": [5],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    # Single UMAP+DBSCAN, just for reference
                    "klass": UMAPDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [5],
                        "n_neighbors": [30],
                        "min_dist": [0.01],
                        "eps": [0.3],
                        "min_samples": [5],
                    },
                },
                {
                    # Best UMAP+HDBSCAN from clustering analysis (composite=0.2612)
                    # Low cluster count (~11), nonlinear dim reduction
                    "klass": UMAPHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [30],
                        "n_neighbors": [50],
                        "min_dist": [0.1],
                        "min_cluster_size": [5],
                        "min_samples": [10],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    # Best PCA+DBSCAN from clustering analysis (composite=0.1500)
                    "klass": PCADBSCANClustering,
                    "hyperparameters": {
                        "n_components": [10],
                        "eps": [0.3],
                        "min_samples": [3],
                        "n_jobs": [n_jobs],
                    },
                },
            ]

        case ConfigPurpose.DECORRELATION_EXPLORATION:
            # 5 configs for all-MiniLM-L6-v2 (384d) exploration.
            # Adapted from 384d clustering analysis (2026-01-05) and
            # 128d IR results (2026-02-28).
            #
            # 384d key differences vs 128d:
            # - Weaker clustering (silhouette 0.06-0.09 vs 0.37)
            # - PCA reduction more important
            # - UMAP+HDBSCAN was best clustering algorithm
            return [
                # Plain K-Means k=14: baseline, works at both dimensions.
                {
                    "klass": KMeansClusteringWithNClusters,
                    "hyperparameters": {
                        "n_clusters": [14],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA(64)+KMeans k=14: best composite in 384d clustering
                # analysis (0.3911). PCA(64) reduces 384d → 64d.
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [64],
                        "n_clusters": [14],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA(192)+KMeans k=14: proportional half-dim reduction
                # (192/384 = 50%, analogous to 64/128 for 128d).
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [192],
                        "n_clusters": [14],
                        "n_init": [50],
                        "random_state": [42],
                    },
                },
                # PCA(10)+DBSCAN: won for Mahalanobis family in 128d
                # IR evaluation. Aggressive reduction tests whether
                # density-based + Mahalanobis pairing holds at 384d.
                {
                    "klass": PCADBSCANClustering,
                    "hyperparameters": {
                        "n_components": [10],
                        "eps": [0.3],
                        "min_samples": [3],
                        "n_jobs": [n_jobs],
                    },
                },
                # UMAP(30)+HDBSCAN: best 384d clustering quality
                # (composite=0.3938, 104 clusters). Uses 384d-optimal
                # params from clustering analysis (2026-01-05).
                {
                    "klass": UMAPHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [30],
                        "n_neighbors": [50],
                        "min_dist": [0.01],
                        "min_cluster_size": [256],
                        "min_samples": [10],
                        "cluster_selection_epsilon": [0.0],
                        "n_jobs": [n_jobs],
                    },
                },
            ]

        case ConfigPurpose.HYPERPARAMETER_SEARCH:
            n_clusters = _compute_n_clusters_range(n_docs)
            return [
                {
                    "klass": HDBSCANClustering,
                    "hyperparameters": {
                        "min_cluster_size": [5, 10, 20],
                        "min_samples": [5, 10, None],
                        "cluster_selection_epsilon": [0.0, 0.1],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    "klass": PCAHDBSCANClustering,
                    "hyperparameters": {
                        "n_components": [32, 64, 96],
                        "min_cluster_size": [5, 10, 20],
                        "min_samples": [5, 10, None],
                        "cluster_selection_epsilon": [0.0, 0.1],
                        "n_jobs": [n_jobs],
                    },
                },
                {
                    "klass": PCAKMeansClustering,
                    "hyperparameters": {
                        "n_components": [32, 64, 96],
                        "n_init": [50],
                        "n_clusters": n_clusters,
                        "random_state": [42],
                    },
                },
            ]

        case _:
            raise ValueError(f"Unknown ConfigPurpose: {purpose}")


# Registry of dataset-specific hyperparameter functions
_DATASET_CLUSTERING_HYPERPARAMETERS: dict[
    DatasetName,
    Callable[
        [int, ConfigPurpose, int], list[HyperparameterEntry[IClusteringAlgorithm]]
    ],
] = {
    DatasetName.CQADUPSTACK_MERGED: _get_cqadupstack_merged_hyperparameters,
    DatasetName.SCIDOCS: _get_scidocs_hyperparameters,
}


def get_clustering_hyperparameters(
    dataset_name: DatasetName | str,
    n_docs: int,
    purpose: ConfigPurpose = ConfigPurpose.HYPERPARAMETER_SEARCH,
    n_jobs: int = -1,
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Get dataset-specific clustering hyperparameters.

    Falls back to default hyperparameters if no dataset-specific config exists.

    Args:
        dataset_name: Dataset name as DatasetName enum or string
        n_docs: Number of documents in the dataset
        purpose: Configuration purpose (determines search space size)
        n_jobs: Number of parallel jobs for clustering algorithms

    Returns:
        List of hyperparameter entries for clustering algorithms
    """
    # Accept string for convenience, convert to enum
    logger.info(
        f"Loading clustering hyperparameters for dataset: {dataset_name}"
        f" with purpose: {purpose}"
    )

    if isinstance(dataset_name, str):
        try:
            dataset_name = DatasetName(dataset_name)
        except ValueError:
            logger.warning(f"Unknown dataset: {dataset_name}, using default config")
            return _get_default_clustering_hyperparameters(n_docs, purpose, n_jobs)

    if dataset_name in _DATASET_CLUSTERING_HYPERPARAMETERS:
        return _DATASET_CLUSTERING_HYPERPARAMETERS[dataset_name](
            n_docs, purpose, n_jobs
        )
    return _get_default_clustering_hyperparameters(n_docs, purpose, n_jobs)


def list_available_dataset_configs() -> list[DatasetName]:
    """Return list of datasets with specific hyperparameter configurations."""
    return list(_DATASET_CLUSTERING_HYPERPARAMETERS.keys())


# =============================================================================
# Correlation Analysis Configuration
# =============================================================================


def _get_correlation_analysis_hyperparameters(
    n_jobs: int = -1,
) -> list[HyperparameterEntry[IClusteringAlgorithm]]:
    """
    Internal function for correlation analysis hyperparameters.

    This configuration is designed to produce ~300-400 experiments with wide
    variation in clustering quality to enable meaningful statistical correlation
    analysis between clustering metrics and IR metrics.

    Target: ~87 clustering configs x 4 p-values = ~348 experiments
    """
    return [
        # HDBSCAN: 3 x 3 x 3 = 27 configs
        {
            "klass": HDBSCANClustering,
            "hyperparameters": {
                "min_cluster_size": [5, 20, 100],
                "min_samples": [5, 20, None],
                "cluster_selection_epsilon": [0.0, 0.1, 0.3],
                "n_jobs": [n_jobs],
            },
        },
        # PCA + HDBSCAN: 3 x 3 x 2 x 2 = 36 configs
        {
            "klass": PCAHDBSCANClustering,
            "hyperparameters": {
                "n_components": [15, 64, 128],
                "min_cluster_size": [5, 20, 100],
                "min_samples": [5, None],
                "cluster_selection_epsilon": [0.0, 0.2],
                "n_jobs": [n_jobs],
            },
        },
        # PCA + K-Means: 3 x 6 = 18 configs
        {
            "klass": PCAKMeansClustering,
            "hyperparameters": {
                "n_components": [32, 64, 128],
                "n_init": [50],
                "n_clusters": [7, 14, 28, 50, 100, 200],
                "random_state": [42],
            },
        },
        # Plain K-Means: 6 configs
        {
            "klass": KMeansClusteringWithNClusters,
            "hyperparameters": {
                "n_clusters": [7, 14, 28, 50, 100, 200],
                "n_init": [50],
                "random_state": [42],
            },
        },
    ]
    # Total: 27 + 36 + 18 + 6 = 87 configs
