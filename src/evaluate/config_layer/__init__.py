"""
Configuration layer for hyperparameter search spaces.

This module centralizes configuration for decorrelation transforms and
clustering algorithms, organized by dataset, command type, and purpose.

Usage:
    from src.evaluate.config_layer import (
        # Enums (for strict typing)
        ConfigPurpose,
        DatasetName,
        # Decorrelation config
        get_decorrelation_hyperparameters,
        # Clustering config
        get_clustering_hyperparameters,
        get_full_clustering_hyperparameters,
        # Clustering composite classes
        create_composite_clustering_class,
        KMeansClusteringWithNClusters,
        # Formatting utilities
        expand_hyperparameters,
    )

    # Get decorrelation config (returns list[HyperparameterEntry])
    decorr_entries = get_decorrelation_hyperparameters(
        DatasetName.SCIDOCS, ConfigPurpose.CORRELATION_ANALYSIS
    )

    # Get clustering config (returns list[HyperparameterEntry])
    clustering_entries = get_clustering_hyperparameters(
        "scidocs", n_docs=25000, purpose=ConfigPurpose.HYPERPARAMETER_SEARCH
    )
"""

# Enums and utilities (from base module)
from .base import ConfigPurpose, DatasetName, get_p_values

# Clustering composite classes and utilities
from .clustering_composites import (
    KMeansClusteringWithNClusters,
    PCADBSCANClustering,
    PCAHDBSCANClustering,
    PCAKMeansClustering,
    UMAPDBSCANClustering,
    UMAPHDBSCANClustering,
    create_composite_clustering_class,
)

# Clustering config functions
from .clustering import (
    get_clustering_hyperparameters,
    get_full_clustering_hyperparameters,
    list_available_dataset_configs,
)

# Baseline selection config
from .baseline import (
    BaselineRule,
    CLUSTER_ISOTROPY_BASELINE_RULES,
    WHITENING_BASELINE_RULES,
    resolve_cluster_isotropy_n_clusters,
    resolve_whitening_k_ratio,
    uses_cluster_isotropy_baseline,
    uses_whitening_baseline,
)

# Decorrelation config functions
from .decorrelations import get_decorrelation_hyperparameters

# Formatting utilities
from .formatting import (
    ALGORITHM_NAME_MAP,
    HUMAN_READABLE_NAME_MAP,
    destringify_hyperparameters,
    expand_hyperparameters,
    extract_hyperparameters,
    format_clustering_params,
    format_decorrelation_params,
    get_algorithm_type,
    get_decorrelation_type,
    human_readable_name,
    stringify_algorithm,
    stringify_hyperparameters,
)

__all__ = [
    # Enums and utilities
    "ConfigPurpose",
    "DatasetName",
    "get_p_values",
    # Baseline selection
    "BaselineRule",
    "CLUSTER_ISOTROPY_BASELINE_RULES",
    "WHITENING_BASELINE_RULES",
    "resolve_cluster_isotropy_n_clusters",
    "resolve_whitening_k_ratio",
    "uses_cluster_isotropy_baseline",
    "uses_whitening_baseline",
    # Decorrelation functions
    "get_decorrelation_hyperparameters",
    # Clustering functions
    "get_clustering_hyperparameters",
    "get_full_clustering_hyperparameters",
    "list_available_dataset_configs",
    # Formatting utilities
    "ALGORITHM_NAME_MAP",
    "HUMAN_READABLE_NAME_MAP",
    "destringify_hyperparameters",
    "expand_hyperparameters",
    "extract_hyperparameters",
    "format_clustering_params",
    "format_decorrelation_params",
    "get_algorithm_type",
    "get_decorrelation_type",
    "human_readable_name",
    "stringify_algorithm",
    "stringify_hyperparameters",
    # Clustering composite utilities
    "create_composite_clustering_class",
    # Pre-created clustering classes
    "KMeansClusteringWithNClusters",
    "PCAKMeansClustering",
    "PCAHDBSCANClustering",
    "PCADBSCANClustering",
    "UMAPHDBSCANClustering",
    "UMAPDBSCANClustering",
]
