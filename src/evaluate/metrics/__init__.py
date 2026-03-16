"""
Clustering evaluation metrics module.

This module provides a registry of clustering evaluation metrics and utilities
for working with them.
"""

import logging
from typing import Dict, List

from .base import IClusteringMetric
from .calinski_harabasz import CalinskiHarabaszMetric
from .davies_bouldin import DaviesBouldinMetric
from .dbcv import DBCVMetric
from .silhouette import SilhouetteMetric

logger = logging.getLogger(__name__)


# Metric registry: maps metric names to metric instances
METRIC_REGISTRY: Dict[str, IClusteringMetric] = {
    "silhouette": SilhouetteMetric(),
    "calinski_harabasz": CalinskiHarabaszMetric(),
    "davies_bouldin": DaviesBouldinMetric(),
    # "dbcv": DBCVMetric(),
}


def get_metric(name: str) -> IClusteringMetric:
    """
    Get a metric instance by name.

    Args:
        name: Metric name (e.g., "silhouette", "calinski_harabasz")

    Returns:
        Metric instance implementing IClusteringMetric

    Raises:
        ValueError: If metric name is not found in registry
    """
    name_lower = name.lower()
    if name_lower not in METRIC_REGISTRY:
        available = ", ".join(METRIC_REGISTRY.keys())
        raise ValueError(f"Unknown metric '{name}'. Available metrics: {available}")
    return METRIC_REGISTRY[name_lower]


def list_metrics() -> List[str]:
    """
    List all available metric names.

    Returns:
        List of metric names
    """
    return list(METRIC_REGISTRY.keys())


def compute_metric(
    metric_name: str,
    embeddings,
    cluster_labels,
    distance_metric: str = "cosine",
) -> float:
    """
    Compute a metric score (convenience function).

    Args:
        metric_name: Name of the metric to compute
        embeddings: Document embeddings, shape [n_docs, embedding_dim]
        cluster_labels: Cluster labels for each document, shape [n_docs]
        distance_metric: Distance metric to use. Default is 'cosine'.

    Returns:
        Metric score

    Raises:
        ValueError: If metric name is not found
    """
    metric = get_metric(metric_name)
    return metric.compute(embeddings, cluster_labels, distance_metric=distance_metric)


__all__ = [
    "METRIC_REGISTRY",
    "get_metric",
    "list_metrics",
    "compute_metric",
    "IClusteringMetric",
    "SilhouetteMetric",
    "CalinskiHarabaszMetric",
    "DaviesBouldinMetric",
    "DBCVMetric",
]
