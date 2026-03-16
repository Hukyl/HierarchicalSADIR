"""
Clustering Hyperparameter Search

This module provides hyperparameter search functionality that supports
multiple clustering evaluation metrics.
"""

import gc
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import numpy.typing as npt

from ...search.hierarchical_search.clustering import IClusteringAlgorithm
from ..config_layer.base import HyperparameterEntry
from ..config_layer.formatting import expand_hyperparameters, stringify_algorithm
from ..metrics import get_metric, list_metrics

logger = logging.getLogger(__name__)


def clustering_hyperparameter_search(
    embeddings: npt.NDArray[np.float64],
    clustering_algorithms: list[HyperparameterEntry[IClusteringAlgorithm]],
    metrics: Optional[List[str]] = None,
    distance_metric: str = "cosine",
) -> List[Dict[str, Any]]:
    """
    Search for best clustering hyperparameters using multiple metrics.

    For each combination of clustering algorithm and hyperparameters:
    1. Fit the clustering algorithm on embeddings
    2. Compute all specified metrics
    3. Return results sorted by primary metric (first in list)

    Args:
        embeddings: Document embeddings, shape [n_docs, embedding_dim]
        clustering_algorithms: List of HyperparameterEntry configs for
            clustering algorithms
        metrics: List of metric names to compute. If None, uses all available metrics.
            The first metric in the list is used for sorting results.
        distance_metric: Distance metric to use for metric computation

    Returns:
        List of result dictionaries, sorted by primary metric.
        Each dictionary contains:
        - 'algorithm': Algorithm name with hyperparameters
        - 'scores': Dict mapping metric names to scores
        - 'n_clusters': Number of clusters found
        - 'n_samples': Number of samples
        - 'n_noise': Number of noise points (if any)
        - 'hyperparameters': Dictionary of hyperparameters used
    """
    logger.info("=" * 80)
    logger.info("CLUSTERING HYPERPARAMETER SEARCH")
    logger.info("=" * 80)
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Distance metric: {distance_metric}")

    # Determine which metrics to compute
    if metrics is None:
        metrics = list_metrics()
    else:
        # Validate metric names
        available_metrics = list_metrics()
        invalid_metrics = [m for m in metrics if m not in available_metrics]
        if invalid_metrics:
            raise ValueError(
                f"Invalid metric names: {invalid_metrics}. "
                f"Available metrics: {available_metrics}"
            )

    logger.info(f"Computing metrics: {', '.join(metrics)}")
    if metrics:
        logger.info(f"Primary metric (for sorting): {metrics[0]}")

    # Expand clustering algorithms with hyperparameter variations
    expanded_algorithms = expand_hyperparameters(clustering_algorithms)

    n_configs = len(expanded_algorithms)
    n_base = len(clustering_algorithms)
    base_names = ", ".join(
        stringify_algorithm(entry["klass"]) for entry in clustering_algorithms
    )
    logger.info(
        f"Testing {n_configs} clustering configurations "
        f"({n_base} base algorithms: {base_names})"
    )

    results = []

    for alg_name, clustering_alg in expanded_algorithms.items():
        logger.info("-" * 80)
        logger.info(f"Testing: {alg_name}")
        logger.info("-" * 80)

        try:
            # Fit clustering algorithm
            cluster_labels = clustering_alg.fit_predict(embeddings)

            # Filter out noise points if present
            valid_mask = cluster_labels >= 0
            n_noise = np.sum(~valid_mask)
            if n_noise > 0:
                logger.warning(f"Found {n_noise} noise points (label == -1)")

            # Check if we have at least 2 clusters
            unique_labels = np.unique(cluster_labels[valid_mask])
            n_clusters = len(unique_labels)

            if n_clusters < 2:
                logger.warning(
                    f"Only {n_clusters} cluster(s) found. Skipping metric computation."
                )
                results.append(
                    {
                        "algorithm": alg_name,
                        "scores": {m: None for m in metrics},
                        "n_clusters": n_clusters,
                        "n_samples": len(embeddings),
                        "n_noise": n_noise,
                        "error": "Insufficient clusters for metric computation",
                    }
                )
                continue

            # Compute all metrics
            valid_embeddings = embeddings[valid_mask]
            valid_labels = cluster_labels[valid_mask]

            scores = {}
            for metric_name in metrics:
                try:
                    metric = get_metric(metric_name)
                    score = metric.compute(
                        valid_embeddings, valid_labels, distance_metric
                    )
                    scores[metric_name] = score
                    logger.info(f"  {metric_name}: {score:.4f}")
                except Exception as e:
                    logger.warning(f"  Failed to compute {metric_name}: {e}")
                    scores[metric_name] = None

            logger.info(f"  Number of clusters: {n_clusters}")
            logger.info(f"  Number of samples: {len(valid_embeddings)}")
            if n_noise > 0:
                logger.info(f"  Noise points: {n_noise}")

            # Extract hyperparameters from algorithm name
            hyperparameters = {}
            if "_" in alg_name:
                # Parse hyperparameters from name
                # Format: "alg_param1=val1_param2=val2"
                parts = alg_name.split("_", 1)
                if len(parts) > 1:
                    param_parts = parts[1].split("_")
                    for param_part in param_parts:
                        if "=" in param_part:
                            key, val_str = param_part.split("=", 1)
                            # Try to convert to appropriate type
                            try:
                                if "." in val_str:
                                    val = float(val_str)
                                else:
                                    val = int(val_str)
                            except ValueError:
                                val = val_str
                            hyperparameters[key] = val

            results.append(
                {
                    "algorithm": alg_name,
                    "scores": scores,
                    "n_clusters": n_clusters,
                    "n_samples": len(valid_embeddings),
                    "n_noise": n_noise,
                    "hyperparameters": hyperparameters,
                }
            )

            # Clear fitted models to free memory
            # This is critical for UMAP and HDBSCAN which store large
            # intermediate structures
            clustering_alg.clear_model()

            # Force garbage collection periodically to help free memory
            # Only do this every 10 configurations to avoid performance impact
            if len(results) % 10 == 0:
                gc.collect()

        except Exception as e:
            logger.error(f"Error testing {alg_name}: {e}")
            results.append(
                {
                    "algorithm": alg_name,
                    "scores": {m: None for m in metrics},
                    "error": str(e),
                }
            )
            # Still try to clear models even on error
            try:
                clustering_alg.clear_model()
            except Exception:
                pass

    # Sort by primary metric (first in list), handling None values
    if metrics:
        primary_metric = metrics[0]
        primary_metric_obj = get_metric(primary_metric)

        def sort_key(x):
            scores_dict = x.get("scores", {})
            score = scores_dict.get(primary_metric)
            if score is not None:
                # For metrics where higher is better, use score as-is
                # For metrics where lower is better, negate the score
                if primary_metric_obj.higher_is_better:
                    return score
                else:
                    return -score
            return float("-inf")

        results.sort(key=sort_key, reverse=True)

    logger.info("=" * 80)
    logger.info("HYPERPARAMETER SEARCH SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total configurations tested: {len(results)}")
    if results and metrics:
        primary_metric = metrics[0]
        best = results[0]
        best_scores = best.get("scores", {})
        primary_score = best_scores.get(primary_metric)

        if primary_score is not None:
            logger.info(f"\nBest configuration (by {primary_metric}):")
            logger.info(f"  Algorithm: {best['algorithm']}")
            logger.info(f"  {primary_metric}: {primary_score:.4f}")
            for metric_name in metrics[1:]:  # Show other metrics too
                score = best_scores.get(metric_name)
                if score is not None:
                    logger.info(f"  {metric_name}: {score:.4f}")
            logger.info(f"  Number of clusters: {best['n_clusters']}")
            logger.info(f"  Number of samples: {best['n_samples']}")

    return results
