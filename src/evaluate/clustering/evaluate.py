"""
Generic Clustering Evaluation Framework

This module provides generic evaluation functions that support multiple
clustering metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin, DBCV).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ...search.hierarchical_search import HierarchicalVectorSearch
from ...vector_stores.base import IVectorStore
from ...vector_stores.flat.base import FlatVectorStore
from ...vector_stores.max_p.base import MaxPVectorStore
from ..config_layer.clustering_composites import KMeansClusteringWithNClusters
from ..metrics import get_metric, list_metrics

logger = logging.getLogger(__name__)


def extract_embeddings_and_labels(
    vector_store: IVectorStore,
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """
    Extract embeddings, cluster labels, and differential vectors from a vector store.

    Args:
        vector_store: The vector store to extract data from

    Returns:
        Tuple of (embeddings, cluster_labels, differential_vectors)
        - embeddings: Original document embeddings, shape [n_docs, embedding_dim]
        - cluster_labels: Cluster labels for each document, shape [n_docs]
        - differential_vectors: Transformed (decorrelated) vectors,
            shape [n_docs, embedding_dim]. None if the vector store doesn't
            use hierarchical search

    Raises:
        ValueError: If vector store is not built or doesn't use hierarchical search
    """
    # Check if vector store has been built
    if isinstance(vector_store, FlatVectorStore):
        if not vector_store._document_embeddings_list:
            raise ValueError("Vector store has not been built yet")

        # Get embeddings - stack list of arrays into a single array
        if not vector_store._document_embeddings_list:
            raise ValueError("No embeddings found in vector store")
        embeddings = np.vstack(vector_store._document_embeddings_list).astype(
            np.float64
        )

        # Check if using hierarchical search
        vector_search = vector_store.vector_search
        if isinstance(vector_search, HierarchicalVectorSearch):
            if vector_search.cluster_labels is None:
                raise ValueError("Hierarchical search has not been indexed yet")

            cluster_labels = vector_search.cluster_labels
            differential_vectors = vector_search.differential_vectors

            if differential_vectors is None:
                raise ValueError("Differential vectors have not been computed yet")

            return embeddings, cluster_labels, differential_vectors
        else:
            # Not using hierarchical search, no cluster labels
            raise ValueError(
                "Vector store does not use HierarchicalVectorSearch. "
                "Clustering evaluation requires clustering."
            )

    elif isinstance(vector_store, MaxPVectorStore):
        if not vector_store._chunk_embeddings_list:
            raise ValueError("Vector store has not been built yet")

        # Get chunk embeddings - stack list of arrays into a single array
        if not vector_store._chunk_embeddings_list:
            raise ValueError("No embeddings found in vector store")
        embeddings = np.vstack(vector_store._chunk_embeddings_list).astype(np.float64)

        # Check if using hierarchical search
        vector_search = vector_store.vector_search
        if isinstance(vector_search, HierarchicalVectorSearch):
            if vector_search.cluster_labels is None:
                raise ValueError("Hierarchical search has not been indexed yet")

            cluster_labels = vector_search.cluster_labels
            differential_vectors = vector_search.differential_vectors

            if differential_vectors is None:
                raise ValueError("Differential vectors have not been computed yet")

            return embeddings, cluster_labels, differential_vectors
        else:
            # Not using hierarchical search, no cluster labels
            raise ValueError(
                "Vector store does not use HierarchicalVectorSearch. "
                "Clustering evaluation requires clustering."
            )

    else:
        raise ValueError(
            f"Unsupported vector store type: {type(vector_store).__name__}"
        )


def evaluate_clustering(
    vector_store: IVectorStore,
    metrics: Optional[List[str]] = None,
    distance_metric: str = "cosine",
) -> Dict[str, Any]:
    """
    Evaluate clustering using specified metrics.

    This function computes metrics on both original and transformed (decorrelated)
    embeddings. The expectation is that after decorrelation, metric scores should
    change in a way that indicates successful disentanglement of the centroid signal.

    Args:
        vector_store: The vector store to evaluate (must use HierarchicalVectorSearch)
        metrics: List of metric names to compute. If None, computes all available metrics.
            Available metrics: "silhouette", "calinski_harabasz", "davies_bouldin", "dbcv"
        distance_metric: Distance metric to use for metric computation. Default is 'cosine'.

    Returns:
        Dictionary containing:
        - 'original': Dict mapping metric names to scores on original embeddings
        - 'transformed': Dict mapping metric names to scores on transformed embeddings
        - 'differences': Dict mapping metric names to (transformed - original) differences
        - 'n_samples': Number of samples
        - 'n_clusters': Number of clusters
        - 'distance_metric': Distance metric used
    """
    logger.info("Extracting embeddings and cluster labels from vector store...")

    embeddings, cluster_labels, differential_vectors = extract_embeddings_and_labels(
        vector_store
    )

    n_samples = len(embeddings)
    n_clusters = len(np.unique(cluster_labels[cluster_labels >= 0]))

    logger.info(f"Found {n_samples} samples in {n_clusters} clusters")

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

    # Compute metrics on original embeddings
    logger.info("Computing metrics on original embeddings...")
    original_scores = {}
    for metric_name in metrics:
        try:
            metric = get_metric(metric_name)
            score = metric.compute(embeddings, cluster_labels, distance_metric)
            original_scores[metric_name] = score
            logger.info(f"  {metric_name}: {score:.4f}")
        except Exception as e:
            logger.warning(f"  Failed to compute {metric_name}: {e}")
            original_scores[metric_name] = None

    # Compute metrics on transformed embeddings
    logger.info("Computing metrics on transformed (decorrelated) embeddings...")
    transformed_scores = {}
    for metric_name in metrics:
        try:
            metric = get_metric(metric_name)
            score = metric.compute(
                differential_vectors, cluster_labels, distance_metric
            )
            transformed_scores[metric_name] = score
            logger.info(f"  {metric_name}: {score:.4f}")
        except Exception as e:
            logger.warning(f"  Failed to compute {metric_name}: {e}")
            transformed_scores[metric_name] = None

    # Compute differences
    differences = {}
    for metric_name in metrics:
        orig = original_scores.get(metric_name)
        trans = transformed_scores.get(metric_name)
        if orig is not None and trans is not None:
            differences[metric_name] = trans - orig
        else:
            differences[metric_name] = None

    # Log summary
    logger.info("=" * 80)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 80)
    for metric_name in metrics:
        orig = original_scores.get(metric_name)
        trans = transformed_scores.get(metric_name)
        diff = differences.get(metric_name)

        if orig is not None and trans is not None and diff is not None:
            metric = get_metric(metric_name)
            direction = "lower" if metric.higher_is_better else "higher"
            logger.info(f"{metric_name}:")
            logger.info(f"  Original: {orig:.4f}")
            logger.info(f"  Transformed: {trans:.4f}")
            logger.info(f"  Difference: {diff:.4f}")

            # For metrics where higher is better, negative difference is good
            # For metrics where lower is better, positive difference is good
            if metric.higher_is_better:
                if diff < 0:
                    logger.info(
                        f"  ✓ SUCCESS: Transformed score is {direction}, "
                        "indicating successful disentanglement."
                    )
                else:
                    logger.warning(
                        f"  ⚠ WARNING: Transformed score is not {direction}. "
                        "The decorrelation transformation may not have "
                        "effectively removed the centroid signal."
                    )
            else:
                if diff > 0:
                    logger.info(
                        f"  ✓ SUCCESS: Transformed score is {direction}, "
                        "indicating successful disentanglement."
                    )
                else:
                    logger.warning(
                        f"  ⚠ WARNING: Transformed score is not {direction}. "
                        "The decorrelation transformation may not have "
                        "effectively removed the centroid signal."
                    )

    return {
        "original": original_scores,
        "transformed": transformed_scores,
        "differences": differences,
        "n_samples": n_samples,
        "n_clusters": n_clusters,
        "distance_metric": distance_metric,
    }


def evaluate_multiple_stores(
    vector_stores: List[Tuple[str, IVectorStore]],
    metrics: Optional[List[str]] = None,
    distance_metric: str = "cosine",
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate clustering metrics for multiple vector stores.

    Args:
        vector_stores: List of tuples (store_name, vector_store)
        metrics: List of metric names to compute. If None, computes all available metrics.
        distance_metric: Distance metric to use for metric computation

    Returns:
        Dictionary mapping store names to their evaluation results
    """
    results = {}

    for store_name, vector_store in vector_stores:
        logger.info("=" * 80)
        logger.info(f"EVALUATING: {store_name}")
        logger.info("=" * 80)

        try:
            result = evaluate_clustering(
                vector_store, metrics=metrics, distance_metric=distance_metric
            )
            results[store_name] = result
        except Exception as e:
            logger.error(f"Error evaluating {store_name}: {e}")
            results[store_name] = {"error": str(e)}

    return results
