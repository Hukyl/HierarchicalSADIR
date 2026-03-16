"""
BEIR Evaluation Script

This script evaluates both baseline DRES and hierarchical search approaches
on BEIR benchmark datasets.
"""

import logging
import pathlib
import time
from collections import defaultdict
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from ...evaluate.beir.wrapper import VectorStoreBEIREvaluator
from ...evaluate.config_layer.base import HyperparameterEntry
from ...evaluate.config_layer.formatting import (
    expand_hyperparameters,
    stringify_algorithm,
)
from ...ioc_container import (
    flat_cluster_isotropy_vector_store,
    flat_hierarchical_vector_store,
    flat_sequential_vector_store,
    flat_whitening_vector_store,
    max_p_cluster_isotropy_vector_store,
    max_p_hierarchical_vector_search,
    max_p_sequential_vector_store,
    max_p_whitening_vector_store,
)
from ...logutils import log_timing
from ...notifications.email import EmailNotificationService
from ...search.hierarchical_search import (
    HierarchicalVectorSearch,
    IDecorrelateFromCentroid,
)
from ...search.hierarchical_search.clustering import IClusteringAlgorithm

# Clustering classes are passed as types, not imported here
# Decorrelation classes are passed as types, not imported here
from ...vector_stores.base import IVectorStore
from ...vector_stores.flat.base import FlatVectorStore
from ...vector_stores.max_p.base import MaxPVectorStore
from ..clustering.evaluate import extract_embeddings_and_labels
from ..metrics import compute_metric
from .caching.embeddings import EmbeddingCache
from .caching.protocol import IEmbeddingCache
from .datasets import load_dataset
from .export_results import JSONExporter, PerQueryJSONLExporter
from .per_query import evaluate_per_query, mrr_per_query

logger = logging.getLogger(__name__)


def compare_results(
    metrics_dict: Dict[str, Tuple[Dict, Dict, Dict, Dict, Dict]],
) -> pd.DataFrame:
    """
    Compare multiple vector store results.

    Args:
        metrics_dict: Dictionary mapping store names to tuples of
            (ndcg, map, recall, precision, mrr)

    Returns:
        DataFrame with comparison
    """
    # Get all store names
    store_names = list(metrics_dict.keys())

    # Initialize comparison data structure
    comparison_data = {"Metric": []}
    for store_name in store_names:
        comparison_data[store_name] = []

    # Get metric types and k values
    k_values = [1, 3, 5, 10, 100, 1000]
    metric_types = [
        ("NDCG", "NDCG"),
        ("MAP", "MAP"),
        ("Recall", "Recall"),
        ("P", "Precision"),
        ("MRR", "MRR"),
    ]

    # Build comparison data
    for metric_prefix, metric_display_name in metric_types:
        for k in k_values:
            if metric_prefix != "P":
                metric_name = f"{metric_display_name}@{k}"
            else:
                metric_name = f"P@{k}"
            comparison_data["Metric"].append(metric_name)

            # Get score for each store
            for store_name in store_names:
                ndcg, _map, recall, precision, mrr = metrics_dict[store_name]

                # Select the right metric dict
                metric_dict = {
                    "NDCG": ndcg,
                    "MAP": _map,
                    "Recall": recall,
                    "Precision": precision,
                    "MRR": mrr,
                }[metric_display_name]

                score = metric_dict.get(metric_name, 0)
                comparison_data[store_name].append(f"{score:.4f}")

    return pd.DataFrame(comparison_data)


def print_comparison(df_comparison: pd.DataFrame):
    """Print comparison table."""
    logger.info("\n" + "=" * 80)
    logger.info("PERFORMANCE COMPARISON")
    logger.info("=" * 80)
    logger.info("\n" + df_comparison.to_string(index=False))
    logger.info("=" * 80)


# =============================================================================
# Main Execution Function
# =============================================================================


def describe_vector_store(vector_store: IVectorStore) -> str:
    description = f"""Vector store: {vector_store.__class__.__name__}"""
    # Access attributes safely using getattr
    embeddings = getattr(vector_store, "embeddings", None)
    if embeddings is not None:
        description += f"\n- Embeddings: {embeddings.__class__.__name__}"
    vector_search = getattr(vector_store, "vector_search", None)
    if vector_search is not None:
        description += f"\n- Vector search: {vector_search.__class__.__name__}"
    # Only include chunker if it exists (for MaxPVectorStore)
    chunker = getattr(vector_store, "chunker", None)
    if chunker is not None:
        description += f"\n- Chunker: {chunker.__class__.__name__}"
    return description


def _get_vector_store_type(vector_store: IVectorStore) -> type:
    """
    Get the class type of a vector store.

    Args:
        vector_store: The vector store instance

    Returns:
        The class type of the vector store
    """
    return type(vector_store)


def _copy_vector_store_state(source: IVectorStore, target: IVectorStore) -> None:
    """
    Copy embeddings and metadata from source to target vector store.

    This function handles both MaxPVectorStore and FlatVectorStore types.
    After copying, rebuilds the index on the target store.

    Args:
        source: Source vector store (must be built)
        target: Target vector store (will have state copied to it)

    Raises:
        ValueError: If source and target are not the same type
        RuntimeError: If source store has not been built yet
    """
    source_type = _get_vector_store_type(source)
    target_type = _get_vector_store_type(target)

    if source_type != target_type:
        raise ValueError(
            f"Cannot copy state between different vector store types: "
            f"{source_type.__name__} -> {target_type.__name__}"
        )

    # Check if source has been built by checking for embeddings
    if isinstance(source, MaxPVectorStore):
        if not source._chunk_embeddings_list:
            raise RuntimeError("Source vector store has not been built yet")
    elif isinstance(source, FlatVectorStore):
        if not source._document_embeddings_list:
            raise RuntimeError("Source vector store has not been built yet")

    # Copy state based on type
    if isinstance(source, MaxPVectorStore) and isinstance(target, MaxPVectorStore):
        # Copy chunk-level embeddings and metadata
        target._chunk_embeddings_list = [
            emb.copy() for emb in source._chunk_embeddings_list
        ]
        target._chunk_ids = source._chunk_ids.copy()
        target._chunk_to_parent = source._chunk_to_parent.copy()
        # Copy defaultdict properly
        target._parent_to_chunks = defaultdict(list, source._parent_to_chunks)
        target._parent_documents = source._parent_documents.copy()
    elif isinstance(source, FlatVectorStore) and isinstance(target, FlatVectorStore):
        # Copy document-level embeddings and metadata
        target._document_embeddings_list = [
            emb.copy() for emb in source._document_embeddings_list
        ]
        target._document_ids = source._document_ids.copy()
        target._documents = source._documents.copy()

    # Rebuild index on target (no re-embedding)
    target.rebuild_index()


def evaluate(
    base_dir: pathlib.Path,
    vector_stores: List[Tuple[str, IVectorStore, Dict[str, Any] | None]],
    dataset_name: str = "scifact",
    cache_dir: pathlib.Path | None = None,
    export_on_compute: bool = False,
    max_workers: int = 1,
):
    """
    Main execution function for BEIR evaluation.

    Args:
        base_dir: Base directory for BEIR datasets
        vector_stores: List of tuples (store_name, vector_store,
            extra_search_kwargs) to evaluate. extra_search_kwargs can be None
            or a dict with search parameters.
        dataset_name: Name of the BEIR dataset
        cache_dir: Optional directory for caching embeddings. If provided,
            embeddings will be cached and reused across evaluations.
        export_on_compute: If True, export embeddings to cache after computation.
            Only used if cache_dir is provided.
        max_workers: Number of threads for parallel per-query retrieval.
            Defaults to 1 (sequential).
    """
    if not vector_stores:
        raise ValueError("At least one vector store must be provided")

    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Number of vector stores to evaluate: {len(vector_stores)}")
    for store_name, store, extra_kwargs in vector_stores:
        logger.info(f"  - {store_name}: {describe_vector_store(store)}")
        if extra_kwargs:
            logger.info(f"    Extra search kwargs: {extra_kwargs}")

    # Load dataset
    corpus, queries, qrels = load_dataset(dataset_name, base_dir)
    logger.info(f"Corpus size: {len(corpus)} documents")
    logger.info(f"Number of queries: {len(queries)}")

    # Create cache instance if cache_dir is provided
    cache: IEmbeddingCache | None = None
    if cache_dir is not None:
        cache = EmbeddingCache(cache_dir)
        logger.info(f"Embedding cache enabled: {cache_dir}")
        if export_on_compute:
            logger.info(
                "Export on compute enabled: embeddings will be cached after computation"
            )

    # Group vector stores by type to enable embedding reuse
    stores_by_type: Dict[
        type, List[Tuple[str, IVectorStore, Dict[str, Any] | None]]
    ] = {}
    for store_name, vector_store, extra_kwargs in vector_stores:
        store_type = _get_vector_store_type(vector_store)
        if store_type not in stores_by_type:
            stores_by_type[store_type] = []
        stores_by_type[store_type].append((store_name, vector_store, extra_kwargs))

    type_names = [t.__name__ for t in stores_by_type.keys()]
    logger.info(f"Grouped into {len(stores_by_type)} type(s): {type_names}")

    # Store metrics for all vector stores
    all_metrics: Dict[str, Tuple[Dict, Dict, Dict, Dict, Dict]] = {}

    # Process each type group
    for store_type, type_stores in stores_by_type.items():
        logger.info("=" * 80)
        type_name = store_type.__name__
        logger.info(f"PROCESSING TYPE: {type_name} ({len(type_stores)} stores)")
        logger.info("=" * 80)

        # Embed corpus once using the first store of this type
        first_store_name, first_store, first_extra_kwargs = type_stores[0]
        logger.info(f"Embedding corpus once using: {first_store_name}")

        first_evaluator = VectorStoreBEIREvaluator(
            vector_store=first_store,
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            cache=cache,
            dataset_name=dataset_name,
            export_on_compute=export_on_compute,
        )
        first_evaluator.build_vector_store()

        # Evaluate the first store
        logger.info("=" * 80)
        logger.info(f"RUNNING EVALUATION: {first_store_name.upper()}")
        logger.info("=" * 80)
        metrics = first_evaluator.retrieve_and_evaluate(
            max_workers=max_workers, **(first_extra_kwargs or {})
        )
        all_metrics[first_store_name] = metrics

        # For remaining stores of the same type, copy state and rebuild index
        for store_name, vector_store, extra_search_kwargs in type_stores[1:]:
            logger.info("=" * 80)
            logger.info(f"RUNNING EVALUATION: {store_name.upper()}")
            logger.info("=" * 80)
            logger.info(f"Copying embeddings from {first_store_name} (no re-embedding)")

            # Create evaluator with new store
            evaluator = VectorStoreBEIREvaluator(
                vector_store=vector_store,
                corpus=corpus,
                queries=queries,
                qrels=qrels,
                cache=cache,
                dataset_name=dataset_name,
                export_on_compute=export_on_compute,
            )

            # Copy state from first store and rebuild index
            _copy_vector_store_state(first_store, vector_store)
            evaluator._was_built = True  # Mark as built since we copied state

            # Run evaluation
            metrics = evaluator.retrieve_and_evaluate(
                max_workers=max_workers, **(extra_search_kwargs or {})
            )
            all_metrics[store_name] = metrics

    # Compare results if we have multiple stores
    if len(all_metrics) > 1:
        df_comparison = compare_results(all_metrics)
        print_comparison(df_comparison)


# =============================================================================
# Hyperparameter Search Functions
# =============================================================================


def _maybe_warn_long_experiment(
    notification_service: Optional[EmailNotificationService],
    *,
    decorrelation: str,
    clustering: str,
    current_experiment: int,
    total_experiments: int,
    duration_seconds: float,
    threshold: Optional[float],
) -> None:
    """Send a warning email if a single experiment exceeded the threshold."""
    if notification_service is None or threshold is None:
        return
    if duration_seconds < threshold:
        return

    notification_service.send_experiment_duration_warning(
        decorrelation=decorrelation,
        clustering=clustering,
        current_experiment=current_experiment,
        total_experiments=total_experiments,
        duration_seconds=duration_seconds,
    )


def hyperparameter_search(
    base_dir: pathlib.Path,
    dataset_name: str,
    decorrelation_functions: list[HyperparameterEntry[IDecorrelateFromCentroid]],
    clustering_algorithms: list[HyperparameterEntry[IClusteringAlgorithm]],
    p_values: Optional[List[float]] = None,
    run_baseline: bool = True,
    cache_dir: pathlib.Path | None = None,
    export_on_compute: bool = False,
    output_json: Optional[pathlib.Path] = None,
    collect_per_query: bool = False,
    per_query_output: Optional[pathlib.Path] = None,
    notification_service: Optional[EmailNotificationService] = None,
    warning_threshold: Optional[float] = None,
    max_workers: int = 1,
    whitening_k_ratios: list[float] | None = None,
    cluster_isotropy_configs: list[tuple[int, int]] | None = None,
    vector_store_type: Literal["flat", "max_p"] = "max_p",
):
    """
    Hyperparameter search for decorrelation functions, clustering algorithms,
    and p values.

    Strategy:
    1. Embed corpus once using a hierarchical vector store
    2. For each decorrelation function and clustering algorithm combination:
       - Create new HierarchicalVectorSearch with that decorrelation function
         and clustering algorithm
       - Replace vector_search in the store and rebuild index (no re-embedding)
    3. For each p value:
       - Pass p as extra_search_kwargs to similarity_search (no re-indexing)

    Args:
        base_dir: Base directory for BEIR datasets
        dataset_name: Name of the BEIR dataset
        decorrelation_functions: Dictionary of decorrelation function names
            to class types
        clustering_algorithms: Dictionary of clustering algorithm names to
            class types
        p_values: List of p values to test
        decorrelation_hyperparameters: Optional dictionary mapping decorrelation
            function names to dictionaries of hyperparameter names to lists of
            values to test.
        clustering_hyperparameters: Optional dictionary mapping clustering
            algorithm names to dictionaries of hyperparameter names to lists of
            values to test.
        run_baseline: Whether to run baseline evaluation
        cache_dir: Optional directory for caching embeddings.
        export_on_compute: If True, export embeddings to cache after computation.
        output_json: Optional path to export results as JSON file.
        collect_per_query: Whether to collect per-query IR metric scores.
        per_query_output: Path for per-query JSONL file. If None and
            collect_per_query is True, derived from output_json.
        whitening_k_ratios: Optional list of k_ratio values for the global
            whitening baseline (Su et al.'s algorithm applied corpus-wide).
            Requires ``run_baseline=True`` to provide raw embeddings.
        cluster_isotropy_configs: Optional list of (n_clusters, n_pc) tuples
            for the cluster-based isotropy baseline (Rajaee & Pilehvar 2021).
            Requires ``run_baseline=True`` to provide raw embeddings.
        vector_store_type: Type of vector store to use. "max_p" uses
            MaxPVectorStore with document chunking; "flat" uses FlatVectorStore
            without chunking.
    """
    # k values and top_k for retrieval
    _K_VALUES = [1, 3, 5, 10, 100, 1000]
    _TOP_K = max(_K_VALUES)

    logger.info("=" * 80)
    logger.info("HYPERPARAMETER SEARCH")
    logger.info("=" * 80)
    logger.info(f"Dataset: {dataset_name}")

    # Load dataset once
    corpus, queries, qrels = load_dataset(dataset_name, base_dir)
    corpus_size = len(corpus)
    n_queries_count = len(queries)
    logger.info(f"Corpus size: {corpus_size} documents")
    logger.info(f"Number of queries: {n_queries_count}")

    logger.info(f"Vector store type: {vector_store_type}")

    # Create cache instance if cache_dir is provided
    cache: IEmbeddingCache | None = None
    if cache_dir is not None:
        cache = EmbeddingCache(cache_dir)
        logger.info(f"Embedding cache enabled: {cache_dir}")
        if export_on_compute:
            logger.info(
                "Export on compute enabled: embeddings will be cached after computation"
            )

    # Default values
    if p_values is None:
        p_values = [0.2, 0.4, 0.6, 0.8]

    # Resolve per-query output path
    if collect_per_query and per_query_output is None and output_json is not None:
        per_query_output = output_json.with_suffix(".jsonl")

    # Expand decorrelation functions with hyperparameter variations
    expanded_decorrelation_functions = expand_hyperparameters(decorrelation_functions)

    # Expand clustering algorithms with hyperparameter variations
    expanded_clustering_algorithms = expand_hyperparameters(clustering_algorithms)

    logger.info(
        f"Testing {len(expanded_decorrelation_functions)} decorrelation "
        f"function configurations "
        f"({len(decorrelation_functions)} base functions)"
    )
    logger.info(
        "Hyperparameter search enabled for decorrelation functions: "
        + ", ".join(
            [stringify_algorithm(entry["klass"]) for entry in decorrelation_functions]
        )
    )

    logger.info(
        f"Testing {len(expanded_clustering_algorithms)} clustering algorithm "
        f"configurations ({len(clustering_algorithms)} base algorithms)"
    )
    logger.info(
        "Hyperparameter search enabled for clustering algorithms: "
        + ", ".join(
            [stringify_algorithm(entry["klass"]) for entry in clustering_algorithms]
        )
    )
    logger.info(f"Testing {len(p_values)} p values: {p_values}")
    total_experiments = (
        len(expanded_decorrelation_functions)
        * len(expanded_clustering_algorithms)
        * len(p_values)
    )
    logger.info(f"Total experiments: {total_experiments}")
    if collect_per_query:
        logger.info(f"Collecting per-query metrics → {per_query_output}")

    # Create exporters
    json_exporter: JSONExporter | None = None
    if output_json is not None:
        json_exporter = JSONExporter(
            output_json,
            dataset_name=dataset_name,
            corpus_size=corpus_size,
            n_queries=n_queries_count,
            k_values=_K_VALUES,
            collect_per_query=collect_per_query,
            per_query_output=per_query_output,
            total_experiments=total_experiments,
            vector_store_type=vector_store_type,
        )

    pq_exporter: PerQueryJSONLExporter | None = None
    if collect_per_query and per_query_output is not None:
        pq_exporter = PerQueryJSONLExporter(per_query_output)

    # Store all results
    all_results = []

    # Run baseline once if requested
    baseline_metrics = None
    baseline_store: IVectorStore | None = None
    if run_baseline:
        logger.info("=" * 80)
        logger.info("RUNNING BASELINE EVALUATION")
        logger.info("=" * 80)

        if vector_store_type == "max_p":
            baseline_store = max_p_sequential_vector_store(
                chunk_max_workers=max_workers,
            )
        else:
            baseline_store = flat_sequential_vector_store()
        baseline_evaluator = VectorStoreBEIREvaluator(
            vector_store=baseline_store,
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            cache=cache,
            dataset_name=dataset_name,
            export_on_compute=export_on_compute,
        )
        baseline_evaluator.build_vector_store()

        start_t = time.time()
        baseline_results = baseline_evaluator.retrieve(
            top_k=_TOP_K, max_workers=max_workers
        )
        baseline_retrieval_seconds = time.time() - start_t

        baseline_agg, baseline_pq = evaluate_per_query(
            qrels, baseline_results, _K_VALUES
        )
        baseline_mrr_agg, baseline_mrr_pq = mrr_per_query(
            qrels, baseline_results, _K_VALUES
        )
        # Legacy 5-tuple for comparison logging
        baseline_metrics = (
            baseline_agg["ndcg"],
            baseline_agg["map"],
            baseline_agg["recall"],
            baseline_agg["precision"],
            baseline_mrr_agg,
        )
        # Flat ir_metrics dict for JSON export
        baseline_ir_metrics = {
            **baseline_agg["ndcg"],
            **baseline_agg["map"],
            **baseline_agg["recall"],
            **baseline_agg["precision"],
            **baseline_mrr_agg,
        }

        if json_exporter is not None:
            json_exporter.add_baseline(baseline_ir_metrics, baseline_retrieval_seconds)

        if pq_exporter is not None:
            pq_exporter.write_baseline(baseline_pq, baseline_mrr_pq)

    # Run whitening baselines if requested
    if whitening_k_ratios:
        if not run_baseline:
            logger.warning(
                "Skipping whitening baselines: run_baseline=False "
                "(raw embeddings from baseline store are required)"
            )
        else:
            assert baseline_store is not None
            logger.info("=" * 80)
            logger.info("RUNNING WHITENING BASELINES")
            logger.info("=" * 80)
            logger.info(f"Testing k_ratios: {whitening_k_ratios}")

            for k_ratio in whitening_k_ratios:
                logger.info("-" * 80)
                logger.info(f"Whitening baseline: k_ratio={k_ratio}")
                logger.info("-" * 80)

                if vector_store_type == "max_p":
                    whitening_store = max_p_whitening_vector_store(
                        k_ratio=k_ratio, chunk_max_workers=max_workers,
                    )
                else:
                    whitening_store = flat_whitening_vector_store(k_ratio=k_ratio)
                _copy_vector_store_state(baseline_store, whitening_store)

                whitening_evaluator = VectorStoreBEIREvaluator(
                    vector_store=whitening_store,
                    corpus=corpus,
                    queries=queries,
                    qrels=qrels,
                    cache=cache,
                    dataset_name=dataset_name,
                    export_on_compute=export_on_compute,
                )
                whitening_evaluator._was_built = True

                start_t = time.time()
                whitening_results = whitening_evaluator.retrieve(
                    top_k=_TOP_K, max_workers=max_workers
                )
                whitening_retrieval_seconds = time.time() - start_t

                w_agg, w_pq = evaluate_per_query(qrels, whitening_results, _K_VALUES)
                w_mrr_agg, w_mrr_pq = mrr_per_query(qrels, whitening_results, _K_VALUES)

                w_ir_metrics = {
                    **w_agg["ndcg"],
                    **w_agg["map"],
                    **w_agg["recall"],
                    **w_agg["precision"],
                    **w_mrr_agg,
                }

                logger.info(
                    f"Whitening k_ratio={k_ratio}: "
                    f"NDCG@10={w_ir_metrics.get('NDCG@10', 0):.4f}, "
                    f"retrieval={whitening_retrieval_seconds:.2f}s"
                )

                if json_exporter is not None:
                    json_exporter.add_whitening_baseline(
                        k_ratio, w_ir_metrics, whitening_retrieval_seconds
                    )

                if pq_exporter is not None:
                    pq_exporter.write_whitening_baseline(k_ratio, w_pq, w_mrr_pq)

    # Run cluster isotropy baselines (Rajaee & Pilehvar 2021) if requested
    if cluster_isotropy_configs:
        if not run_baseline:
            logger.warning(
                "Skipping cluster isotropy baselines: run_baseline=False "
                "(raw embeddings from baseline store are required)"
            )
        else:
            assert baseline_store is not None
            logger.info("=" * 80)
            logger.info(
                "RUNNING CLUSTER ISOTROPY BASELINES (Rajaee & Pilehvar 2021)"
            )
            logger.info("=" * 80)
            logger.info(f"Testing configs: {cluster_isotropy_configs}")

            for n_clusters, n_pc in cluster_isotropy_configs:
                logger.info("-" * 80)
                logger.info(
                    f"Cluster isotropy baseline: "
                    f"n_clusters={n_clusters}, n_pc={n_pc}"
                )
                logger.info("-" * 80)

                if vector_store_type == "max_p":
                    ci_store = max_p_cluster_isotropy_vector_store(
                        n_clusters=n_clusters,
                        n_pc=n_pc,
                        chunk_max_workers=max_workers,
                    )
                else:
                    ci_store = flat_cluster_isotropy_vector_store(
                        n_clusters=n_clusters, n_pc=n_pc
                    )
                _copy_vector_store_state(baseline_store, ci_store)

                ci_evaluator = VectorStoreBEIREvaluator(
                    vector_store=ci_store,
                    corpus=corpus,
                    queries=queries,
                    qrels=qrels,
                    cache=cache,
                    dataset_name=dataset_name,
                    export_on_compute=export_on_compute,
                )
                ci_evaluator._was_built = True

                start_t = time.time()
                ci_results = ci_evaluator.retrieve(
                    top_k=_TOP_K, max_workers=max_workers
                )
                ci_retrieval_seconds = time.time() - start_t

                ci_agg, ci_pq = evaluate_per_query(
                    qrels, ci_results, _K_VALUES
                )
                ci_mrr_agg, ci_mrr_pq = mrr_per_query(
                    qrels, ci_results, _K_VALUES
                )

                ci_ir_metrics = {
                    **ci_agg["ndcg"],
                    **ci_agg["map"],
                    **ci_agg["recall"],
                    **ci_agg["precision"],
                    **ci_mrr_agg,
                }

                logger.info(
                    f"Cluster isotropy n_clusters={n_clusters}, n_pc={n_pc}: "
                    f"NDCG@10={ci_ir_metrics.get('NDCG@10', 0):.4f}, "
                    f"retrieval={ci_retrieval_seconds:.2f}s"
                )

                if json_exporter is not None:
                    json_exporter.add_cluster_isotropy_baseline(
                        n_clusters=n_clusters,
                        n_pc=n_pc,
                        ir_metrics=ci_ir_metrics,
                        retrieval_seconds=ci_retrieval_seconds,
                    )

                if pq_exporter is not None:
                    pq_exporter.write_cluster_isotropy_baseline(
                        n_clusters=n_clusters,
                        n_pc=n_pc,
                        pq_pytrec=ci_pq,
                        pq_mrr=ci_mrr_pq,
                    )

    # Create hierarchical vector store with first decorrelation function
    # and clustering algorithm. This will be used to embed the corpus once
    first_decorr_name = list(expanded_decorrelation_functions.keys())[0]
    first_decorr_fn = expanded_decorrelation_functions[first_decorr_name]
    first_clust_name = list(expanded_clustering_algorithms.keys())[0]
    first_clust_alg = expanded_clustering_algorithms[first_clust_name]
    if vector_store_type == "max_p":
        hierarchical_store = max_p_hierarchical_vector_search(
            decorrelation_fn=first_decorr_fn,
            clustering_algorithm=first_clust_alg,
            chunk_max_workers=max_workers,
        )
    else:
        hierarchical_store = flat_hierarchical_vector_store(
            decorrelation_fn=first_decorr_fn,
            clustering_algorithm=first_clust_alg,
        )

    # Record embedding model in JSON metadata
    if json_exporter is not None:
        embedding_model = getattr(hierarchical_store.embeddings, "model_name", None)
        if embedding_model is not None:
            json_exporter.embedding_model = embedding_model

    # Embed corpus once
    hierarchical_evaluator = VectorStoreBEIREvaluator(
        vector_store=hierarchical_store,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        cache=cache,
        dataset_name=dataset_name,
        export_on_compute=export_on_compute,
    )
    logger.info("=" * 80)
    logger.info("EMBEDDING CORPUS")
    logger.info("=" * 80)
    hierarchical_evaluator.build_vector_store()

    current_experiment = 0
    complete = False
    # Loop through all decorrelation functions and clustering algorithms
    try:
        for decorr_name, decorr_fn in expanded_decorrelation_functions.items():
            for clust_name, clust_alg in expanded_clustering_algorithms.items():
                logger.info("=" * 80)
                logger.info(
                    f"DECORRELATION FUNCTION: {decorr_name.upper()} | "
                    f"CLUSTERING ALGORITHM: {clust_name.upper()} | "
                    f"EXPERIMENT #{current_experiment}"
                )
                logger.info("=" * 80)

                # Create new HierarchicalVectorSearch with this decorrelation function
                # and clustering algorithm
                new_vector_search = HierarchicalVectorSearch(
                    decorrelate_from_centroid=decorr_fn,
                    clustering_algorithm=clust_alg,
                )

                with log_timing(
                    "Rebuilding index",
                    "Index rebuilt in {:.2f} seconds",
                    logger=logger,
                ) as t_index:
                    # Replace vector_search in the store and rebuild index (no re-embedding!)
                    hierarchical_store.vector_search = new_vector_search
                    hierarchical_store.rebuild_index()

                # Compute clustering metrics after indexing
                try:
                    embeddings, cluster_labels, _ = extract_embeddings_and_labels(
                        hierarchical_store
                    )
                    with log_timing(
                        "Running clustering metrics",
                        "Clustering metrics took {:.2f} seconds",
                        logger=logger,
                    ) as t_cluster:
                        clustering_scores = {
                            "silhouette": compute_metric(
                                "silhouette", embeddings, cluster_labels, "cosine"
                            ),
                            "calinski_harabasz": compute_metric(
                                "calinski_harabasz",
                                embeddings,
                                cluster_labels,
                                "cosine",
                            ),
                            "davies_bouldin": compute_metric(
                                "davies_bouldin", embeddings, cluster_labels, "cosine"
                            ),
                        }
                    n_clusters = len(np.unique(cluster_labels[cluster_labels >= 0]))
                    logger.info(
                        f"Clustering metrics: silhouette={clustering_scores['silhouette']:.4f}, "
                        f"n_clusters={n_clusters}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to compute clustering metrics: {e}")
                    clustering_scores = {}
                    n_clusters = None
                    t_cluster = {"elapsed": 0.0}

                # Loop through all p values (efficient - no re-indexing!)
                for p_value in p_values:
                    current_experiment += 1

                    logger.info("-" * 80)
                    logger.info(
                        f"Testing: {decorr_name} | {clust_name} | "
                        f"Experiment #{current_experiment} | p={p_value}"
                    )
                    logger.info("-" * 80)

                    start_t = time.time()
                    results = hierarchical_evaluator.retrieve(
                        top_k=_TOP_K, max_workers=max_workers, p=p_value
                    )
                    retrieval_seconds = time.time() - start_t

                    agg, pq_pytrec = evaluate_per_query(qrels, results, _K_VALUES)
                    mrr_agg, pq_mrr = mrr_per_query(qrels, results, _K_VALUES)

                    # Legacy 5-tuple for comparison logging
                    hierarchical_metrics = (
                        agg["ndcg"],
                        agg["map"],
                        agg["recall"],
                        agg["precision"],
                        mrr_agg,
                    )

                    # Print results
                    logger.info("=" * 80)
                    logger.info(
                        f"RESULTS: {decorr_name.upper()} | {clust_name.upper()} | "
                        f"p={p_value}"
                    )
                    logger.info("=" * 80)

                    # Flat ir_metrics dict for JSON export
                    ir_metrics_flat = {
                        **agg["ndcg"],
                        **agg["map"],
                        **agg["recall"],
                        **agg["precision"],
                        **mrr_agg,
                    }

                    timing = {
                        "index_rebuild_seconds": t_index["elapsed"],
                        "clustering_metrics_seconds": t_cluster["elapsed"],
                        "retrieval_seconds": retrieval_seconds,
                    }

                    # Store results
                    result_entry = {
                        "decorrelation": decorr_name,
                        "clustering": clust_name,
                        "p": p_value,
                        "metrics": hierarchical_metrics,
                        "clustering_scores": clustering_scores,
                        "n_clusters": n_clusters,
                        "ir_metrics": ir_metrics_flat,
                        "timing": timing,
                    }
                    all_results.append(result_entry)

                    if json_exporter is not None:
                        json_exporter.add_experiment(
                            decorrelation=decorr_name,
                            clustering=clust_name,
                            p=p_value,
                            clustering_scores=clustering_scores,
                            n_clusters=n_clusters,
                            ir_metrics=ir_metrics_flat,
                            timing=timing,
                        )

                    # Warn if this experiment took too long
                    experiment_duration = (
                        t_index["elapsed"] + t_cluster["elapsed"] + retrieval_seconds
                    )
                    _maybe_warn_long_experiment(
                        notification_service,
                        decorrelation=decorr_name,
                        clustering=clust_name,
                        current_experiment=current_experiment,
                        total_experiments=total_experiments,
                        duration_seconds=experiment_duration,
                        threshold=warning_threshold,
                    )

                    # Write per-query data incrementally (crash-safe)
                    if pq_exporter is not None:
                        pq_exporter.write_experiment(
                            index=current_experiment - 1,
                            decorrelation=decorr_name,
                            clustering=clust_name,
                            p=p_value,
                            pq_pytrec=pq_pytrec,
                            pq_mrr=pq_mrr,
                        )

                    # Compare with baseline if available
                    if baseline_metrics is not None:
                        comparison_dict = {
                            "Baseline": baseline_metrics,
                            f"{decorr_name} | {clust_name} (p={p_value})": (
                                hierarchical_metrics
                            ),
                        }
                        df_comparison = compare_results(comparison_dict)
                        logger.info("\nComparison vs Baseline:")
                        logger.info(df_comparison.to_string(index=False))

        complete = True
    finally:
        if json_exporter is not None:
            try:
                json_exporter.export(complete=complete)
            except Exception:
                logger.error("Failed to export results JSON", exc_info=True)

    # Print summary (only reached on normal completion)
    logger.info("=" * 80)
    logger.info("HYPERPARAMETER SEARCH SUMMARY")
    logger.info("=" * 80)

    # Create summary table
    summary_data = {
        "Decorrelation": [],
        "Clustering": [],
        "p": [],
        "NDCG@10": [],
        "MAP@10": [],
        "Recall@10": [],
        "Precision@10": [],
        "MRR@10": [],
    }

    for result in all_results:
        ndcg, _map, recall, precision, mrr = result["metrics"]
        summary_data["Decorrelation"].append(result["decorrelation"])
        summary_data["Clustering"].append(result["clustering"])
        summary_data["p"].append(f"{result['p']}")
        summary_data["NDCG@10"].append(f"{ndcg.get('NDCG@10', 0):.4f}")
        summary_data["MAP@10"].append(f"{_map.get('MAP@10', 0):.4f}")
        summary_data["Recall@10"].append(f"{recall.get('Recall@10', 0):.4f}")
        summary_data["Precision@10"].append(f"{precision.get('P@10', 0):.4f}")
        summary_data["MRR@10"].append(f"{mrr.get('MRR@10', 0):.4f}")

    df_summary = pd.DataFrame(summary_data)
    logger.info("\n" + df_summary.to_string(index=False))
    logger.info("=" * 80)

    return all_results
