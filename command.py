import json
import logging
import pathlib
import platform
import sys
from typing import Literal

import click
import numpy as np
from threadpoolctl import threadpool_limits

from src import settings
from src.evaluate.beir import evaluate, hyperparameter_search
from src.evaluate.beir.caching.embeddings import EmbeddingCache
from src.evaluate.beir.datasets import load_dataset
from src.evaluate.beir.wrapper import VectorStoreBEIREvaluator
from src.evaluate.clustering import (
    clustering_hyperparameter_search,
)
from src.evaluate.config_layer import (
    ConfigPurpose,
    DatasetName,
    get_clustering_hyperparameters,
    get_decorrelation_hyperparameters,
    get_full_clustering_hyperparameters,
    get_p_values,
    list_available_dataset_configs,
)
from src.ioc_container import (
    clustering_with_dim_reduction,
    email_notification_service,
    flat_hierarchical_vector_store,
    flat_sequential_vector_store,
    hdbscan_clustering,
    kmeans_clustering,
    pca_reducer,
    umap_reducer,
)
from src.search.hierarchical_search.decorrelations import OrthogonalDecomposition

logger = logging.getLogger(__name__)


default_beir_dataset_dir = pathlib.Path(".") / "beir_datasets"
default_cache_dir = pathlib.Path(".") / "indexes"
default_dataset_name = "scidocs"


def common_evaluation_options(
    cache_dir_default: pathlib.Path | None = None,
):
    """
    Decorator factory for common evaluation command options.

    Args:
        cache_dir_default: Default value for cache_dir. If None, cache is optional
            and defaults to None (disabled). If provided, cache is enabled by default.
    """
    if cache_dir_default is None:
        cache_dir_default_value = None
        cache_dir_help = (
            "Directory for caching embeddings (optional, defaults to no cache)"
        )
    else:
        cache_dir_default_value = cache_dir_default
        cache_dir_help = "Directory for caching embeddings"

    def decorator(func):
        func = click.option(
            "--base-dir",
            type=click.Path(path_type=pathlib.Path),
            default=default_beir_dataset_dir,
            help="Base directory for BEIR datasets",
        )(func)
        func = click.option(
            "--cache-dir",
            type=click.Path(path_type=pathlib.Path),
            default=cache_dir_default_value,
            help=cache_dir_help,
        )(func)
        func = click.option(
            "--dataset-name",
            default=DatasetName.SCIDOCS,
            type=DatasetName,
            help="Name of the BEIR dataset",
        )(func)
        func = click.option(
            "--export-on-compute/--no-export-on-compute",
            default=True,
            help="Export embeddings to cache after computation",
        )(func)
        return func

    return decorator


@click.group()
def cli():
    """CLI for various evaluation tasks."""

    """
    Print system configuration information for research reproducibility.

    Includes:
    - Operating System
    - Python version
    - CPU information
    - GPU information (if available)
    - Key library versions
    """
    logger.info("=" * 80)
    logger.info("SYSTEM CONFIGURATION")
    logger.info("=" * 80)

    # Operating System
    logger.info(f"Operating System: {platform.system()} {platform.release()}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"Architecture: {platform.machine()}")
    logger.info(f"Processor: {platform.processor()}")

    # Python version
    py_version = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    logger.info(f"Python Version: {sys.version.split()[0]} ({py_version})")

    # CPU and Memory Information
    try:
        import psutil

        cpu_count = psutil.cpu_count(logical=True)
        cpu_count_physical = psutil.cpu_count(logical=False)
        cpu_freq = psutil.cpu_freq()
        logger.info(f"CPU Cores (logical): {cpu_count}")
        logger.info(f"CPU Cores (physical): {cpu_count_physical}")
        if cpu_freq:
            freq_msg = (
                f"CPU Frequency: {cpu_freq.current:.2f} MHz "
                f"(max: {cpu_freq.max:.2f} MHz)"
            )
            logger.info(freq_msg)

        memory = psutil.virtual_memory()
        logger.info(f"Total RAM: {memory.total / (1024**3):.2f} GB")
        logger.info(f"Available RAM: {memory.available / (1024**3):.2f} GB")
    except ImportError:
        logger.info("CPU/Memory Information: psutil not available")

    # GPU Information
    gpu_info_found = False

    # Try PyTorch first (most common)
    try:
        import torch

        logger.info(f"PyTorch Version: {torch.__version__}")
        if torch.cuda.is_available():
            gpu_info_found = True
            logger.info("CUDA Available: Yes")
            logger.info(f"CUDA Version: {torch.version.cuda}")
            logger.info(f"cuDNN Version: {torch.backends.cudnn.version()}")
            logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_props = torch.cuda.get_device_properties(i)
                gpu_memory = gpu_props.total_memory / (1024**3)
                logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.2f} GB)")
        else:
            logger.info("CUDA Available: No")
    except ImportError:
        pass

    # Try nvidia-ml-py as fallback
    if not gpu_info_found:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            gpu_count = pynvml.nvmlDeviceGetCount()
            logger.info(f"Number of GPUs (via nvidia-ml-py): {gpu_count}")
            for i in range(gpu_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle).decode("utf-8")
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                logger.info(f"  GPU {i}: {name} ({mem_info.total / (1024**3):.2f} GB)")
            gpu_info_found = True
        except ImportError:
            pass
        except Exception:
            pass

    if not gpu_info_found:
        logger.info("GPU Information: No GPU detected or GPU libraries not available")

    logger.info("=" * 80)


@cli.command(name="evaluate")
@common_evaluation_options(cache_dir_default=default_cache_dir)
def evaluate_cmd(
    base_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    dataset_name: DatasetName,
    export_on_compute: bool,
):
    """Run evaluation with predefined vector stores."""

    with email_notification_service().configure_run(
        "evaluate", dataset=dataset_name.value
    ):
        evaluate(
            base_dir=base_dir,
            vector_stores=[
                ("Sequential", flat_sequential_vector_store(), None),
                (
                    "Hierarchical (KMeans)",
                    flat_hierarchical_vector_store(
                        decorrelation_fn=OrthogonalDecomposition(),
                        clustering_algorithm=kmeans_clustering(),
                    ),
                    {"p": 0.5},
                ),
                (
                    "Hierarchical (HDBSCAN)",
                    flat_hierarchical_vector_store(
                        decorrelation_fn=OrthogonalDecomposition(),
                        clustering_algorithm=hdbscan_clustering(),
                    ),
                    {"p": 0.5},
                ),
                (
                    "Hierarchical (PCA + KMeans)",
                    flat_hierarchical_vector_store(
                        decorrelation_fn=OrthogonalDecomposition(),
                        clustering_algorithm=clustering_with_dim_reduction(
                            reducer=pca_reducer(),
                            clusterer=kmeans_clustering(),
                        ),
                    ),
                    {"p": 0.5},
                ),
                (
                    "Hierarchical (UMAP + HDBSCAN)",
                    flat_hierarchical_vector_store(
                        decorrelation_fn=OrthogonalDecomposition(),
                        clustering_algorithm=clustering_with_dim_reduction(
                            reducer=umap_reducer(),
                            clusterer=hdbscan_clustering(),
                        ),
                    ),
                    {"p": 0.5},
                ),
            ],
            dataset_name=dataset_name.value,
            cache_dir=cache_dir,
            export_on_compute=export_on_compute,
        )


@cli.command(name="hyperparameter_search")
@common_evaluation_options(cache_dir_default=default_cache_dir)
@click.option(
    "--run-baseline/--no-run-baseline",
    default=True,
    help="Whether to run baseline evaluation",
)
@click.option(
    "--output-json",
    type=click.Path(path_type=pathlib.Path),
    default=None,
    help="Path to export results as JSON file with IR and clustering metrics",
)
@click.option(
    "--n-jobs",
    default=-1,
    help="Number of jobs to run in parallel",
)
@click.option(
    "--purpose",
    default=ConfigPurpose.HYPERPARAMETER_SEARCH,
    type=ConfigPurpose,
    help=(
        "Configuration purpose: determines which hyperparameter ranges to use "
        "(e.g., broad search vs. fine-tuning)"
    ),
)
@click.option(
    "--collect-per-query/--no-collect-per-query",
    default=False,
    help="Collect per-query IR metric scores for statistical analysis",
)
@click.option(
    "--per-query-output",
    type=click.Path(path_type=pathlib.Path),
    default=None,
    help=("Path for per-query JSONL file. If not provided, derived from --output-json"),
)
@click.option(
    "--max-workers",
    default=1,
    help="Number of threads for parallel document chunking and per-query retrieval (default: 1, sequential)",
)
@click.option(
    "--whitening-k-ratios",
    multiple=True,
    type=float,
    default=None,
    help=(
        "k_ratio values for the global whitening baseline "
        "(can specify multiple, e.g. --whitening-k-ratios 0.25 --whitening-k-ratios 1.0). "
        "Defaults to [0.25, 0.5, 0.75, 1.0] when --run-baseline is set."
    ),
)
@click.option(
    "--cluster-isotropy-configs",
    multiple=True,
    type=str,
    default=None,
    help=(
        "n_clusters:n_pc configs for the cluster isotropy baseline "
        "(Rajaee & Pilehvar 2021). Can specify multiple, e.g. "
        "--cluster-isotropy-configs 10:5 --cluster-isotropy-configs 27:12. "
        "Defaults to [(10, 5), (15, 10), (20, 12), (27, 12)] when "
        "--run-baseline is set."
    ),
)
@click.option(
    "--vector-store-type",
    type=click.Choice(["flat", "max_p"]),
    default="max_p",
    help=(
        "Type of vector store: 'max_p' uses document chunking with max-passage "
        "aggregation; 'flat' embeds documents directly without chunking."
    ),
)
def hyperparameter_search_cmd(
    base_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    dataset_name: DatasetName,
    export_on_compute: bool,
    run_baseline: bool,
    output_json: pathlib.Path | None,
    n_jobs: int,
    purpose: ConfigPurpose,
    collect_per_query: bool,
    per_query_output: pathlib.Path | None,
    max_workers: int,
    whitening_k_ratios: tuple[float, ...] | None,
    cluster_isotropy_configs: tuple[str, ...] | None,
    vector_store_type: Literal["flat", "max_p"],
):
    """Run hyperparameter search for decorrelation functions."""

    notifier = email_notification_service()
    with notifier.configure_run(
        "hyperparameter_search",
        dataset=dataset_name.value,
        purpose=purpose.value,
        n_jobs=n_jobs,
    ):
        # Get decorrelation configuration from centralized config layer
        decorrelation_entries = get_decorrelation_hyperparameters(
            dataset_name=dataset_name,
            purpose=purpose,
        )
        dataset_name_str = dataset_name.value

        # Load dataset
        corpus, _, _ = load_dataset(dataset_name_str, base_dir, suppress_logging=True)
        n_docs = len(corpus)
        del corpus

        clustering_entries = get_clustering_hyperparameters(
            dataset_name=dataset_name,
            purpose=purpose,
            n_jobs=n_jobs,
            n_docs=n_docs,
        )

        p_values = get_p_values(purpose)

        # Limit BLAS/OpenMP threads to match n_jobs
        thread_limit = n_jobs if n_jobs > 0 else None
        # Resolve whitening k_ratios: default if baseline is enabled and
        # user did not provide explicit values
        resolved_whitening_k_ratios: list[float] | None = None
        if whitening_k_ratios:
            resolved_whitening_k_ratios = list(whitening_k_ratios)
        elif run_baseline:
            resolved_whitening_k_ratios = [0.25, 0.5, 0.75, 1.0]

        # Resolve cluster isotropy configs: parse "n_clusters:n_pc" strings
        resolved_ci_configs: list[tuple[int, int]] | None = None
        if cluster_isotropy_configs:
            resolved_ci_configs = []
            for cfg in cluster_isotropy_configs:
                parts = cfg.split(":")
                if len(parts) != 2:
                    raise click.BadParameter(
                        f"Expected format n_clusters:n_pc, got '{cfg}'",
                        param_hint="--cluster-isotropy-configs",
                    )
                resolved_ci_configs.append((int(parts[0]), int(parts[1])))
        elif run_baseline:
            resolved_ci_configs = [(10, 5), (15, 10), (20, 12), (27, 12)]

        with threadpool_limits(limits=thread_limit):
            results = hyperparameter_search(
                base_dir=base_dir,
                dataset_name=dataset_name_str,
                run_baseline=run_baseline,
                decorrelation_functions=decorrelation_entries,
                clustering_algorithms=clustering_entries,
                p_values=p_values,
                cache_dir=cache_dir,
                export_on_compute=export_on_compute,
                output_json=output_json,
                collect_per_query=collect_per_query,
                per_query_output=per_query_output,
                notification_service=notifier,
                warning_threshold=settings.EMAIL_WARNING_THRESHOLD_SECONDS,
                max_workers=max_workers,
                whitening_k_ratios=resolved_whitening_k_ratios,
                cluster_isotropy_configs=resolved_ci_configs,
                vector_store_type=vector_store_type,
            )

            print("\n\nHyperparameter search completed!")
            print(f"Total experiments run: {len(results)}")


@cli.command(name="clustering_search")
@common_evaluation_options(cache_dir_default=default_cache_dir)
@click.option(
    "--distance-metric",
    default="cosine",
    help="Distance metric for metric computation (cosine, euclidean, etc.)",
)
@click.option(
    "--metrics",
    multiple=True,
    default=None,
    help=(
        "Metrics to compute (can specify multiple). "
        "Available: silhouette, calinski_harabasz, davies_bouldin, dbcv. "
        "Default: all metrics. First metric is used for sorting."
    ),
)
@click.option(
    "--use-full-search",
    is_flag=True,
    help="Whether to use full search or best search",
)
@click.option(
    "--n-jobs",
    default=-1,
    help="Number of jobs to run in parallel",
)
@click.option(
    "--output-json",
    type=click.Path(path_type=pathlib.Path),
    default=None,
    help=(
        "Path to JSON file to export results. "
        "If not provided, results are not exported."
    ),
)
def clustering_search_cmd(
    base_dir: pathlib.Path,
    cache_dir: pathlib.Path | None,
    dataset_name: DatasetName,
    export_on_compute: bool,
    distance_metric: str,
    metrics: list[str],
    n_jobs: int,
    output_json: pathlib.Path | None,
    use_full_search: bool,
):
    """Search for best clustering hyperparameters using multiple metrics."""

    with email_notification_service().configure_run(
        "clustering_search", dataset=dataset_name.value, n_jobs=n_jobs
    ):
        dataset_name_str = dataset_name.value
        logger.info(f"Running with n_jobs: {n_jobs}")

        # Load dataset
        logger.info(f"Loading dataset: {dataset_name}")
        corpus, queries, qrels = load_dataset(dataset_name_str, base_dir)

        # Create cache instance if cache_dir is provided
        cache: EmbeddingCache | None = None
        if cache_dir is not None:
            cache = EmbeddingCache(cache_dir)
            logger.info(f"Embedding cache enabled: {cache_dir}")

        # Build a vector store to get embeddings
        # We'll use a simple flat sequential store just to get embeddings
        logger.info("Building vector store to extract embeddings...")
        temp_store = flat_sequential_vector_store()
        evaluator = VectorStoreBEIREvaluator(
            vector_store=temp_store,
            corpus=corpus,
            queries=queries,
            qrels=qrels,
            cache=cache,
            dataset_name=dataset_name_str,
            export_on_compute=export_on_compute,
        )
        evaluator.build_vector_store()

        # Extract embeddings
        if not temp_store._document_embeddings_list:
            raise ValueError("Failed to extract embeddings from vector store")
        embeddings = np.vstack(temp_store._document_embeddings_list).astype(np.float64)
        logger.info(f"Extracted embeddings: shape {embeddings.shape}")

        # Define clustering algorithms and hyperparameters to search
        n_docs = len(embeddings)

        # Get clustering entries based on search mode and dataset
        if use_full_search:
            # Full search space (dataset-agnostic, comprehensive)
            clustering_entries = get_full_clustering_hyperparameters(
                n_docs=n_docs, n_jobs=n_jobs
            )
            logger.info("Using FULL clustering hyperparameter search space")
        else:
            # Dataset-specific optimized search space
            clustering_entries = get_clustering_hyperparameters(
                dataset_name=dataset_name, n_docs=n_docs, n_jobs=n_jobs
            )
            available_configs = list_available_dataset_configs()
            if dataset_name in available_configs:
                logger.info(
                    f"Using dataset-specific hyperparameters for '{dataset_name}'"
                )
            else:
                logger.info(
                    f"No specific config for '{dataset_name}', using default. "
                    f"Available: {available_configs}"
                )

        # Determine which metrics to use
        if not metrics:
            metrics_list = None  # Use all metrics
        else:
            metrics_list = list(metrics)

        # Run hyperparameter search
        # Limit BLAS/OpenMP threads to match n_jobs
        thread_limit = n_jobs if n_jobs > 0 else None
        with threadpool_limits(limits=thread_limit):
            results = clustering_hyperparameter_search(
                embeddings=embeddings,
                clustering_algorithms=clustering_entries,
                metrics=metrics_list,
                distance_metric=distance_metric,
            )

        # Export results to JSON if path provided
        if output_json is not None:
            logger.info("=" * 80)
            logger.info(f"Exporting results to JSON: {output_json}")
            logger.info("=" * 80)

            # Convert results to JSON-serializable format
            # Handle numpy types and None values
            def json_serialize(obj):
                """Convert numpy types and handle None values for JSON serialization."""
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif obj is None:
                    return None
                elif isinstance(obj, dict):
                    return {k: json_serialize(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [json_serialize(item) for item in obj]
                else:
                    return obj

            json_results = json_serialize(results)

            # Create output directory if it doesn't exist
            output_json.parent.mkdir(parents=True, exist_ok=True)

            # Write to JSON file
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(
                    json_results,
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            logger.info(
                f"Successfully exported {len(results)} results to {output_json}"
            )

        # Print top results
        logger.info("=" * 80)
        logger.info("TOP 10 CONFIGURATIONS")
        logger.info("=" * 80)
        for i, result in enumerate(results[:10], 1):
            scores = result.get("scores", {})
            # Check if at least one metric has a valid score
            has_valid_score = any(score is not None for score in scores.values())
            if has_valid_score:
                logger.info(f"\n{i}. {result['algorithm']}")
                # Print all metric scores
                for metric_name, score in scores.items():
                    if score is not None:
                        logger.info(f"   {metric_name}: {score:.4f}")
                n_clust = result.get("n_clusters")
                n_samp = result.get("n_samples")
                if n_clust is not None and n_samp is not None:
                    logger.info(f"   Clusters: {n_clust}, Samples: {n_samp}")
                if result.get("n_noise", 0) > 0:
                    logger.info(f"   Noise points: {result['n_noise']}")


if __name__ == "__main__":
    cli()
