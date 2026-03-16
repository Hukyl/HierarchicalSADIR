"""JSON exporter for hyperparameter search results."""

import json
import logging
import pathlib
from typing import Any

logger = logging.getLogger(__name__)


class JSONExporter:
    """Exports hyperparameter search results to a single JSON file.

    Accumulates experiment results and writes them along with metadata,
    optional baseline, and whitening baseline results. Designed to be
    called from a ``finally`` block so partial results are persisted on
    interruption.
    """

    def __init__(
        self,
        output_path: pathlib.Path,
        *,
        dataset_name: str,
        corpus_size: int,
        n_queries: int,
        k_values: list[int],
        collect_per_query: bool,
        per_query_output: pathlib.Path | None,
        total_experiments: int,
        vector_store_type: str,
    ) -> None:
        self._output_path = output_path
        self._dataset_name = dataset_name
        self._corpus_size = corpus_size
        self._n_queries = n_queries
        self._k_values = k_values
        self._collect_per_query = collect_per_query
        self._per_query_output = per_query_output
        self._total_experiments = total_experiments
        self._vector_store_type = vector_store_type
        self.embedding_model: str | None = None

        self._experiments: list[dict[str, Any]] = []
        self._baseline: dict[str, Any] | None = None
        self._whitening_baselines: list[dict[str, Any]] = []
        self._cluster_isotropy_baselines: list[dict[str, Any]] = []

    def add_baseline(
        self,
        ir_metrics: dict[str, float],
        retrieval_seconds: float | None,
    ) -> None:
        self._baseline = {
            "ir_metrics": ir_metrics,
            "retrieval_seconds": retrieval_seconds,
        }

    def add_whitening_baseline(
        self,
        k_ratio: float,
        ir_metrics: dict[str, float],
        retrieval_seconds: float,
    ) -> None:
        self._whitening_baselines.append({
            "k_ratio": k_ratio,
            "ir_metrics": ir_metrics,
            "retrieval_seconds": retrieval_seconds,
        })

    def add_cluster_isotropy_baseline(
        self,
        n_clusters: int,
        n_pc: int,
        ir_metrics: dict[str, float],
        retrieval_seconds: float,
    ) -> None:
        self._cluster_isotropy_baselines.append({
            "n_clusters": n_clusters,
            "n_pc": n_pc,
            "ir_metrics": ir_metrics,
            "retrieval_seconds": retrieval_seconds,
        })

    def add_experiment(
        self,
        *,
        decorrelation: str,
        clustering: str,
        p: float,
        clustering_scores: dict[str, float],
        n_clusters: int | None,
        ir_metrics: dict[str, float],
        timing: dict[str, float],
    ) -> None:
        self._experiments.append({
            "decorrelation": decorrelation,
            "clustering": clustering,
            "p": p,
            "clustering_scores": clustering_scores,
            "n_clusters": n_clusters,
            "ir_metrics": ir_metrics,
            "timing": timing,
        })

    def export(self, *, complete: bool) -> None:
        """Write accumulated results to the JSON file.

        Args:
            complete: ``True`` only when all experiments finished
                successfully.
        """
        if not self._experiments:
            logger.warning("No results to export — skipping JSON write")
            return

        logger.info("=" * 80)
        logger.info(f"Exporting results to JSON: {self._output_path}")
        logger.info("=" * 80)

        metadata: dict[str, Any] = {
            "dataset": self._dataset_name,
            "corpus_size": self._corpus_size,
            "n_queries": self._n_queries,
            "n_experiments": len(self._experiments),
            "total_experiments": self._total_experiments,
            "complete": complete,
            "vector_store_type": self._vector_store_type,
            "k_values": self._k_values,
            "has_per_query": self._collect_per_query,
            "timing_notes": {
                "index_rebuild_seconds": (
                    "per (decorrelation, clustering) combo "
                    "— identical across p values"
                ),
                "clustering_metrics_seconds": (
                    "per (decorrelation, clustering) combo "
                    "— identical across p values"
                ),
                "retrieval_seconds": "per experiment (varies with p)",
            },
        }
        if self.embedding_model is not None:
            metadata["embedding_model"] = self.embedding_model

        export_data: dict[str, Any] = {"metadata": metadata}

        if self._baseline is not None:
            export_data["baseline"] = self._baseline

        if self._whitening_baselines:
            export_data["whitening_baselines"] = self._whitening_baselines

        if self._cluster_isotropy_baselines:
            export_data["cluster_isotropy_baselines"] = self._cluster_isotropy_baselines

        export_data["experiments"] = self._experiments

        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self._output_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Successfully exported {len(self._experiments)} results "
            f"to {self._output_path}"
        )
        if self._collect_per_query and self._per_query_output is not None:
            logger.info(f"Per-query data written to: {self._per_query_output}")
