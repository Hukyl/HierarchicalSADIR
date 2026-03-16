"""Per-query JSONL exporter for hyperparameter search results.

Each line is a JSON object representing per-query IR metrics for one
evaluation run (baseline, whitening baseline, or experiment).
"""

import json
import logging
import pathlib

logger = logging.getLogger(__name__)


def _merge_per_query(
    pq_pytrec: dict[str, dict[str, float]],
    pq_mrr: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Merge pytrec per-query metrics with MRR per-query metrics."""
    merged: dict[str, dict[str, float]] = {}
    for qid in pq_pytrec:
        merged[qid] = {**pq_pytrec[qid], **pq_mrr.get(qid, {})}
    return merged


class PerQueryJSONLExporter:
    """Appends per-query IR metric records as JSONL lines.

    The first call (baseline) truncates the file; subsequent calls
    append. This mirrors the crash-safe incremental write pattern used
    in the hyperparameter search loop.
    """

    def __init__(self, output_path: pathlib.Path) -> None:
        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)

    def write_baseline(
        self,
        pq_pytrec: dict[str, dict[str, float]],
        pq_mrr: dict[str, dict[str, float]],
    ) -> None:
        """Write baseline per-query record (truncates file)."""
        merged = _merge_per_query(pq_pytrec, pq_mrr)
        self._write(
            {"type": "baseline", "per_query": merged},
            mode="w",
        )

    def write_whitening_baseline(
        self,
        k_ratio: float,
        pq_pytrec: dict[str, dict[str, float]],
        pq_mrr: dict[str, dict[str, float]],
    ) -> None:
        """Append a whitening baseline per-query record."""
        merged = _merge_per_query(pq_pytrec, pq_mrr)
        self._write(
            {
                "type": "whitening_baseline",
                "k_ratio": k_ratio,
                "per_query": merged,
            },
            mode="a",
        )

    def write_cluster_isotropy_baseline(
        self,
        n_clusters: int,
        n_pc: int,
        pq_pytrec: dict[str, dict[str, float]],
        pq_mrr: dict[str, dict[str, float]],
    ) -> None:
        """Append a cluster isotropy baseline per-query record."""
        merged = _merge_per_query(pq_pytrec, pq_mrr)
        self._write(
            {
                "type": "cluster_isotropy_baseline",
                "n_clusters": n_clusters,
                "n_pc": n_pc,
                "per_query": merged,
            },
            mode="a",
        )

    def write_experiment(
        self,
        *,
        index: int,
        decorrelation: str,
        clustering: str,
        p: float,
        pq_pytrec: dict[str, dict[str, float]],
        pq_mrr: dict[str, dict[str, float]],
    ) -> None:
        """Append an experiment per-query record."""
        merged = _merge_per_query(pq_pytrec, pq_mrr)
        self._write(
            {
                "type": "experiment",
                "index": index,
                "decorrelation": decorrelation,
                "clustering": clustering,
                "p": p,
                "per_query": merged,
            },
            mode="a",
        )

    def _write(self, record: dict, *, mode: str) -> None:
        with open(self._output_path, mode, encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
