"""Data loading utilities for analysis modules."""

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class PerQueryEntry:
    """A single per-query entry from the JSONL file (baseline or experiment).

    Attributes:
        entry_type: ``"baseline"``, ``"whitening_baseline"``,
            ``"cluster_isotropy_baseline"``, or ``"experiment"``.
        per_query: Mapping of query ID to metric-name→score dicts.
        decorrelation: Decorrelation function name (experiments only).
        clustering: Clustering algorithm name (experiments only).
        p: Mixing parameter value (experiments only).
        index: Experiment index (experiments only).
        k_ratio: PCA rank ratio (whitening baselines only).
        n_clusters: Number of clusters (cluster isotropy baselines only).
        n_pc: Number of principal components removed (cluster isotropy
            baselines only).
    """

    __slots__ = (
        "entry_type",
        "per_query",
        "decorrelation",
        "clustering",
        "p",
        "index",
        "k_ratio",
        "n_clusters",
        "n_pc",
    )

    def __init__(self, raw: dict[str, Any]) -> None:
        self.entry_type: str = raw["type"]
        self.per_query: dict[str, dict[str, float]] = raw["per_query"]
        self.decorrelation: str | None = raw.get("decorrelation")
        self.clustering: str | None = raw.get("clustering")
        self.p: float | None = raw.get("p")
        self.index: int | None = raw.get("index")
        self.k_ratio: float | None = raw.get("k_ratio")
        self.n_clusters: int | None = raw.get("n_clusters")
        self.n_pc: int | None = raw.get("n_pc")

    def scores_array(self, metric: str) -> np.ndarray:
        """Extract a metric as a numpy array, sorted by query ID.

        Args:
            metric: Metric key, e.g. ``"NDCG@10"``.

        Returns:
            1-D array of per-query scores in deterministic query-ID order.
        """
        sorted_qids = sorted(self.per_query.keys())
        return np.array([self.per_query[qid][metric] for qid in sorted_qids])


@dataclass
class Baselines:
    """Container for all baseline entries loaded from a JSONL file.

    Centralises baseline storage so that adding new baseline types
    (e.g. cluster isotropy) requires only a new field here and an
    update to the loader, rather than cascading tuple-position changes
    through every caller.
    """

    flat: PerQueryEntry
    whitening: list[PerQueryEntry] = field(default_factory=list)
    cluster_isotropy: list[PerQueryEntry] = field(default_factory=list)


def load_per_query(
    filepath: str,
) -> tuple[Baselines, list[PerQueryEntry]]:
    """Load per-query JSONL file produced by ``hyperparameter_search``.

    Args:
        filepath: Path to the ``.jsonl`` file.

    Returns:
        A tuple of ``(baselines, experiment_entries)``.

    Raises:
        ValueError: If the file contains no baseline entry.
    """
    flat_baseline: PerQueryEntry | None = None
    whitening_baselines: list[PerQueryEntry] = []
    cluster_isotropy_baselines: list[PerQueryEntry] = []
    experiments: list[PerQueryEntry] = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = PerQueryEntry(json.loads(line))
            if entry.entry_type == "baseline":
                flat_baseline = entry
            elif entry.entry_type == "whitening_baseline":
                whitening_baselines.append(entry)
            elif entry.entry_type == "cluster_isotropy_baseline":
                cluster_isotropy_baselines.append(entry)
            else:
                experiments.append(entry)

    if flat_baseline is None:
        raise ValueError(f"No baseline entry found in {filepath}")

    baselines = Baselines(
        flat=flat_baseline,
        whitening=whitening_baselines,
        cluster_isotropy=cluster_isotropy_baselines,
    )
    return baselines, experiments


def parse_labeled_files(items: list[str]) -> dict[str, str]:
    """Parse CLI arguments of the form ``"label:path"`` into a dict.

    Args:
        items: List of strings in ``"label:path"`` format.

    Returns:
        Ordered dict mapping labels to file paths.

    Raises:
        ValueError: If any item is missing the colon separator.
    """
    result: dict[str, str] = {}
    for item in items:
        label, _, path = item.partition(":")
        if not path:
            raise ValueError(f"Expected 'label:path' format, got: {item!r}")
        result[label] = path
    return result


def _normalize_ir_metrics(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lowercase all keys in each experiment's ``ir_metrics`` dict.

    The old JSON format uses lowercase keys (``ndcg@10``), while the new
    format uses uppercase (``NDCG@10``).  Normalising to lowercase keeps
    all downstream consumers consistent.
    """
    for r in results:
        ir = r.get("ir_metrics")
        if ir is not None:
            r["ir_metrics"] = {k.lower(): v for k, v in ir.items()}
    return results


def load_results(filepath: str) -> list[dict[str, Any]]:
    """Load clustering/hyperparameter search results from JSON file.

    Handles both old format (top-level list) and new format (dict with
    ``"experiments"`` key).  IR metric keys are normalised to lowercase.
    """
    with open(filepath, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return _normalize_ir_metrics(data)
    return _normalize_ir_metrics(data["experiments"])


def load_whitening_baselines(filepath: str) -> list[dict[str, Any]]:
    """Load whitening baseline data from a new-format JSON results file.

    Returns an empty list if the file uses the old format or has no
    whitening baselines.
    """
    with open(filepath, "r") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("whitening_baselines", [])
    return []


def load_baseline(filepath: str) -> dict[str, Any] | None:
    """Load baseline data from a new-format JSON results file.

    Returns ``None`` if the file uses the old format or has no baseline.
    """
    with open(filepath, "r") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("baseline")
    return None
