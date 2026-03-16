"""Baseline selection helpers for analysis modules.

Uses the baseline configuration from the config layer to select the
appropriate baseline for each experiment — flat, whitening, or cluster
isotropy.
"""

import logging
from typing import Any

from src.evaluate.config_layer.baseline import (
    resolve_cluster_isotropy_n_clusters,
    resolve_whitening_k_ratio,
    uses_cluster_isotropy_baseline,
    uses_whitening_baseline,
)

from .loaders import Baselines, PerQueryEntry

logger = logging.getLogger(__name__)


def select_per_query_baseline(
    decorrelation_name: str,
    clustering_name: str,
    baselines: Baselines,
) -> PerQueryEntry:
    """Select the appropriate per-query baseline for an experiment.

    Selection priority:

    1. **Whitening-family** decorrelations (PCAWhitening, Mahalanobis
       variants) → global whitening baseline with matching ``k_ratio``.
    2. **K-means clustering** experiments (non-whitening decorrelation)
       → cluster isotropy baseline with matching ``n_clusters``
       (Rajaee & Pilehvar 2021).
    3. **Everything else** → flat sequential baseline.

    Falls back to the flat baseline when the required specialised
    baseline is not available.

    Args:
        decorrelation_name: Parameterised decorrelation name from the
            experiment (e.g. ``"pca_whitening_k_ratio=0.25"``).
        clustering_name: Parameterised clustering name from the
            experiment (e.g. ``"kmeans_n_clusters=14_n_init=50"``).
        baselines: All available baselines.

    Returns:
        The baseline entry to compare against.
    """
    # Priority 1: whitening-family decorrelations
    if uses_whitening_baseline(decorrelation_name, clustering_name):
        return _select_whitening(decorrelation_name, baselines)

    # Priority 2: cluster isotropy for K-means experiments
    if uses_cluster_isotropy_baseline(decorrelation_name, clustering_name):
        result = _select_cluster_isotropy(clustering_name, baselines)
        if result is not None:
            return result

    # Priority 3: flat baseline
    return baselines.flat


def _select_whitening(
    decorrelation_name: str,
    baselines: Baselines,
) -> PerQueryEntry:
    """Select the whitening baseline matching the experiment's k_ratio."""
    if not baselines.whitening:
        logger.warning(
            "Experiment %r requires whitening baseline, but none available "
            "— falling back to flat baseline",
            decorrelation_name,
        )
        return baselines.flat

    target_k_ratio = resolve_whitening_k_ratio(decorrelation_name)

    # Exact match
    for wb in baselines.whitening:
        if wb.k_ratio is not None and abs(wb.k_ratio - target_k_ratio) < 1e-9:
            return wb

    # Closest match
    closest = min(
        baselines.whitening,
        key=lambda wb: abs((wb.k_ratio or 0.0) - target_k_ratio),
    )
    logger.warning(
        "No exact whitening baseline for k_ratio=%.4f; using closest "
        "k_ratio=%.4f",
        target_k_ratio,
        closest.k_ratio or 0.0,
    )
    return closest


def _select_cluster_isotropy(
    clustering_name: str,
    baselines: Baselines,
) -> PerQueryEntry | None:
    """Select the cluster isotropy baseline matching ``n_clusters``.

    Returns ``None`` when no suitable baseline is available.
    """
    if not baselines.cluster_isotropy:
        return None

    target_n_clusters = resolve_cluster_isotropy_n_clusters(clustering_name)
    if target_n_clusters is None:
        return None

    # Exact match on n_clusters
    for ci in baselines.cluster_isotropy:
        if ci.n_clusters == target_n_clusters:
            return ci

    # Closest match
    closest = min(
        baselines.cluster_isotropy,
        key=lambda ci: abs((ci.n_clusters or 0) - target_n_clusters),
    )
    logger.warning(
        "No exact cluster isotropy baseline for n_clusters=%d; using "
        "closest n_clusters=%d",
        target_n_clusters,
        closest.n_clusters or 0,
    )
    return closest


def select_aggregate_baseline(
    decorrelation_name: str,
    clustering_name: str,
    flat_baseline: dict[str, float],
    whitening_baselines: list[dict[str, Any]],
    cluster_isotropy_baselines: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Select the appropriate aggregate baseline dict for an experiment.

    Same logic as :func:`select_per_query_baseline` but operates on
    aggregate metric dictionaries (from JSON results) instead of
    per-query entries.

    Args:
        decorrelation_name: Parameterised decorrelation name.
        clustering_name: Parameterised clustering name.
        flat_baseline: Flat baseline ``ir_metrics`` dict.
        whitening_baselines: List of whitening baseline dicts, each
            containing ``"k_ratio"`` and ``"ir_metrics"`` keys.
        cluster_isotropy_baselines: Optional list of cluster isotropy
            baseline dicts, each containing ``"n_clusters"`` and
            ``"ir_metrics"`` keys.

    Returns:
        The ``ir_metrics`` dict of the appropriate baseline.
    """
    # Priority 1: whitening-family decorrelations
    if uses_whitening_baseline(decorrelation_name, clustering_name):
        if not whitening_baselines:
            return flat_baseline

        target_k_ratio = resolve_whitening_k_ratio(decorrelation_name)

        # Exact match
        for wb in whitening_baselines:
            if abs(wb.get("k_ratio", 0.0) - target_k_ratio) < 1e-9:
                return wb.get("ir_metrics", flat_baseline)

        # Closest match
        closest = min(
            whitening_baselines,
            key=lambda wb: abs(wb.get("k_ratio", 0.0) - target_k_ratio),
        )
        return closest.get("ir_metrics", flat_baseline)

    # Priority 2: cluster isotropy for K-means experiments
    if (
        cluster_isotropy_baselines
        and uses_cluster_isotropy_baseline(decorrelation_name, clustering_name)
    ):
        target_n_clusters = resolve_cluster_isotropy_n_clusters(clustering_name)
        if target_n_clusters is not None:
            # Exact match
            for ci in cluster_isotropy_baselines:
                if ci.get("n_clusters") == target_n_clusters:
                    return ci.get("ir_metrics", flat_baseline)

            # Closest match
            closest = min(
                cluster_isotropy_baselines,
                key=lambda ci: abs(
                    ci.get("n_clusters", 0) - target_n_clusters
                ),
            )
            return closest.get("ir_metrics", flat_baseline)

    # Priority 3: flat baseline
    return flat_baseline
