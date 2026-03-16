"""Composite scoring and filtering utilities."""

from typing import Any


def get_reasonable_cluster_bounds(n_samples: int) -> tuple[int, int]:
    """Get reasonable cluster count bounds based on dataset size.

    Args:
        n_samples: Number of samples in the dataset.

    Returns:
        Tuple of (min_clusters, max_clusters).
    """
    return 10, n_samples // 10


def filter_reasonable_configs(
    data: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Filter configurations to those with reasonable cluster counts.

    Args:
        data: List of clustering result dictionaries.

    Returns:
        Filtered list with reasonable cluster counts (10 to n_samples/10).
    """
    if not data:
        return []
    n_samples = data[0]["n_samples"]
    min_cl, max_cl = get_reasonable_cluster_bounds(n_samples)
    return [d for d in data if min_cl <= d["n_clusters"] <= max_cl]


def compute_composite_score(
    scores: dict[str, float | None], max_ch: float = 1000.0
) -> float:
    """
    Compute composite clustering score (weighted combination).

    Uses raw silhouette [-1, 1] to preserve semantic meaning:
    - Negative values penalize (misassigned points)
    - Zero is neutral (boundary points)
    - Positive values reward (well-separated clusters)

    Args:
        scores: Dictionary with silhouette, calinski_harabasz, davies_bouldin keys.
        max_ch: Maximum value for Calinski-Harabasz normalization (default 1000).

    Returns:
        Weighted composite score. Range depends on silhouette; typically [-0.4, 1].
    """
    sil = scores.get("silhouette") or 0
    ch = scores.get("calinski_harabasz") or 0
    db = scores.get("davies_bouldin") or 1

    ch_norm = min(ch / max_ch, 1)  # [0, inf] -> [0, 1]
    db_norm = 1 / (1 + db)  # [0, inf] -> (0, 1], higher=better

    return 0.4 * sil + 0.3 * ch_norm + 0.3 * db_norm
